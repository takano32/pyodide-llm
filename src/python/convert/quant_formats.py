"""T3072: Pure-NumPy dequantizers and auto-detection for additional safetensors quantization formats.

Supports:
- MXFP4 safetensors (`blocks` + `scales` E8M0) via `convert.mxfp4.dequantize_mxfp4_split`
- NVFP4 (FP4 E2M1 + FP8 E4M3FN block scale + float32 tensor global scale)
- bitsandbytes 4-bit NF4 / FP4 (+ `absmax` and optional double-quantization `quant_state`)
- bitsandbytes 8-bit `LLM.int8()` (signed int8 weights + row-wise `SCB` / `absmax` scales)
- HQQ (zero-point / scale dequantization for 2/4/8-bit packed weights)
- Explicit standardized error reporting for unsupported EXL2 / AQLM / QuIP# / unknown `quant_method` values.
"""
from __future__ import annotations

from typing import Any, Final, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.fp8 import decode_fp8_e4m3
from convert.mxfp4 import FP4_E2M1_LUT, MXFP4_BLOCK, dequantize_mxfp4_split

# Standard bitsandbytes 4-bit NormalFloat lookup table (16 entries).
BNB_NF4_LUT: Final[NDArray[np.float32]] = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)
BNB_NF4_LUT.flags.writeable = False

# Standard bitsandbytes 4-bit FloatPoint lookup table (normalized to [-1, 1]).
BNB_FP4_LUT: Final[NDArray[np.float32]] = np.array(
    [
        0.0,
        0.005208333333333333,
        0.6666666666666666,
        1.0,
        0.3333333333333333,
        0.5,
        0.16666666666666666,
        0.25,
        0.0,
        -0.005208333333333333,
        -0.6666666666666666,
        -1.0,
        -0.3333333333333333,
        -0.5,
        -0.16666666666666666,
        -0.25,
    ],
    dtype=np.float32,
)
BNB_FP4_LUT.flags.writeable = False

NVFP4_DEFAULT_GROUP_SIZE: Final[int] = 16
HQQ_SUPPORTED_BITS: Final[tuple[int, ...]] = (2, 4, 8)
SUPPORTED_QUANT_METHODS: Final[tuple[str, ...]] = (
    "fp8",
    "awq",
    "gptq",
    "mxfp4",
    "nvfp4",
    "bitsandbytes",
    "hqq",
)
_EXL2_ALIASES: Final[frozenset[str]] = frozenset({"exl2", "exllama", "exllamav2"})
_AQLM_ALIASES: Final[frozenset[str]] = frozenset({"aqlm"})
_QUIP_ALIASES: Final[frozenset[str]] = frozenset({"quip", "quip#", "quip_sharp", "quip-sharp", "quipsharp"})
_UNSUPPORTED_QUANT_REASONS: Final[dict[str, str]] = {
    **dict.fromkeys(_EXL2_ALIASES, "EXL2/ExLlamaV2 variable-bit safetensors"),
    **dict.fromkeys(_AQLM_ALIASES, "AQLM additive codebook quantization"),
    **dict.fromkeys(_QUIP_ALIASES, "QuIP# Hadamard/lattice codebook quantization"),
}


def _unsupported_quant_method_error(method: str) -> ValueError:
    """Return a standardized ValueError for known-unsupported or unknown quantization methods."""
    supported = ", ".join(SUPPORTED_QUANT_METHODS)
    if not method:
        return ValueError(
            f"quantization_config is missing a recognized 'quant_method'; supported methods are: {supported}."
        )
    reason = _UNSUPPORTED_QUANT_REASONS.get(method)
    if reason is not None:
        return ValueError(
            f"Unsupported quantization method {method!r}: {reason} is not supported. "
            f"Convert or use one of: {supported}."
        )
    return ValueError(
        f"Unsupported quantization method {method!r}: unknown format. Supported methods are: {supported}."
    )


def _as_uint8(data: ArrayLike, *, name: str) -> NDArray[np.uint8]:
    arr = np.asarray(data)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be uint8 or integer values in [0, 255], got dtype {arr.dtype}.")
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 255):
        raise ValueError(f"{name} values must be in [0, 255].")
    return arr.astype(np.uint8, copy=False)


def _as_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _unpack_fp4_low_high(packed: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Unpack uint8 bytes holding 2 FP4 nibbles (low nibble = even, high nibble = odd) along the last axis."""
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = lo
    out[..., 1::2] = hi
    return out


def _unpack_fp4_high_low(packed: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Unpack uint8 bytes holding 2 4-bit codes (high nibble first, low nibble second)."""
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    lo = packed & np.uint8(0x0F)
    flat = np.empty(packed.size * 2, dtype=np.uint8)
    flat[0::2] = hi.reshape(-1)
    flat[1::2] = lo.reshape(-1)
    return flat


def dequantize_mxfp4_safetensors(
    blocks: ArrayLike,
    scales: ArrayLike,
    *,
    block_size: int = MXFP4_BLOCK,
) -> NDArray[np.float32]:
    """Dequantize split MXFP4 safetensors tensors (`blocks` uint8 + `scales` uint8 E8M0) to float32."""
    bs = _as_positive_int(block_size, name="MXFP4 block_size")
    if bs != MXFP4_BLOCK:
        raise ValueError(f"Unsupported MXFP4 block_size {bs}; OCP MXFP4 requires {MXFP4_BLOCK}.")
    return dequantize_mxfp4_split(blocks, scales)


def dequantize_nvfp4(
    packed: ArrayLike,
    block_scales: ArrayLike,
    global_scale: ArrayLike | float = 1.0,
    *,
    group_size: int = NVFP4_DEFAULT_GROUP_SIZE,
) -> NDArray[np.float32]:
    """Dequantize NVFP4 weights (packed FP4 E2M1 nibbles + FP8 E4M3FN block scales + float32 global scale).

    Each uint8 byte in `packed` encodes two FP4 E2M1 elements (low nibble first, high nibble second).
    `block_scales` holds FP8 E4M3FN codes with one scale per `group_size` elements along the last axis.
    """
    gs = _as_positive_int(group_size, name="NVFP4 group_size")
    if gs % 2 != 0:
        raise ValueError(f"NVFP4 group_size must be even, got {gs}.")

    pu = _as_uint8(packed, name="NVFP4 packed weights")
    su = _as_uint8(block_scales, name="NVFP4 block_scales")
    if pu.ndim == 0 or su.ndim == 0:
        raise ValueError("NVFP4 packed weights and block_scales must be at least 1-dimensional.")

    g_arr = np.asarray(global_scale, dtype=np.float32)
    if g_arr.size != 1 or not np.isfinite(float(g_arr.reshape(()))):
        raise ValueError(f"NVFP4 global_scale must be a finite scalar, got {global_scale!r}.")
    g_val = np.float32(g_arr.reshape(()))

    bytes_per_group = gs // 2
    n_groups = su.shape[-1]
    lead = su.shape[:-1]
    expected_packed_last = n_groups * bytes_per_group
    if pu.shape[:-1] != lead or pu.shape[-1] != expected_packed_last:
        raise ValueError(
            f"NVFP4 packed shape {pu.shape} is incompatible with block_scales shape {su.shape} "
            f"for group_size={gs} (expected {(*lead, expected_packed_last)})."
        )
    if su.size == 0:
        return np.empty((*lead, n_groups * gs), dtype=np.float32)

    s_f32 = decode_fp8_e4m3(su)
    if not np.all(np.isfinite(s_f32)):
        raise ValueError("NVFP4 block_scales contain NaN FP8 E4M3FN codes (0x7F/0xFF).")

    codes = _unpack_fp4_low_high(pu)
    vals = FP4_E2M1_LUT[codes].reshape(*lead, n_groups, gs)
    with np.errstate(over="ignore"):
        out = (vals * (s_f32[..., None] * g_val)).reshape(*lead, n_groups * gs).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("NVFP4 dequantization overflowed to non-finite values.")
    return out


def _dequantize_bnb_absmax(
    absmax: ArrayLike,
    quant_state: dict[str, Any] | None,
) -> NDArray[np.float32]:
    """Resolve bitsandbytes `absmax`, handling optional double quantization from `quant_state`."""
    qs = quant_state or {}
    nested_absmax = qs.get("nested_absmax", qs.get("absmax2"))
    if nested_absmax is None:
        out = np.asarray(absmax, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(out)):
            raise ValueError("bitsandbytes absmax contains non-finite values.")
        return out

    q_u8 = _as_uint8(absmax, name="bitsandbytes nested absmax").reshape(-1)
    absmax2 = np.asarray(nested_absmax, dtype=np.float32).reshape(-1)
    if absmax2.size == 0 or not np.all(np.isfinite(absmax2)):
        raise ValueError("bitsandbytes nested_absmax must be non-empty and finite.")

    nested_map_raw = qs.get("nested_quant_map")
    if nested_map_raw is None:
        raise ValueError("bitsandbytes double quantization requires quant_state['nested_quant_map'].")
    nested_map = np.asarray(nested_map_raw, dtype=np.float32).reshape(-1)
    if nested_map.size != 256:
        raise ValueError(f"bitsandbytes nested_quant_map must have 256 entries, got {nested_map.size}.")

    nested_blocksize = _as_positive_int(qs.get("nested_blocksize", 256), name="bitsandbytes nested_blocksize")
    nested_offset = np.float32(qs.get("nested_offset", qs.get("offset", 0.0)))
    if not np.isfinite(nested_offset):
        raise ValueError(f"bitsandbytes nested_offset must be finite, got {nested_offset!r}.")

    expected_groups = (q_u8.size + nested_blocksize - 1) // nested_blocksize
    if absmax2.size != expected_groups:
        raise ValueError(
            f"bitsandbytes nested_absmax length {absmax2.size} does not match expected {expected_groups} "
            f"for {q_u8.size} absmax entries and nested_blocksize={nested_blocksize}."
        )
    group_idx = np.arange(q_u8.size) // nested_blocksize
    deq = nested_map[q_u8] * absmax2[group_idx] + nested_offset
    if not np.all(np.isfinite(deq)):
        raise ValueError("bitsandbytes double-quantized absmax produced non-finite values.")
    return deq.astype(np.float32, copy=False)


def dequantize_bnb_4bit(
    packed: ArrayLike,
    absmax: ArrayLike,
    *,
    quant_type: str = "nf4",
    blocksize: int = 64,
    quant_state: dict[str, Any] | None = None,
    shape: tuple[int, ...] | None = None,
) -> NDArray[np.float32]:
    """Dequantize bitsandbytes 4-bit NF4 or FP4 packed weights with optional double quantization."""
    qs = quant_state or {}
    qtype = str(qs.get("quant_type", quant_type)).strip().lower()
    if qtype == "nf4":
        lut = BNB_NF4_LUT
    elif qtype == "fp4":
        lut = BNB_FP4_LUT
    else:
        raise ValueError(f"Unsupported bitsandbytes 4-bit quant_type {qtype!r}; expected 'nf4' or 'fp4'.")

    bs = _as_positive_int(qs.get("blocksize", blocksize), name="bitsandbytes blocksize")
    pu = _as_uint8(packed, name="bitsandbytes packed weights")
    if pu.size == 0:
        return np.empty(shape if shape is not None else (0,), dtype=np.float32)

    codes = _unpack_fp4_high_low(pu)
    target_shape = shape if shape is not None else qs.get("shape")
    if target_shape is not None:
        tshape = tuple(int(d) for d in target_shape)
        n_elem = int(np.prod(tshape))
        if n_elem > codes.size:
            raise ValueError(
                f"bitsandbytes target shape {tshape} ({n_elem} elements) exceeds unpacked count {codes.size}."
            )
        codes = codes[:n_elem]
    else:
        tshape = None

    scales = _dequantize_bnb_absmax(absmax, qs)
    expected_blocks = (codes.size + bs - 1) // bs
    if scales.size != expected_blocks:
        raise ValueError(
            f"bitsandbytes absmax length {scales.size} does not match expected {expected_blocks} "
            f"for {codes.size} elements and blocksize={bs}."
        )

    block_idx = np.arange(codes.size) // bs
    out = (lut[codes] * scales[block_idx]).astype(np.float32, copy=False)
    if tshape is not None:
        out = out.reshape(tshape)
    return out

def _as_int8(data: ArrayLike, *, name: str) -> NDArray[np.int8]:
    arr = np.asarray(data)
    if arr.dtype == np.int8:
        return arr
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be int8 or integer values in [-128, 127], got dtype {arr.dtype}.")
    if arr.size > 0 and (int(np.min(arr)) < -128 or int(np.max(arr)) > 127):
        raise ValueError(f"{name} values must be in [-128, 127].")
    return arr.astype(np.int8, copy=False)


def dequantize_bnb_8bit(
    weights: ArrayLike,
    scb: ArrayLike,
    *,
    scale_divisor: float = 127.0,
    shape: tuple[int, ...] | None = None,
) -> NDArray[np.float32]:
    """T3137.2.3: Dequantize bitsandbytes 8-bit (`LLM.int8()`) row-wise int8 weights to float32.

    Computes `W_fp32[i, j] = W_int8[i, j] * (SCB[i] / scale_divisor)`, where `SCB` is the per-row
    absmax vector of shape `(out_features,)` or `(out_features, 1)` and `scale_divisor` defaults to `127.0`.
    """
    raw_sd = cast(object, scale_divisor)
    if isinstance(raw_sd, bool) or not isinstance(raw_sd, (int, float)) or not np.isfinite(raw_sd) or raw_sd <= 0:
        raise ValueError(f"bitsandbytes 8-bit scale_divisor must be a positive finite number, got {scale_divisor!r}.")

    w_i8 = _as_int8(weights, name="bitsandbytes 8-bit weights")
    if shape is not None:
        tshape = tuple(int(d) for d in shape)
        if int(np.prod(tshape)) != w_i8.size:
            raise ValueError(f"bitsandbytes 8-bit target shape {tshape} does not match element count {w_i8.size}.")
        w_i8 = w_i8.reshape(tshape)
    if w_i8.ndim != 2:
        raise ValueError(f"bitsandbytes 8-bit weights must be 2D (out_features, in_features), got shape {w_i8.shape}.")

    out_features, _in_features = w_i8.shape
    if w_i8.size == 0:
        return np.empty(w_i8.shape, dtype=np.float32)

    sc = np.asarray(scb, dtype=np.float32)
    if sc.ndim == 2 and sc.shape == (out_features, 1):
        sc_vec = sc.reshape(out_features)
    elif sc.ndim == 1 and sc.shape == (out_features,):
        sc_vec = sc
    else:
        raise ValueError(
            f"bitsandbytes 8-bit SCB shape {sc.shape} does not match out_features ({out_features},)."
        )
    if not np.all(np.isfinite(sc_vec)):
        raise ValueError("bitsandbytes 8-bit SCB contains non-finite values.")

    row_scales = (sc_vec / np.float32(scale_divisor)).reshape(out_features, 1)
    with np.errstate(over="ignore"):
        out = (w_i8.astype(np.float32) * row_scales).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("bitsandbytes 8-bit dequantization overflowed to non-finite values.")
    return np.ascontiguousarray(out, dtype=np.float32)



def unpack_hqq_weights(packed: ArrayLike, nbits: int) -> NDArray[np.uint8]:
    """Unpack HQQ unsigned packed uint8 weights for 2-, 4-, or 8-bit quantization (MSB-first within each byte)."""
    if isinstance(nbits, bool) or nbits not in HQQ_SUPPORTED_BITS:
        raise ValueError(f"Unsupported HQQ nbits {nbits!r}; expected one of {HQQ_SUPPORTED_BITS}.")
    pu = _as_uint8(packed, name="HQQ W_q")
    if nbits == 8:
        return pu.copy()
    if nbits == 4:
        out = np.empty((*pu.shape[:-1], pu.shape[-1] * 2), dtype=np.uint8)
        out[..., 0::2] = (pu >> np.uint8(4)) & np.uint8(0x0F)
        out[..., 1::2] = pu & np.uint8(0x0F)
        return out
    # nbits == 2
    out = np.empty((*pu.shape[:-1], pu.shape[-1] * 4), dtype=np.uint8)
    out[..., 0::4] = (pu >> np.uint8(6)) & np.uint8(0x03)
    out[..., 1::4] = (pu >> np.uint8(4)) & np.uint8(0x03)
    out[..., 2::4] = (pu >> np.uint8(2)) & np.uint8(0x03)
    out[..., 3::4] = pu & np.uint8(0x03)
    return out


def dequantize_hqq(
    packed: ArrayLike,
    scale: ArrayLike,
    zero: ArrayLike,
    *,
    nbits: int = 4,
    group_size: int | None = None,
    shape: tuple[int, ...] | None = None,
) -> NDArray[np.float32]:
    """Dequantize HQQ packed weights using `(q - zero) * scale` for 2-, 4-, or 8-bit weights."""
    q = unpack_hqq_weights(packed, nbits).astype(np.float32)
    sc = np.asarray(scale, dtype=np.float32)
    zp = np.asarray(zero, dtype=np.float32)
    if sc.size == 0 or zp.size == 0:
        raise ValueError("HQQ scale and zero tensors must be non-empty.")
    if not np.all(np.isfinite(sc)) or not np.all(np.isfinite(zp)):
        raise ValueError("HQQ scale and zero tensors must contain finite values.")

    if shape is not None:
        tshape = tuple(int(d) for d in shape)
        n_elem = int(np.prod(tshape))
        if n_elem > q.size:
            raise ValueError(f"HQQ target shape {tshape} ({n_elem} elements) exceeds unpacked count {q.size}.")
        q = q.reshape(-1)[:n_elem].reshape(tshape)

    if group_size is not None:
        gs = _as_positive_int(group_size, name="HQQ group_size")
        flat_q = q.reshape(-1)
        if flat_q.size % gs != 0:
            raise ValueError(f"HQQ element count ({flat_q.size}) must be divisible by group_size ({gs}).")
        n_groups = flat_q.size // gs
        if sc.size == n_groups and zp.size == n_groups:
            out = (flat_q.reshape(n_groups, gs) - zp.reshape(n_groups, 1)) * sc.reshape(n_groups, 1)
            return out.reshape(q.shape).astype(np.float32, copy=False)

    if sc.shape != zp.shape:
        raise ValueError(f"HQQ scale shape {sc.shape} does not match zero shape {zp.shape}.")
    try:
        out = (q - zp) * sc
    except ValueError as exc:
        raise ValueError(
            f"HQQ scale/zero shape {sc.shape} is not broadcastable to unpacked weight shape {q.shape}."
        ) from exc
    return out.astype(np.float32, copy=False)


def detect_extended_quantization_config(qcfg: dict[str, Any]) -> dict[str, Any]:
    """Detect MXFP4, NVFP4, bitsandbytes 4-bit, or HQQ from a `quantization_config` dict.

    Raises a clear `ValueError` for unsupported EXL2/AQLM/QuIP# or unknown `quant_method` values.
    """
    method = str(qcfg.get("quant_method", "")).strip().lower()
    if method in _UNSUPPORTED_QUANT_REASONS:
        raise _unsupported_quant_method_error(method)

    if method == "mxfp4":
        raw_bs = qcfg.get("block_size", qcfg.get("group_size", MXFP4_BLOCK))
        bs = _as_positive_int(raw_bs, name="MXFP4 block_size")
        if bs != MXFP4_BLOCK:
            raise ValueError(f"Unsupported MXFP4 block_size {bs}; OCP MXFP4 requires {MXFP4_BLOCK}.")
        return {"method": "mxfp4", "fmt": "e2m1", "scale_fmt": "e8m0", "block_size": MXFP4_BLOCK}

    if method == "nvfp4" or (
        method == "modelopt" and "nvfp4" in str(qcfg.get("quant_algo", qcfg.get("fmt", ""))).strip().lower()
    ):
        raw_gs = qcfg.get("group_size", qcfg.get("block_size", NVFP4_DEFAULT_GROUP_SIZE))
        gs = _as_positive_int(raw_gs, name="NVFP4 group_size")
        if gs % 2 != 0:
            raise ValueError(f"NVFP4 group_size must be even, got {gs}.")
        return {"method": "nvfp4", "fmt": "e2m1", "scale_fmt": "e4m3", "group_size": gs}

    if method in ("bitsandbytes", "bnb") or qcfg.get("load_in_4bit") is True or qcfg.get("load_in_8bit") is True:
        load_4bit = qcfg.get("load_in_4bit") is True
        load_8bit = qcfg.get("load_in_8bit") is True or (not load_4bit and qcfg.get("bits") == 8)
        if load_4bit and load_8bit:
            raise ValueError("bitsandbytes config cannot enable both load_in_4bit and load_in_8bit.")
        if load_8bit:
            raw_thresh = qcfg.get("llm_int8_threshold", 6.0)
            if isinstance(raw_thresh, bool) or not isinstance(raw_thresh, (int, float)) or not np.isfinite(float(raw_thresh)) or float(raw_thresh) < 0.0:
                raise ValueError(f"bitsandbytes llm_int8_threshold must be finite and >= 0, got {raw_thresh!r}.")
            return {
                "method": "bitsandbytes",
                "bits": 8,
                "quant_type": "int8",
                "llm_int8_threshold": float(raw_thresh),
                "has_fp16_weights": bool(qcfg.get("llm_int8_has_fp16_weight", False)),
            }
        qtype = str(qcfg.get("bnb_4bit_quant_type", "nf4")).strip().lower()
        if qtype not in ("nf4", "fp4"):
            raise ValueError(f"Unsupported bitsandbytes 4-bit quant_type {qtype!r}; expected 'nf4' or 'fp4'.")
        bs = _as_positive_int(qcfg.get("bnb_4bit_blocksize", qcfg.get("blocksize", 64)), name="bitsandbytes blocksize")
        return {
            "method": "bitsandbytes",
            "quant_type": qtype,
            "blocksize": bs,
            "double_quant": bool(qcfg.get("bnb_4bit_use_double_quant", False)),
        }

    if method == "hqq":
        raw_qp = qcfg.get("quant_params")
        qp_dict: dict[str, Any] = cast(dict[str, Any], raw_qp) if isinstance(raw_qp, dict) else {}
        raw_wqp = qp_dict.get("weight_quant_params")
        wqp: dict[str, Any] = cast(dict[str, Any], raw_wqp) if isinstance(raw_wqp, dict) else {}
        nbits = wqp.get("nbits", qcfg.get("nbits", qcfg.get("bits", 4)))
        if isinstance(nbits, bool) or nbits not in HQQ_SUPPORTED_BITS:
            raise ValueError(f"Unsupported HQQ nbits {nbits!r}; expected one of {HQQ_SUPPORTED_BITS}.")
        raw_gs = wqp.get("group_size", qcfg.get("group_size", 64))
        gs = None if raw_gs is None else _as_positive_int(raw_gs, name="HQQ group_size")
        return {
            "method": "hqq",
            "nbits": int(nbits),
            "group_size": gs,
            "axis": int(wqp.get("axis", qcfg.get("axis", 1))),
        }

    raise _unsupported_quant_method_error(method)


def dequantize_extended_tensor(
    prefix: str,
    tensors: dict[str, NDArray[Any]],
    quant_info: dict[str, Any],
) -> NDArray[Any]:
    """Dequantize a tensor prefix for MXFP4, NVFP4, bitsandbytes 4-bit, or HQQ safetensors dicts."""
    method = str(quant_info.get("method") or "").strip().lower()
    if method == "mxfp4":
        b_key = next((k for k in (f"{prefix}.blocks", f"{prefix}.weight") if k in tensors), None)
        s_key = next((k for k in (f"{prefix}.scales", f"{prefix}.weight_scale") if k in tensors), None)
        if b_key is None:
            raise ValueError(f"Missing MXFP4 blocks tensor for prefix {prefix!r}.")
        if s_key is None:
            raise ValueError(f"Missing MXFP4 scales tensor for prefix {prefix!r}.")
        return dequantize_mxfp4_safetensors(
            tensors[b_key],
            tensors[s_key],
            block_size=int(quant_info.get("block_size", MXFP4_BLOCK)),
        )

    if method == "nvfp4":
        w_key = next(
            (k for k in (f"{prefix}.weight_packed", f"{prefix}.weight", f"{prefix}.blocks") if k in tensors),
            None,
        )
        s_key = next(
            (k for k in (f"{prefix}.weight_scale", f"{prefix}.scales", f"{prefix}.block_scale") if k in tensors),
            None,
        )
        g_key = next(
            (
                k
                for k in (f"{prefix}.weight_scale_2", f"{prefix}.weight_global_scale", f"{prefix}.global_scale")
                if k in tensors
            ),
            None,
        )
        if w_key is None:
            raise ValueError(f"Missing NVFP4 packed weight tensor for prefix {prefix!r}.")
        if s_key is None:
            raise ValueError(f"Missing NVFP4 block_scales tensor for prefix {prefix!r}.")
        g_scale: ArrayLike | float = tensors[g_key] if g_key is not None else 1.0
        return dequantize_nvfp4(
            tensors[w_key],
            tensors[s_key],
            g_scale,
            group_size=int(quant_info.get("group_size", NVFP4_DEFAULT_GROUP_SIZE)),
        )

    if method == "bitsandbytes":
        w_key = f"{prefix}.weight" if f"{prefix}.weight" in tensors else prefix
        is_8bit = quant_info.get("bits") == 8 or str(quant_info.get("quant_type", "")).strip().lower() == "int8"
        if is_8bit:
            s_key = next(
                (
                    k
                    for k in (
                        f"{prefix}.SCB",
                        f"{prefix}.weight.SCB",
                        f"{prefix}.weight_scales",
                        f"{prefix}.weight.absmax",
                        f"{prefix}.absmax",
                    )
                    if k in tensors
                ),
                None,
            )
            if w_key not in tensors:
                raise ValueError(f"Missing bitsandbytes 8-bit weight tensor {w_key!r}.")
            if s_key is None:
                raise ValueError(f"Missing bitsandbytes 8-bit SCB/absmax tensor for prefix {prefix!r}.")
            return dequantize_bnb_8bit(tensors[w_key], tensors[s_key])
        a_key = next(
            (k for k in (f"{prefix}.weight.absmax", f"{prefix}.absmax") if k in tensors),
            None,
        )
        if w_key not in tensors:
            raise ValueError(f"Missing bitsandbytes packed weight tensor {w_key!r}.")
        if a_key is None:
            raise ValueError(f"Missing bitsandbytes absmax tensor for prefix {prefix!r}.")
        qs: dict[str, Any] = {}
        n_key = next(
            (k for k in (f"{prefix}.weight.nested_absmax", f"{prefix}.nested_absmax") if k in tensors),
            None,
        )
        m_key = next(
            (k for k in (f"{prefix}.weight.nested_quant_map", f"{prefix}.nested_quant_map") if k in tensors),
            None,
        )
        o_key = next(
            (k for k in (f"{prefix}.weight.nested_offset", f"{prefix}.nested_offset") if k in tensors),
            None,
        )
        if n_key is not None:
            qs["nested_absmax"] = tensors[n_key]
        if m_key is not None:
            qs["nested_quant_map"] = tensors[m_key]
        if o_key is not None:
            qs["nested_offset"] = float(np.asarray(tensors[o_key]).reshape(()))
        if "nested_blocksize" in quant_info:
            qs["nested_blocksize"] = quant_info["nested_blocksize"]
        return dequantize_bnb_4bit(
            tensors[w_key],
            tensors[a_key],
            quant_type=str(quant_info.get("quant_type", "nf4")),
            blocksize=int(quant_info.get("blocksize", 64)),
            quant_state=qs or None,
        )

    if method == "hqq":
        w_key = next((k for k in (f"{prefix}.W_q", f"{prefix}.weight") if k in tensors), None)
        s_key = f"{prefix}.scale" if f"{prefix}.scale" in tensors else None
        z_key = f"{prefix}.zero" if f"{prefix}.zero" in tensors else None
        if w_key is None:
            raise ValueError(f"Missing HQQ packed weight tensor (W_q) for prefix {prefix!r}.")
        if s_key is None:
            raise ValueError(f"Missing HQQ scale tensor for prefix {prefix!r}.")
        if z_key is None:
            raise ValueError(f"Missing HQQ zero tensor for prefix {prefix!r}.")
        return dequantize_hqq(
            tensors[w_key],
            tensors[s_key],
            tensors[z_key],
            nbits=int(quant_info.get("nbits", 4)),
            group_size=quant_info.get("group_size"),
        )

    raise _unsupported_quant_method_error(method)
