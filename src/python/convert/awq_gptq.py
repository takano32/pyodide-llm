"""T956.2, T3111, T3137.2.3: AWQ and GPTQ multi-bit (2/3/4/8-bit) int32-packed safetensors unpacker, dequantizer, and repacker.

Supports:
- AWQ 2/3/4/8-bit (4-bit GEMM pack order [0, 2, 4, 6, 1, 3, 5, 7], 2/8-bit sequential int32 pack,
  3-bit 32-values-per-3-words pack, arbitrary group_size e.g. 32/64/128, optional sym)
- GPTQ 2/3/4/8-bit (sequential int32 pack for 2/4/8-bit, 32-values-per-3-words pack for 3-bit,
  qzeros + zero_offset, arbitrary group_size e.g. 32/64/128, optional desc_act g_idx, optional sym)
- Streaming repack into int8, mxfp4, q4_0, float16, or float32
"""
from __future__ import annotations

from typing import Any, cast

import numpy as np
from engine.packing import quantize as quantize_int8
from numpy.typing import NDArray

from convert.fp8 import pack_q4_0_blocks
from convert.mxfp4 import pack_mxfp4_interleaved

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
SUPPORTED_BITS = (2, 3, 4, 8)


def _check_bits(bits: int) -> int:
    raw_bits: object = cast(object, bits)
    if isinstance(raw_bits, bool) or not isinstance(raw_bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(
            f"Unsupported quantization bit width {bits!r}; supported AWQ/GPTQ bit widths are {SUPPORTED_BITS}."
        )
    return bits


def _check_group_size(group_size: object, label: str) -> int:
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"{label} group_size must be a positive integer, got {group_size!r}.")
    return group_size


def _check_zero_offset(zero_offset: object, *, bits: int = 4) -> int:
    max_val = (1 << bits) - 1
    if isinstance(zero_offset, bool) or not isinstance(zero_offset, int) or not (0 <= zero_offset <= max_val):
        raise ValueError(f"GPTQ zero_offset must be an integer in [0, {max_val}] for {bits}-bit, got {zero_offset!r}.")
    return zero_offset


def _check_required(name: str, arr: NDArray[Any] | None) -> NDArray[Any]:
    if arr is None:
        raise ValueError(f"Missing required quantized tensor: {name}.")
    out = np.asarray(arr)
    if out.size == 0:
        raise ValueError(f"Quantized tensor {name} is empty.")
    return out


def _check_int_array(name: str, arr: NDArray[Any]) -> NDArray[Any]:
    out = np.asarray(arr)
    if out.dtype == np.bool_ or not np.issubdtype(out.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {out.dtype}.")
    return out


def _check_scales(label: str, scales: NDArray[Any] | None) -> NDArray[Any]:
    raw = _check_required("scales", scales)
    if raw.dtype == np.bool_ or not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        raise ValueError(f"{label} scales must have a real numeric dtype, got {raw.dtype}.")
    sc = raw.astype(np.float32, copy=False)
    if not np.all(np.isfinite(sc)):
        raise ValueError(f"{label} scales contain non-finite values.")
    return sc


def _unpack_3bit_axis(packed_u32: NDArray[Any], *, axis: int, label: str) -> NDArray[Any]:
    """Unpack 3-bit values packed as 32 values per 3 little-endian uint32 words along `axis` (0 or 1)."""
    if packed_u32.ndim != 2:
        raise ValueError(f"{label} must be 2D, got shape {packed_u32.shape}.")
    packed_dim = packed_u32.shape[axis]
    if packed_dim % 3 != 0:
        raise ValueError(f"{label} 3-bit packed dimension along axis {axis} ({packed_dim}) must be divisible by 3.")
    n_groups = packed_dim // 3
    if axis == 0:
        # Shape: (n_groups, 3, cols) -> (n_groups, 32, cols) -> (n_groups * 32, cols)
        cols = packed_u32.shape[1]
        g = packed_u32.reshape(n_groups, 3, cols)
        w0, w1, w2 = g[:, 0, :], g[:, 1, :], g[:, 2, :]
        out = np.empty((n_groups, 32, cols), dtype=np.uint8)
        for k in range(10):
            out[:, k, :] = ((w0 >> np.uint32(3 * k)) & np.uint32(0x07)).astype(np.uint8)
        out[:, 10, :] = (((w0 >> np.uint32(30)) & np.uint32(0x03)) | ((w1 & np.uint32(0x01)) << np.uint32(2))).astype(np.uint8)
        for k in range(10):
            out[:, 11 + k, :] = ((w1 >> np.uint32(1 + 3 * k)) & np.uint32(0x07)).astype(np.uint8)
        out[:, 21, :] = (((w1 >> np.uint32(31)) & np.uint32(0x01)) | ((w2 & np.uint32(0x03)) << np.uint32(1))).astype(np.uint8)
        for k in range(10):
            out[:, 22 + k, :] = ((w2 >> np.uint32(2 + 3 * k)) & np.uint32(0x07)).astype(np.uint8)
        return out.reshape(n_groups * 32, cols)

    # axis == 1: (rows, n_groups, 3) -> (rows, n_groups, 32) -> (rows, n_groups * 32)
    rows = packed_u32.shape[0]
    g = packed_u32.reshape(rows, n_groups, 3)
    w0, w1, w2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
    out = np.empty((rows, n_groups, 32), dtype=np.uint8)
    for k in range(10):
        out[:, :, k] = ((w0 >> np.uint32(3 * k)) & np.uint32(0x07)).astype(np.uint8)
    out[:, :, 10] = (((w0 >> np.uint32(30)) & np.uint32(0x03)) | ((w1 & np.uint32(0x01)) << np.uint32(2))).astype(np.uint8)
    for k in range(10):
        out[:, :, 11 + k] = ((w1 >> np.uint32(1 + 3 * k)) & np.uint32(0x07)).astype(np.uint8)
    out[:, :, 21] = (((w1 >> np.uint32(31)) & np.uint32(0x01)) | ((w2 & np.uint32(0x03)) << np.uint32(1))).astype(np.uint8)
    for k in range(10):
        out[:, :, 22 + k] = ((w2 >> np.uint32(2 + 3 * k)) & np.uint32(0x07)).astype(np.uint8)
    return out.reshape(rows, n_groups * 32)


def _pack_3bit_axis(values_u8: NDArray[Any], *, axis: int, label: str) -> NDArray[Any]:
    """Pack 3-bit uint8 values (multiple of 32 along `axis`) into 3 int32 words per 32 values."""
    if values_u8.ndim != 2:
        raise ValueError(f"{label} must be 2D, got shape {values_u8.shape}.")
    dim = values_u8.shape[axis]
    if dim % 32 != 0:
        raise ValueError(f"{label} 3-bit dimension along axis {axis} ({dim}) must be divisible by 32.")
    n_groups = dim // 32
    v = (values_u8 & np.uint8(0x07)).astype(np.uint32)
    if axis == 0:
        cols = v.shape[1]
        g = v.reshape(n_groups, 32, cols)
        w0 = np.zeros((n_groups, cols), dtype=np.uint32)
        w1 = np.zeros((n_groups, cols), dtype=np.uint32)
        w2 = np.zeros((n_groups, cols), dtype=np.uint32)
        for k in range(10):
            w0 |= g[:, k, :] << np.uint32(3 * k)
        w0 |= (g[:, 10, :] & np.uint32(0x03)) << np.uint32(30)
        w1 |= (g[:, 10, :] >> np.uint32(2)) & np.uint32(0x01)
        for k in range(10):
            w1 |= g[:, 11 + k, :] << np.uint32(1 + 3 * k)
        w1 |= (g[:, 21, :] & np.uint32(0x01)) << np.uint32(31)
        w2 |= (g[:, 21, :] >> np.uint32(1)) & np.uint32(0x03)
        for k in range(10):
            w2 |= g[:, 22 + k, :] << np.uint32(2 + 3 * k)
        return np.stack([w0, w1, w2], axis=1).reshape(n_groups * 3, cols).view(np.int32)

    rows = v.shape[0]
    g = v.reshape(rows, n_groups, 32)
    w0 = np.zeros((rows, n_groups), dtype=np.uint32)
    w1 = np.zeros((rows, n_groups), dtype=np.uint32)
    w2 = np.zeros((rows, n_groups), dtype=np.uint32)
    for k in range(10):
        w0 |= g[:, :, k] << np.uint32(3 * k)
    w0 |= (g[:, :, 10] & np.uint32(0x03)) << np.uint32(30)
    w1 |= (g[:, :, 10] >> np.uint32(2)) & np.uint32(0x01)
    for k in range(10):
        w1 |= g[:, :, 11 + k] << np.uint32(1 + 3 * k)
    w1 |= (g[:, :, 21] & np.uint32(0x01)) << np.uint32(31)
    w2 |= (g[:, :, 21] >> np.uint32(1)) & np.uint32(0x03)
    for k in range(10):
        w2 |= g[:, :, 22 + k] << np.uint32(2 + 3 * k)
    return np.stack([w0, w1, w2], axis=2).reshape(rows, n_groups * 3).view(np.int32)


def unpack_awq_int32(packed: NDArray[Any], *, bits: int = 4) -> NDArray[Any]:
    """Unpack AWQ int32 array into uint8 values `(R, C)` for 2-, 3-, 4-, or 8-bit quantization."""
    bits = _check_bits(bits)
    p = _check_int_array("AWQ packed tensor", packed).astype(np.int32, copy=False).view(np.uint32)
    if p.ndim != 2:
        raise ValueError(f"AWQ packed tensor must be 2D, got shape {p.shape}.")
    if bits == 3:
        return _unpack_3bit_axis(p, axis=1, label="AWQ packed tensor")
    rows, cols_packed = p.shape
    pack_factor = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    order = AWQ_ORDER if bits == 4 else tuple(range(pack_factor))
    out = np.empty((rows, cols_packed, pack_factor), dtype=np.uint8)
    for logical_idx, slot_pos in enumerate(order):
        out[:, :, logical_idx] = ((p >> np.uint32(bits * slot_pos)) & mask).astype(np.uint8)
    return out.reshape(rows, cols_packed * pack_factor)


def pack_awq_int32(values: NDArray[Any], *, bits: int = 4) -> NDArray[Any]:
    """Pack uint8 values `(R, C)` into AWQ int32 for 2-, 3-, 4-, or 8-bit quantization."""
    bits = _check_bits(bits)
    v = _check_int_array("AWQ values", values).astype(np.uint8, copy=False)
    if v.ndim != 2:
        raise ValueError(f"AWQ values must be 2D, got shape {v.shape}.")
    if bits == 3:
        return _pack_3bit_axis(v, axis=1, label="AWQ values")
    pack_factor = 32 // bits
    if v.shape[1] % pack_factor != 0:
        raise ValueError(f"AWQ values must be 2D with columns divisible by {pack_factor} for {bits}-bit, got shape {v.shape}.")
    rows, cols = v.shape
    mask = np.uint8((1 << bits) - 1)
    order = AWQ_ORDER if bits == 4 else tuple(range(pack_factor))
    grouped = (v & mask).reshape(rows, cols // pack_factor, pack_factor).astype(np.uint32)
    packed = np.zeros((rows, cols // pack_factor), dtype=np.uint32)
    for logical_idx, slot_pos in enumerate(order):
        packed |= grouped[:, :, logical_idx] << np.uint32(bits * slot_pos)
    return packed.view(np.int32)


def dequantize_awq_4bit(
    qweight: NDArray[Any] | None,
    qzeros: NDArray[Any] | None,
    scales: NDArray[Any] | None,
    *,
    group_size: int = 128,
    bits: int = 4,
    sym: bool = False,
    transpose: bool = True,
) -> NDArray[Any]:
    """Dequantize AWQ 2/3/4/8-bit `(qweight, qzeros, scales)` into float32.

    When `sym=True` and `qzeros` is `None`, uses symmetric zero-point `2^(bits - 1)`.
    By default returns `(out_features, in_features)` matching linear layer weight layout (`transpose=True`).
    """
    bits = _check_bits(bits)
    raw_sym: object = cast(object, sym)
    if not isinstance(raw_sym, bool):
        raise ValueError(f"AWQ sym must be a boolean, got {sym!r}.")
    group_size = _check_group_size(group_size, "AWQ")
    qw = _check_required("qweight", qweight)
    sc = _check_scales("AWQ", scales)

    w_u = unpack_awq_int32(qw, bits=bits)  # (in_features, out_features)
    in_features, out_features = w_u.shape
    if in_features % group_size != 0:
        raise ValueError(f"AWQ in_features ({in_features}) must be divisible by group_size ({group_size}).")
    n_groups = in_features // group_size
    if qzeros is None:
        if not sym:
            raise ValueError("Missing required quantized tensor: qzeros.")
        z_u = np.full((n_groups, out_features), 1 << (bits - 1), dtype=np.uint8)
    else:
        qz = _check_required("qzeros", qzeros)
        z_u = unpack_awq_int32(qz, bits=bits)  # (n_groups, out_features)
    if z_u.shape != (n_groups, out_features):
        raise ValueError(f"AWQ qzeros unpacked shape {z_u.shape} does not match {(n_groups, out_features)}.")
    if sc.shape != (n_groups, out_features):
        raise ValueError(f"AWQ scales shape {sc.shape} does not match {(n_groups, out_features)}.")

    w_grouped = w_u.reshape(n_groups, group_size, out_features).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        deq = (w_grouped - z_u[:, None, :].astype(np.float32)) * sc[:, None, :]
    mat = deq.reshape(in_features, out_features)
    if not np.all(np.isfinite(mat)):
        raise ValueError("AWQ dequantized weights contain non-finite values.")
    return np.ascontiguousarray(mat.T if transpose else mat, dtype=np.float32)


dequantize_awq = dequantize_awq_4bit


def unpack_gptq_qweight(qweight: NDArray[Any], *, bits: int = 4) -> NDArray[Any]:
    """Unpack GPTQ int32 qweight into uint8 `(in_features, out_features)` for 2-, 3-, 4-, or 8-bit."""
    bits = _check_bits(bits)
    p = _check_int_array("GPTQ qweight", qweight).astype(np.int32, copy=False).view(np.uint32)
    if p.ndim != 2:
        raise ValueError(f"GPTQ qweight must be 2D, got shape {p.shape}.")
    if bits == 3:
        return _unpack_3bit_axis(p, axis=0, label="GPTQ qweight")
    rows_packed, out_features = p.shape
    pack_factor = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    out = np.empty((rows_packed, pack_factor, out_features), dtype=np.uint8)
    for k in range(pack_factor):
        out[:, k, :] = ((p >> np.uint32(bits * k)) & mask).astype(np.uint8)
    return out.reshape(rows_packed * pack_factor, out_features)


def pack_gptq_qweight(values: NDArray[Any], *, bits: int = 4) -> NDArray[Any]:
    """Pack uint8 `(in_features, out_features)` into GPTQ int32 qweight for 2-, 3-, 4-, or 8-bit."""
    bits = _check_bits(bits)
    v = _check_int_array("GPTQ values", values).astype(np.uint8, copy=False)
    if v.ndim != 2:
        raise ValueError(f"GPTQ values must be 2D, got shape {v.shape}.")
    if bits == 3:
        return _pack_3bit_axis(v, axis=0, label="GPTQ values")
    pack_factor = 32 // bits
    if v.shape[0] % pack_factor != 0:
        raise ValueError(f"GPTQ values must be 2D with rows divisible by {pack_factor} for {bits}-bit, got shape {v.shape}.")
    in_features, out_features = v.shape
    mask = np.uint8((1 << bits) - 1)
    grouped = (v & mask).reshape(in_features // pack_factor, pack_factor, out_features).astype(np.uint32)
    packed = np.zeros((in_features // pack_factor, out_features), dtype=np.uint32)
    for k in range(pack_factor):
        packed |= grouped[:, k, :] << np.uint32(bits * k)
    return packed.view(np.int32)


def unpack_gptq_qzeros(qzeros: NDArray[Any], *, zero_offset: int = 1, bits: int = 4) -> NDArray[Any]:
    """Unpack GPTQ int32 qzeros into integer zero-points `(n_groups, out_features)` for 2-, 3-, 4-, or 8-bit."""
    bits = _check_bits(bits)
    zero_offset = _check_zero_offset(zero_offset, bits=bits)
    p = _check_int_array("GPTQ qzeros", qzeros).astype(np.int32, copy=False).view(np.uint32)
    if p.ndim != 2:
        raise ValueError(f"GPTQ qzeros must be 2D, got shape {p.shape}.")
    if bits == 3:
        raw = _unpack_3bit_axis(p, axis=1, label="GPTQ qzeros")
        return (raw.astype(np.uint16) + np.uint16(zero_offset)).astype(np.uint8)
    n_groups, cols_packed = p.shape
    pack_factor = 32 // bits
    mask = np.uint32((1 << bits) - 1)
    out_dtype = np.uint16 if (bits == 8 and zero_offset > 0) else np.uint8
    out = np.empty((n_groups, cols_packed, pack_factor), dtype=out_dtype)
    for k in range(pack_factor):
        out[:, :, k] = ((p >> np.uint32(bits * k)) & mask).astype(out_dtype) + out_dtype(zero_offset)
    return out.reshape(n_groups, cols_packed * pack_factor)


def pack_gptq_qzeros(zeros: NDArray[Any], *, zero_offset: int = 1, bits: int = 4) -> NDArray[Any]:
    """Pack zero-points `(n_groups, out_features)` into GPTQ int32 qzeros for 2-, 3-, 4-, or 8-bit."""
    bits = _check_bits(bits)
    zero_offset = _check_zero_offset(zero_offset, bits=bits)
    z = _check_int_array("GPTQ zeros", zeros).astype(np.int32, copy=False)
    if z.ndim != 2:
        raise ValueError(f"GPTQ zeros must be 2D, got shape {z.shape}.")
    mask_int = (1 << bits) - 1
    if bits == 3:
        stored_u8 = ((z - zero_offset) & mask_int).astype(np.uint8)
        return _pack_3bit_axis(stored_u8, axis=1, label="GPTQ zeros")
    pack_factor = 32 // bits
    if z.shape[1] % pack_factor != 0:
        raise ValueError(f"GPTQ zeros must be 2D with columns divisible by {pack_factor} for {bits}-bit, got shape {z.shape}.")
    n_groups, out_features = z.shape
    stored = ((z - zero_offset) & mask_int).reshape(n_groups, out_features // pack_factor, pack_factor).astype(np.uint32)
    packed = np.zeros((n_groups, out_features // pack_factor), dtype=np.uint32)
    for k in range(pack_factor):
        packed |= stored[:, :, k] << np.uint32(bits * k)
    return packed.view(np.int32)


def dequantize_gptq_4bit(
    qweight: NDArray[Any] | None,
    qzeros: NDArray[Any] | None,
    scales: NDArray[Any] | None,
    *,
    group_size: int = 128,
    g_idx: NDArray[Any] | None = None,
    bits: int = 4,
    zero_offset: int = 1,
    sym: bool = False,
    desc_act: bool | None = None,
    transpose: bool = True,
) -> NDArray[Any]:
    """Dequantize GPTQ 2/3/4/8-bit `(qweight, qzeros, scales, optional g_idx)` into float32.

    Handles standard sequential groups (`g_idx=None`), `desc_act` permuted group indices (`g_idx`),
    and symmetric quantization (`sym=True`, allowing omitted `qzeros` with zero-point `2^(bits - 1)`).
    Returns `(out_features, in_features)` when `transpose=True` (default).
    """
    bits = _check_bits(bits)
    raw_sym: object = cast(object, sym)
    if not isinstance(raw_sym, bool):
        raise ValueError(f"GPTQ sym must be a boolean, got {sym!r}.")
    raw_desc_act: object = cast(object, desc_act)
    if raw_desc_act is not None and not isinstance(raw_desc_act, bool):
        raise ValueError(f"GPTQ desc_act must be a boolean or None, got {desc_act!r}.")
    if desc_act is True and g_idx is None:
        raise ValueError("GPTQ desc_act=True requires g_idx.")
    group_size = _check_group_size(group_size, "GPTQ")
    zero_offset = _check_zero_offset(zero_offset, bits=bits)
    qw = _check_required("qweight", qweight)
    sc = _check_scales("GPTQ", scales)

    w_u = unpack_gptq_qweight(qw, bits=bits)  # (in_features, out_features)
    in_features, out_features = w_u.shape
    if in_features % group_size != 0:
        raise ValueError(f"GPTQ in_features ({in_features}) must be divisible by group_size ({group_size}).")
    n_groups = in_features // group_size
    if qzeros is None:
        if not sym:
            raise ValueError("Missing required quantized tensor: qzeros.")
        z_u = np.full((n_groups, out_features), 1 << (bits - 1), dtype=np.uint16)
    else:
        qz = _check_required("qzeros", qzeros)
        z_u = unpack_gptq_qzeros(qz, zero_offset=zero_offset, bits=bits)  # (n_groups, out_features)
    if z_u.shape != (n_groups, out_features):
        raise ValueError(f"GPTQ qzeros unpacked shape {z_u.shape} does not match {(n_groups, out_features)}.")
    if sc.shape != (n_groups, out_features):
        raise ValueError(f"GPTQ scales shape {sc.shape} does not match {(n_groups, out_features)}.")

    if g_idx is not None:
        g_raw = _check_int_array("GPTQ g_idx", g_idx)
        g = g_raw.astype(np.int64, copy=False)
        if g.shape != (in_features,):
            raise ValueError(f"GPTQ g_idx shape {g.shape} does not match in_features ({in_features},).")
        if np.any(g < 0) or np.any(g >= n_groups):
            raise ValueError(f"GPTQ g_idx values must be in [0, {n_groups - 1}].")
        row_zeros = z_u[g].astype(np.float32)
        row_scales = sc[g]
        with np.errstate(over="ignore", invalid="ignore"):
            mat = (w_u.astype(np.float32) - row_zeros) * row_scales
    else:
        w_grouped = w_u.reshape(n_groups, group_size, out_features).astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            mat = ((w_grouped - z_u[:, None, :].astype(np.float32)) * sc[:, None, :]).reshape(in_features, out_features)

    if not np.all(np.isfinite(mat)):
        raise ValueError("GPTQ dequantized weights contain non-finite values.")
    return np.ascontiguousarray(mat.T if transpose else mat, dtype=np.float32)


dequantize_gptq = dequantize_gptq_4bit


def repack_weight_matrix(weight_f32: NDArray[Any], *, target: str = "int8") -> bytes | tuple[NDArray[Any], NDArray[Any]]:
    """Repack a dequantized 2D float32 weight matrix into int8, mxfp4, q4_0, float16, or float32."""
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim != 2 or w.size == 0:
        raise ValueError(f"Repack weight matrix must be non-empty 2D, got shape {w.shape}.")
    if not np.all(np.isfinite(w)):
        raise ValueError("Repack weight matrix contains non-finite values.")
    if target == "int8":
        return quantize_int8(w)
    if target == "mxfp4":
        return pack_mxfp4_interleaved(w)
    if target in ("q4_0", "q4_k"):
        return pack_q4_0_blocks(w)
    if target == "float16":
        return w.astype(np.float16).tobytes()
    if target == "float32":
        return w.astype(np.float32).tobytes()
    raise ValueError(f"Unsupported repack target {target!r}.")
