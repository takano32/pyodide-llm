"""T956.1 / T1533: Generic FP8 (E4M3FN / E5M2) per-tensor and 2D block quantization loader & streaming repacker.

Supports standard Hugging Face / DeepSeek / Qwen / PLaMo FP8 safetensors weights paired with
`weight_scale_inv` (scalar per-tensor, per-row, or 2D block e.g. 128x128).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Final, Literal, TypeGuard, cast

import numpy as np
import numpy.typing as npt
from engine.packing import quantize as quantize_int8

from convert.mxfp4 import pack_mxfp4_interleaved

RepackTarget = Literal["int8", "mxfp4", "q4_0", "q4_k", "float16", "float32"]
FP8Dtype = Literal["e4m3fn", "e5m2"]

VALID_REPACK_TARGETS: Final[frozenset[str]] = frozenset({"int8", "mxfp4", "q4_0", "q4_k", "float16", "float32"})
_E4M3_DTYPE_ALIASES: Final[frozenset[str]] = frozenset(
    {"e4m3", "e4m3fn", "float8_e4m3", "float8_e4m3fn", "f8_e4m3", "fp8_e4m3", "fp8_e4m3fn"}
)
_E5M2_DTYPE_ALIASES: Final[frozenset[str]] = frozenset(
    {"e5m2", "float8_e5m2", "f8_e5m2", "fp8_e5m2"}
)
FP8_E4M3_MAX: Final[float] = 448.0
FP8_E5M2_MAX: Final[float] = 57344.0


def normalize_fp8_dtype(dtype: str = "e4m3fn") -> FP8Dtype:
    """Normalize an FP8 dtype alias string to ``"e4m3fn"`` or ``"e5m2"``."""
    if not isinstance(cast(object, dtype), str):
        raise ValueError(f"Unsupported FP8 dtype {dtype!r}; expected 'e4m3fn' or 'e5m2'.")
    key = dtype.strip().lower()
    if key in _E4M3_DTYPE_ALIASES:
        return "e4m3fn"
    if key in _E5M2_DTYPE_ALIASES:
        return "e5m2"
    raise ValueError(f"Unsupported FP8 dtype {dtype!r}; expected 'e4m3fn' or 'e5m2'.")


def _is_valid_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_block_size(block_size: object) -> tuple[int, int]:
    if not isinstance(block_size, Sequence) or isinstance(block_size, (str, bytes, bytearray)):
        raise ValueError(f"FP8 block_size must be a 2-tuple of positive integers, got {block_size!r}.")
    seq = cast(Sequence[Any], block_size)
    if len(seq) != 2:
        raise ValueError(f"FP8 block_size must be a 2-tuple of positive integers, got {block_size!r}.")
    br, bc = seq[0], seq[1]
    if not _is_valid_int(br) or not _is_valid_int(bc) or br <= 0 or bc <= 0:
        raise ValueError(f"FP8 block_size must be positive, got {block_size!r}.")
    return int(br), int(bc)


def _as_uint8_view(raw: object) -> npt.NDArray[np.uint8]:
    if isinstance(raw, np.ndarray):
        arr = cast(npt.NDArray[Any], raw)
        if arr.dtype == np.uint8:
            return cast(npt.NDArray[np.uint8], arr)
        if arr.dtype == np.object_ or arr.dtype.kind in ("U", "S"):
            raise ValueError(f"Unsupported ndarray dtype {arr.dtype} for FP8 decode.")
        try:
            return arr.view(np.uint8)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cannot view ndarray of dtype {arr.dtype} as uint8: {exc}") from exc
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return np.frombuffer(cast(bytes | bytearray | memoryview, raw), dtype=np.uint8)
    raise ValueError(f"Expected bytes-like or numpy ndarray for FP8 decode, got {type(raw).__name__}.")


def _as_weight_u8(weight_u8: object) -> npt.NDArray[np.uint8]:
    if weight_u8 is None or isinstance(weight_u8, (bool, str, bytes, bytearray, memoryview)):
        raise ValueError(f"FP8 weight must be a uint8 array-like, got {type(cast(object, weight_u8)).__name__}.")
    arr = np.asarray(weight_u8)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"FP8 weight must have integer/uint8 dtype, got {arr.dtype}.")
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 255):
        raise ValueError("FP8 weight values must be in range [0, 255].")
    return arr.astype(np.uint8, copy=False)


def _as_float32_array(value: object, name: str) -> npt.NDArray[np.float32]:
    if value is None or isinstance(value, (bool, str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be a numeric array or scalar, got {type(cast(object, value)).__name__}.")
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not (
        np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)
    ):
        raise ValueError(f"{name} must be numeric, got dtype {raw.dtype}.")
    return raw.astype(np.float32, copy=False)


def _build_fp8_e4m3fn_lut() -> npt.NDArray[np.float32]:
    """Build exact 256-entry float32 lookup table for OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa)."""
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[code] = np.float32(np.nan)
        elif exp == 0:
            lut[code] = np.float32(sign * (2.0**-6) * (mant / 8.0))
        else:
            lut[code] = np.float32(sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0))
    lut.flags.writeable = False
    return lut


FP8_E4M3_LUT: Final[npt.NDArray[np.float32]] = _build_fp8_e4m3fn_lut()
_FINITE_CODES: Final[npt.NDArray[np.uint8]] = np.array(
    [c for c in range(256) if np.isfinite(FP8_E4M3_LUT[c])], dtype=np.uint8
)
_FINITE_VALS: Final[npt.NDArray[np.float32]] = FP8_E4M3_LUT[_FINITE_CODES]


def decode_fp8_e4m3(raw: bytes | bytearray | memoryview | npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """Decode raw FP8 E4M3FN bytes or uint8 array into float32 via lookup table."""
    u8 = _as_uint8_view(raw)
    return FP8_E4M3_LUT[u8]


def encode_fp8_e4m3(arr: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    """Quantize a finite float32 array to nearest OCP FP8 E4M3FN uint8 codes."""
    xf = _as_float32_array(arr, "FP8 E4M3 input")
    if xf.size == 0:
        return np.empty(xf.shape, dtype=np.uint8)
    if not np.all(np.isfinite(xf)):
        raise ValueError("FP8 E4M3 input contains non-finite values (NaN/Inf).")
    flat = np.clip(xf.reshape(-1), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    diffs = np.abs(flat[:, None] - _FINITE_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    return _FINITE_CODES[idx].reshape(xf.shape)


def _expand_fp8_scale(
    scale_inv: npt.NDArray[np.float32],
    shape: tuple[int, ...],
    block_size: tuple[int, int],
) -> npt.NDArray[np.float32]:
    br, bc = _validate_block_size(block_size)
    if any(dim < 0 for dim in shape):
        raise ValueError(f"FP8 weight shape must be non-negative, got {shape}.")
    s = np.asarray(scale_inv, dtype=np.float32)
    if s.size == 0:
        raise ValueError("FP8 weight_scale_inv is empty.")
    if not np.all(np.isfinite(s)):
        raise ValueError("FP8 weight_scale_inv contains non-finite values.")
    if s.size == 1:
        return np.broadcast_to(s.reshape(()), shape)
    if len(shape) != 2:
        raise ValueError(f"Block FP8 scaling requires a 2D weight tensor, got shape {shape}.")
    rows, cols = shape
    if s.shape == (rows,) or s.shape == (rows, 1):
        return np.broadcast_to(s.reshape(rows, 1), shape)
    if s.ndim != 2:
        raise ValueError(f"Unsupported FP8 scale_inv shape {s.shape} for weight shape {shape}.")
    exp_r = (rows + br - 1) // br
    exp_c = (cols + bc - 1) // bc
    if s.shape != (exp_r, exp_c):
        raise ValueError(
            f"FP8 scale_inv shape {s.shape} does not match expected block grid {(exp_r, exp_c)} "
            f"for weight shape {shape} and block_size {block_size}."
        )
    expanded = np.repeat(np.repeat(s, br, axis=0), bc, axis=1)
    return expanded[:rows, :cols]


def dequantize_fp8_e4m3(
    weight_u8: npt.ArrayLike,
    scale_inv: npt.ArrayLike | float | None,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> npt.NDArray[np.float32]:
    """Dequantize an FP8 E4M3FN weight tensor using per-tensor, per-row, or 2D block `weight_scale_inv`."""
    if scale_inv is None:
        raise ValueError("FP8 weight_scale_inv is missing.")
    wu = _as_weight_u8(weight_u8)
    scale_arr = _as_float32_array(scale_inv, "FP8 weight_scale_inv")
    decoded = decode_fp8_e4m3(wu)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("FP8 weight contains NaN codes (0x7F/0xFF).")
    scale = _expand_fp8_scale(scale_arr, wu.shape, block_size)
    with np.errstate(over="ignore"):
        out = (decoded * scale).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("FP8 dequantization overflowed to non-finite values.")
    return out


def _build_fp8_e5m2_lut() -> npt.NDArray[np.float32]:
    """Build exact 256-entry float32 lookup table for OCP FP8 E5M2 (1 sign, 5 exp bias=15, 2 mantissa)."""
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 2) & 0x1F
        mant = code & 0x03
        if exp == 0x1F:
            lut[code] = np.float32(sign * np.inf if mant == 0 else np.nan)
        elif exp == 0:
            lut[code] = np.float32(sign * (2.0**-14) * (mant / 4.0))
        else:
            lut[code] = np.float32(sign * (2.0 ** (exp - 15)) * (1.0 + mant / 4.0))
    lut.flags.writeable = False
    return lut


FP8_E5M2_LUT: Final[npt.NDArray[np.float32]] = _build_fp8_e5m2_lut()
_E5M2_FINITE_CODES: Final[npt.NDArray[np.uint8]] = np.array(
    [c for c in range(256) if np.isfinite(FP8_E5M2_LUT[c])], dtype=np.uint8
)
_E5M2_FINITE_VALS: Final[npt.NDArray[np.float32]] = FP8_E5M2_LUT[_E5M2_FINITE_CODES]


def decode_fp8_e5m2(raw: bytes | bytearray | memoryview | npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """Decode raw FP8 E5M2 bytes or uint8 array into float32 via lookup table."""
    u8 = _as_uint8_view(raw)
    return FP8_E5M2_LUT[u8]


def encode_fp8_e5m2(arr: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    """Quantize a finite float32 array to nearest OCP FP8 E5M2 uint8 codes."""
    xf = _as_float32_array(arr, "FP8 E5M2 input")
    if xf.size == 0:
        return np.empty(xf.shape, dtype=np.uint8)
    if not np.all(np.isfinite(xf)):
        raise ValueError("FP8 E5M2 input contains non-finite values (NaN/Inf).")
    flat = np.clip(xf.reshape(-1), -FP8_E5M2_MAX, FP8_E5M2_MAX)
    diffs = np.abs(flat[:, None] - _E5M2_FINITE_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    return _E5M2_FINITE_CODES[idx].reshape(xf.shape)


def dequantize_fp8_e5m2(
    weight_u8: npt.ArrayLike,
    scale_inv: npt.ArrayLike | float | None,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> npt.NDArray[np.float32]:
    """Dequantize an FP8 E5M2 weight tensor using per-tensor, per-row, or 2D block `weight_scale_inv`."""
    if scale_inv is None:
        raise ValueError("FP8 weight_scale_inv is missing.")
    wu = _as_weight_u8(weight_u8)
    scale_arr = _as_float32_array(scale_inv, "FP8 weight_scale_inv")
    decoded = decode_fp8_e5m2(wu)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("FP8 E5M2 weight contains non-finite codes (Inf/NaN).")
    scale = _expand_fp8_scale(scale_arr, wu.shape, block_size)
    with np.errstate(over="ignore"):
        out = (decoded * scale).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("FP8 E5M2 dequantization overflowed to non-finite values.")
    return out


def decode_fp8(
    raw: bytes | bytearray | memoryview | npt.NDArray[Any],
    *,
    dtype: str = "e4m3fn",
) -> npt.NDArray[np.float32]:
    """Decode raw FP8 (E4M3FN or E5M2) bytes or uint8 array into float32 via lookup table."""
    fmt = normalize_fp8_dtype(dtype)
    if fmt == "e5m2":
        return decode_fp8_e5m2(raw)
    return decode_fp8_e4m3(raw)


def encode_fp8(
    arr: npt.ArrayLike,
    *,
    dtype: str = "e4m3fn",
) -> npt.NDArray[np.uint8]:
    """Quantize a finite float32 array to nearest OCP FP8 (E4M3FN or E5M2) uint8 codes."""
    fmt = normalize_fp8_dtype(dtype)
    if fmt == "e5m2":
        return encode_fp8_e5m2(arr)
    return encode_fp8_e4m3(arr)


def dequantize_fp8(
    weight_u8: npt.ArrayLike,
    scale_inv: npt.ArrayLike | float | None,
    *,
    dtype: str = "e4m3fn",
    block_size: tuple[int, int] = (128, 128),
) -> npt.NDArray[np.float32]:
    """Dequantize an FP8 E4M3FN or E5M2 weight tensor using per-tensor, per-row, or 2D block `weight_scale_inv`."""
    fmt = normalize_fp8_dtype(dtype)
    if fmt == "e5m2":
        return dequantize_fp8_e5m2(weight_u8, scale_inv, block_size=block_size)
    return dequantize_fp8_e4m3(weight_u8, scale_inv, block_size=block_size)


def pack_q4_0_blocks(arr: npt.ArrayLike) -> bytes:
    """Pack float32 array (last dim multiple of 32) into ggml Q4_0 18-byte blocks (f16 scale + 16 nibble bytes)."""
    xf = _as_float32_array(arr, "Q4_0 input")
    if xf.ndim == 0:
        raise ValueError("Q4_0 input must be at least 1D.")
    if xf.shape[-1] % 32 != 0:
        raise ValueError(f"Q4_0 last dimension must be a multiple of 32, got {xf.shape[-1]}.")
    if xf.size == 0:
        return b""
    if not np.all(np.isfinite(xf)):
        raise ValueError("Q4_0 input contains non-finite values (NaN/Inf).")
    flat = xf.reshape(-1, 32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    with np.errstate(over="ignore"):
        scales = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    if not np.all(np.isfinite(scales_f32)):
        raise ValueError("Q4_0 block scale overflowed float16 range.")
    inv = np.divide(1.0, scales_f32, out=np.zeros_like(scales_f32), where=scales_f32 > 0.0)
    q = np.clip(np.rint(flat * inv) + 8.0, 0.0, 15.0).astype(np.uint8)
    packed_nibbles = (q[:, :16] | (q[:, 16:] << np.uint8(4))).astype(np.uint8)
    scale_bytes = scales.view(np.uint8).reshape(-1, 2)
    return np.concatenate([scale_bytes, packed_nibbles], axis=1).tobytes()


def stream_repack_fp8(
    weight_u8: npt.ArrayLike,
    scale_inv: npt.ArrayLike | float | None,
    *,
    target: str = "int8",
    block_size: tuple[int, int] = (128, 128),
    row_chunk: int = 128,
    dtype: str = "e4m3fn",
) -> Iterator[bytes | tuple[npt.NDArray[Any], npt.NDArray[Any]]]:
    """Stream-repack a 2D FP8 (E4M3FN or E5M2) weight matrix row-by-row into int8, mxfp4, q4_0, float16, or float32."""
    fmt = normalize_fp8_dtype(dtype)
    if scale_inv is None:
        raise ValueError("FP8 weight_scale_inv is missing.")
    wu = _as_weight_u8(weight_u8)
    if wu.ndim != 2:
        raise ValueError(f"stream_repack_fp8 requires a 2D weight tensor, got shape {wu.shape}.")
    if not isinstance(cast(object, target), str) or target not in VALID_REPACK_TARGETS:
        raise ValueError(f"Unsupported FP8 repack target {target!r}.")
    if not _is_valid_int(row_chunk) or row_chunk <= 0:
        raise ValueError(f"row_chunk must be a positive integer, got {row_chunk!r}.")
    br, bc = _validate_block_size(block_size)
    rows, _cols = wu.shape
    scale_arr = _as_float32_array(scale_inv, "FP8 weight_scale_inv")
    # Validate full scale shape up front before streaming
    _expand_fp8_scale(scale_arr, wu.shape, (br, bc))
    step = int(row_chunk)
    if scale_arr.ndim == 2 and scale_arr.shape != (rows, 1) and step % br != 0:
        step = br

    def _iter_chunks() -> Iterator[bytes | tuple[npt.NDArray[Any], npt.NDArray[Any]]]:
        for r0 in range(0, rows, step):
            r1 = min(r0 + step, rows)
            sub_w = wu[r0:r1]
            if scale_arr.size == 1:
                sub_s: npt.NDArray[np.float32] = scale_arr
            elif scale_arr.shape == (rows,) or scale_arr.shape == (rows, 1):
                sub_s = scale_arr[r0:r1]
            else:
                b0 = r0 // br
                b1 = (r1 + br - 1) // br
                sub_s = scale_arr[b0:b1]
            chunk_f32 = dequantize_fp8(sub_w, sub_s, dtype=fmt, block_size=(br, bc))
            if target == "int8":
                yield quantize_int8(chunk_f32)
            elif target == "mxfp4":
                yield pack_mxfp4_interleaved(chunk_f32)
            elif target in ("q4_0", "q4_k"):
                yield pack_q4_0_blocks(chunk_f32)
            elif target == "float16":
                yield chunk_f32.astype(np.float16).tobytes()
            else:
                yield chunk_f32.astype(np.float32).tobytes()

    return _iter_chunks()
