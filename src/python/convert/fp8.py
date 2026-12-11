"""T956.1: Generic FP8 (E4M3FN) per-tensor and 2D block quantization loader & streaming repacker.

Supports standard Hugging Face / DeepSeek / Qwen / PLaMo FP8 safetensors weights paired with
`weight_scale_inv` (scalar per-tensor, per-row, or 2D block e.g. 128x128).
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from engine.packing import quantize as quantize_int8

from convert.mxfp4 import pack_mxfp4_interleaved


def _build_fp8_e4m3fn_lut() -> np.ndarray:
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
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()
_FINITE_CODES = np.array([c for c in range(256) if np.isfinite(FP8_E4M3_LUT[c])], dtype=np.uint8)
_FINITE_VALS = FP8_E4M3_LUT[_FINITE_CODES]


def decode_fp8_e4m3(raw: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Decode raw FP8 E4M3FN bytes or uint8 array into float32 via lookup table."""
    if isinstance(raw, np.ndarray):
        u8 = raw.view(np.uint8) if raw.dtype != np.uint8 else raw
    else:
        u8 = np.frombuffer(raw, dtype=np.uint8)
    return FP8_E4M3_LUT[u8]


def encode_fp8_e4m3(arr: np.ndarray) -> np.ndarray:
    """Quantize a finite float32 array to nearest OCP FP8 E4M3FN uint8 codes."""
    xf = np.asarray(arr, dtype=np.float32)
    flat = np.clip(xf.reshape(-1), -448.0, 448.0)
    diffs = np.abs(flat[:, None] - _FINITE_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    return _FINITE_CODES[idx].reshape(xf.shape)


def _expand_fp8_scale(scale_inv: np.ndarray, shape: tuple[int, ...], block_size: tuple[int, int]) -> np.ndarray:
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
    br, bc = int(block_size[0]), int(block_size[1])
    if br <= 0 or bc <= 0:
        raise ValueError(f"FP8 block_size must be positive, got {block_size}.")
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
    weight_u8: np.ndarray,
    scale_inv: np.ndarray | float | None,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Dequantize an FP8 E4M3FN weight tensor using per-tensor, per-row, or 2D block `weight_scale_inv`."""
    if scale_inv is None:
        raise ValueError("FP8 weight_scale_inv is missing.")
    wu = np.asarray(weight_u8, dtype=np.uint8)
    decoded = decode_fp8_e4m3(wu)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("FP8 weight contains NaN codes (0x7F/0xFF).")
    scale = _expand_fp8_scale(np.asarray(scale_inv, dtype=np.float32), wu.shape, block_size)
    return (decoded * scale).astype(np.float32, copy=False)


def _build_fp8_e5m2_lut() -> np.ndarray:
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
    return lut


FP8_E5M2_LUT = _build_fp8_e5m2_lut()
_E5M2_FINITE_CODES = np.array([c for c in range(256) if np.isfinite(FP8_E5M2_LUT[c])], dtype=np.uint8)
_E5M2_FINITE_VALS = FP8_E5M2_LUT[_E5M2_FINITE_CODES]


def decode_fp8_e5m2(raw: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Decode raw FP8 E5M2 bytes or uint8 array into float32 via lookup table."""
    if isinstance(raw, np.ndarray):
        u8 = raw.view(np.uint8) if raw.dtype != np.uint8 else raw
    else:
        u8 = np.frombuffer(raw, dtype=np.uint8)
    return FP8_E5M2_LUT[u8]


def encode_fp8_e5m2(arr: np.ndarray) -> np.ndarray:
    """Quantize a finite float32 array to nearest OCP FP8 E5M2 uint8 codes."""
    xf = np.asarray(arr, dtype=np.float32)
    flat = np.clip(xf.reshape(-1), -57344.0, 57344.0)
    diffs = np.abs(flat[:, None] - _E5M2_FINITE_VALS[None, :])
    idx = np.argmin(diffs, axis=1)
    return _E5M2_FINITE_CODES[idx].reshape(xf.shape)


def dequantize_fp8_e5m2(
    weight_u8: np.ndarray,
    scale_inv: np.ndarray | float | None,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Dequantize an FP8 E5M2 weight tensor using per-tensor, per-row, or 2D block `weight_scale_inv`."""
    if scale_inv is None:
        raise ValueError("FP8 weight_scale_inv is missing.")
    wu = np.asarray(weight_u8, dtype=np.uint8)
    decoded = decode_fp8_e5m2(wu)
    if not np.all(np.isfinite(decoded)):
        raise ValueError("FP8 E5M2 weight contains non-finite codes (Inf/NaN).")
    scale = _expand_fp8_scale(np.asarray(scale_inv, dtype=np.float32), wu.shape, block_size)
    return (decoded * scale).astype(np.float32, copy=False)


def pack_q4_0_blocks(arr: np.ndarray) -> bytes:
    """Pack float32 array (last dim multiple of 32) into ggml Q4_0 18-byte blocks (f16 scale + 16 nibble bytes)."""
    xf = np.asarray(arr, dtype=np.float32)
    if xf.shape[-1] % 32 != 0:
        raise ValueError(f"Q4_0 last dimension must be a multiple of 32, got {xf.shape[-1]}.")
    flat = xf.reshape(-1, 32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    q = np.clip(np.rint(flat * inv) + 8.0, 0.0, 15.0).astype(np.uint8)
    packed_nibbles = (q[:, :16] | (q[:, 16:] << np.uint8(4))).astype(np.uint8)
    scale_bytes = scales.view(np.uint8).reshape(-1, 2)
    return np.concatenate([scale_bytes, packed_nibbles], axis=1).tobytes()


def stream_repack_fp8(
    weight_u8: np.ndarray,
    scale_inv: np.ndarray | float | None,
    *,
    target: str = "int8",
    block_size: tuple[int, int] = (128, 128),
    row_chunk: int = 128,
) -> Iterator[bytes | tuple[np.ndarray, np.ndarray]]:
    """Stream-repack a 2D FP8 E4M3FN weight matrix row-by-row into int8, mxfp4, q4_0, float16, or float32."""
    if scale_inv is None:
        raise ValueError("FP8 weight_scale_inv is missing.")
    wu = np.asarray(weight_u8, dtype=np.uint8)
    if wu.ndim != 2:
        raise ValueError(f"stream_repack_fp8 requires a 2D weight tensor, got shape {wu.shape}.")
    if target not in ("int8", "mxfp4", "q4_0", "q4_k", "float16", "float32"):
        raise ValueError(f"Unsupported FP8 repack target {target!r}.")
    rows, cols = wu.shape
    scale_arr = np.asarray(scale_inv, dtype=np.float32)
    # Validate full scale shape up front before streaming
    _expand_fp8_scale(scale_arr, wu.shape, block_size)
    br, bc = int(block_size[0]), int(block_size[1])
    step = max(1, int(row_chunk))
    if scale_arr.ndim == 2 and scale_arr.shape != (rows, 1) and step % br != 0:
        step = br

    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        sub_w = wu[r0:r1]
        if scale_arr.size == 1:
            sub_s: Any = scale_arr
        elif scale_arr.shape == (rows,) or scale_arr.shape == (rows, 1):
            sub_s = scale_arr[r0:r1]
        else:
            b0 = r0 // br
            b1 = (r1 + br - 1) // br
            sub_s = scale_arr[b0:b1]
        chunk_f32 = dequantize_fp8_e4m3(sub_w, sub_s, block_size=(br, bc))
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
