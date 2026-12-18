"""T845.3 (hardened in T1542): OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent) block quantization and decoding.

Block size = 32 elements:
- Interleaved format (17 bytes/block, ggml MXFP4 type 39): 1-byte E8M0 exponent + 16 bytes of packed FP4 nibbles.
- Split format (safetensors): `blocks` uint8 [..., N // 2] + `scales` uint8 [..., N // 32].
"""
from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

# OCP FP4 E2M1 lookup table: bit 3 = sign, bits 2..1 = exponent, bit 0 = mantissa
FP4_E2M1_LUT: Final[NDArray[np.float32]] = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_FP4_POS: Final[NDArray[np.float32]] = FP4_E2M1_LUT[:8]
MXFP4_BLOCK: Final[int] = 32
MXFP4_BYTES: Final[int] = 17
_MXFP4_PACKED_BYTES: Final[int] = MXFP4_BLOCK // 2

RawBuffer = bytes | bytearray | memoryview | NDArray[np.uint8]


def _as_uint8_array(data: ArrayLike, *, name: str) -> NDArray[np.uint8]:
    arr = np.asarray(data)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"MXFP4 {name} must be uint8 or integers in [0, 255], got dtype {arr.dtype}.")
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 255):
        raise ValueError(f"MXFP4 {name} values must be in [0, 255].")
    return arr.astype(np.uint8)


def e8m0_to_float32(e: ArrayLike) -> NDArray[np.float32]:
    """Convert uint8 E8M0 shared exponents (bias 127) to float32 powers of two (255 -> 0.0)."""
    eu = _as_uint8_array(e, name="E8M0 exponents")
    out = np.empty(eu.shape, dtype=np.float32)
    if eu.size == 0:
        return out
    normal = (eu > 0) & (eu < 255)
    out[normal] = (eu[normal].astype(np.uint32) << np.uint32(23)).view(np.float32)
    out[eu == 0] = np.float32(2.0**-127)
    out[eu == 255] = np.float32(0.0)
    return out


def quantize_mxfp4(arr: ArrayLike) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Quantize a float32 array (last dim multiple of 32) into split MXFP4 `(blocks_u8, scales_u8)`."""
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        raise ValueError(f"MXFP4 input must be a real numeric array, got dtype {raw.dtype}.")
    if raw.ndim == 0:
        raise ValueError("MXFP4 input must be at least 1-dimensional.")
    with np.errstate(over="ignore"):
        xf = raw.astype(np.float32, copy=False)
    if xf.shape[-1] % MXFP4_BLOCK != 0:
        raise ValueError(f"MXFP4 last dimension must be a multiple of {MXFP4_BLOCK}, got {xf.shape[-1]}")
    if not np.all(np.isfinite(xf)):
        raise ValueError("MXFP4 input contains non-finite values.")
    lead = xf.shape[:-1]
    n_blocks = xf.shape[-1] // MXFP4_BLOCK
    if xf.size == 0:
        return (
            np.empty((*lead, n_blocks * _MXFP4_PACKED_BYTES), dtype=np.uint8),
            np.empty((*lead, n_blocks), dtype=np.uint8),
        )
    flat = xf.reshape(-1, MXFP4_BLOCK)

    max_abs = np.max(np.abs(flat), axis=1)
    # Shared exponent such that max_abs / scale <= 6.0 (largest representable E2M1 value)
    scales_u8 = np.zeros(flat.shape[0], dtype=np.uint8)
    nz = max_abs > 0.0
    if np.any(nz):
        exp_val = np.ceil(np.log2(np.maximum(max_abs[nz] / 6.0, 2.0**-127))).astype(np.int32) + 127
        scales_u8[nz] = np.clip(exp_val, 0, 254).astype(np.uint8)

    scale_f32 = e8m0_to_float32(scales_u8)[:, None]
    normed = np.where(nz[:, None], flat / scale_f32, 0.0)
    signs = (normed < 0.0).astype(np.uint8) << np.uint8(3)
    abs_n = np.abs(normed)
    # Nearest E2M1 magnitude index in 0..7
    diffs = np.abs(abs_n[:, :, None] - _FP4_POS[None, None, :])
    mag_idx = np.argmin(diffs, axis=2).astype(np.uint8)
    codes = signs | mag_idx  # (N_blocks, 32)

    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed = (lo | (hi << np.uint8(4))).astype(np.uint8)  # (N_blocks, 16)
    return packed.reshape(*lead, n_blocks * _MXFP4_PACKED_BYTES), scales_u8.reshape(*lead, n_blocks)


def pack_mxfp4_interleaved(arr: ArrayLike) -> bytes:
    """Pack float32 array into interleaved 17-byte MXFP4 blocks (1-byte E8M0 + 16-byte nibbles)."""
    blocks, scales = quantize_mxfp4(arr)
    if blocks.size == 0:
        return b""
    b2 = blocks.reshape(-1, _MXFP4_PACKED_BYTES)
    s2 = scales.reshape(-1, 1)
    return np.concatenate([s2, b2], axis=1).astype(np.uint8, copy=False).tobytes()


def dequantize_mxfp4_split(blocks: ArrayLike, scales: ArrayLike) -> NDArray[np.float32]:
    """Decode split MXFP4 `(blocks_u8, scales_u8)` into float32."""
    bu = _as_uint8_array(blocks, name="blocks")
    su = _as_uint8_array(scales, name="scales")
    if bu.ndim == 0 or su.ndim == 0:
        raise ValueError("MXFP4 blocks and scales must be at least 1-dimensional.")
    lead = su.shape[:-1]
    n_blocks = su.shape[-1]
    expected_bytes = n_blocks * _MXFP4_PACKED_BYTES
    is_split_layout = bu.shape[:-1] == lead and bu.shape[-1] == expected_bytes
    is_block_layout = bu.ndim == su.ndim + 1 and bu.shape[:-1] == su.shape and bu.shape[-1] == _MXFP4_PACKED_BYTES
    if not (is_split_layout or is_block_layout):
        raise ValueError(
            f"MXFP4 blocks shape {bu.shape} is incompatible with scales shape {su.shape} "
            f"(expected {(*lead, expected_bytes)} or {(*su.shape, _MXFP4_PACKED_BYTES)})."
        )
    if su.size == 0:
        return np.empty((*lead, n_blocks * MXFP4_BLOCK), dtype=np.float32)

    b_flat = bu.reshape(-1, _MXFP4_PACKED_BYTES)
    s_f32 = e8m0_to_float32(su.reshape(-1))[:, None]

    lo = b_flat & np.uint8(0x0F)
    hi = (b_flat >> np.uint8(4)) & np.uint8(0x0F)
    codes = np.empty((b_flat.shape[0], MXFP4_BLOCK), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    with np.errstate(over="ignore"):
        vals = FP4_E2M1_LUT[codes] * s_f32
    return vals.reshape(*lead, n_blocks * MXFP4_BLOCK).astype(np.float32, copy=False)


def dequantize_mxfp4_interleaved(raw: RawBuffer) -> NDArray[np.float32]:
    """Decode interleaved 17-byte MXFP4 blocks (convert/readers.py SOURCES['MXFP4'] reader) to 1D float32."""
    if isinstance(raw, np.ndarray):
        buf = np.ascontiguousarray(_as_uint8_array(raw, name="interleaved buffer")).reshape(-1)
    elif isinstance(raw, (bytes, bytearray, memoryview)):  # pyright: ignore[reportUnnecessaryIsInstance]
        buf = np.frombuffer(raw, dtype=np.uint8)
    else:
        raise TypeError(f"MXFP4 interleaved input must be a bytes-like object or uint8 ndarray, got {type(raw).__name__}.")
    if buf.size == 0:
        return np.empty((0,), dtype=np.float32)
    if buf.size % MXFP4_BYTES != 0:
        raise ValueError(f"MXFP4 interleaved payload length must be a multiple of {MXFP4_BYTES} bytes, got {buf.size}.")
    blocks = buf.reshape(-1, MXFP4_BYTES)
    scales = np.ascontiguousarray(blocks[:, 0])
    payload = np.ascontiguousarray(blocks[:, 1:]).reshape(-1)
    return dequantize_mxfp4_split(payload, scales).reshape(-1)


def mxfp4_matvec_interleaved(
    raw: RawBuffer,
    x: ArrayLike,
    shape: tuple[int, ...],
    *,
    expert: int | None = None,
) -> NDArray[np.float32]:
    """Multiply kept interleaved 17-byte MXFP4 weights by float32 vector/batch `x`.

    Supports 2D dense matrices `(out_dim, in_dim)` and 3D MoE expert stacks
    `(n_experts, out_dim, in_dim)` (selecting `expert` directly from raw bytes
    without dequantizing inactive experts). Bit-for-bit identical to
    `dequantize_mxfp4_interleaved()` followed by float32 matmul.
    """
    if len(shape) not in (2, 3):
        raise ValueError(f"MXFP4 matvec shape must be 2D or 3D, got {shape}.")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"MXFP4 matvec shape dimensions must be non-negative ints, got {shape}.")
    out_dim, in_dim = shape[-2], shape[-1]
    if in_dim % MXFP4_BLOCK != 0:
        raise ValueError(f"MXFP4 in_dim must be a multiple of {MXFP4_BLOCK}, got {in_dim}.")

    if isinstance(raw, np.ndarray):
        buf = np.ascontiguousarray(_as_uint8_array(raw, name="interleaved buffer")).reshape(-1)
    elif isinstance(raw, (bytes, bytearray, memoryview)):  # pyright: ignore[reportUnnecessaryIsInstance]
        buf = np.frombuffer(raw, dtype=np.uint8)
    else:
        raise TypeError(f"MXFP4 interleaved input must be a bytes-like object or uint8 ndarray, got {type(raw).__name__}.")

    blocks_per_row = in_dim // MXFP4_BLOCK
    row_bytes = blocks_per_row * MXFP4_BYTES
    expert_bytes = out_dim * row_bytes

    if len(shape) == 3:
        n_experts = shape[0]
        expected_bytes = n_experts * expert_bytes
        if buf.size != expected_bytes:
            raise ValueError(f"MXFP4 3D buffer size {buf.size} does not match expected {expected_bytes} for shape {shape}.")
        if expert is None:
            raise ValueError("expert index is required for 3D MXFP4 MoE tensor.")
        if isinstance(expert, bool) or not isinstance(expert, int) or not (0 <= expert < n_experts):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"expert index {expert!r} out of range [0, {n_experts}).")
        start = expert * expert_bytes
        slice_buf = buf[start:start + expert_bytes]
    else:
        if expert is not None:
            raise ValueError("expert index is only valid for 3D MXFP4 MoE tensors.")
        if buf.size != expert_bytes:
            raise ValueError(f"MXFP4 2D buffer size {buf.size} does not match expected {expert_bytes} for shape {shape}.")
        slice_buf = buf

    xf = np.asarray(x, dtype=np.float32)
    if xf.ndim not in (1, 2) or xf.shape[-1] != in_dim:
        raise ValueError(f"MXFP4 input x shape {xf.shape} incompatible with in_dim {in_dim}.")
    if out_dim == 0 or xf.size == 0:
        return np.empty((*xf.shape[:-1], out_dim), dtype=np.float32)

    w = dequantize_mxfp4_interleaved(slice_buf).reshape(out_dim, in_dim)
    if xf.ndim == 1:
        return (w @ xf).astype(np.float32, copy=False)
    return (xf @ w.T).astype(np.float32, copy=False)
