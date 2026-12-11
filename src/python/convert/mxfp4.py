"""T845.3: OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent) block quantization and decoding.

Block size = 32 elements:
- Interleaved format (17 bytes/block, ggml MXFP4 type 39): 1-byte E8M0 exponent + 16 bytes of packed FP4 nibbles.
- Split format (safetensors): `blocks` uint8 [..., N // 2] + `scales` uint8 [..., N // 32].
"""

import numpy as np

# OCP FP4 E2M1 lookup table: bit 3 = sign, bits 2..1 = exponent, bit 0 = mantissa
FP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_FP4_POS = FP4_E2M1_LUT[:8]
MXFP4_BLOCK = 32
MXFP4_BYTES = 17


def e8m0_to_float32(e: np.ndarray) -> np.ndarray:
    """Convert uint8 E8M0 shared exponents (bias 127) to float32 powers of two (255 -> 0.0)."""
    eu = np.asarray(e, dtype=np.uint8)
    out = np.empty(eu.shape, dtype=np.float32)
    normal = (eu > 0) & (eu < 255)
    out[normal] = (eu[normal].astype(np.uint32) << np.uint32(23)).view(np.float32)
    out[eu == 0] = np.float32(2.0**-127)
    out[eu == 255] = np.float32(0.0)
    return out


def quantize_mxfp4(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float32 array (last dim multiple of 32) into split MXFP4 `(blocks_u8, scales_u8)`."""
    xf = np.asarray(arr, dtype=np.float32)
    if xf.shape[-1] % MXFP4_BLOCK != 0:
        raise ValueError(f"MXFP4 last dimension must be a multiple of 32, got {xf.shape[-1]}")
    if not np.all(np.isfinite(xf)):
        raise ValueError("MXFP4 input contains non-finite values.")
    lead = xf.shape[:-1]
    n_blocks = xf.shape[-1] // MXFP4_BLOCK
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
    return packed.reshape(*lead, n_blocks * 16), scales_u8.reshape(*lead, n_blocks)


def pack_mxfp4_interleaved(arr: np.ndarray) -> bytes:
    """Pack float32 array into interleaved 17-byte MXFP4 blocks (1-byte E8M0 + 16-byte nibbles)."""
    blocks, scales = quantize_mxfp4(arr)
    b2 = blocks.reshape(-1, 16)
    s2 = scales.reshape(-1, 1)
    return np.concatenate([s2, b2], axis=1).astype(np.uint8, copy=False).tobytes()


def dequantize_mxfp4_split(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode split MXFP4 `(blocks_u8, scales_u8)` into float32."""
    bu = np.asarray(blocks, dtype=np.uint8)
    su = np.asarray(scales, dtype=np.uint8)
    lead = su.shape[:-1]
    n_blocks = su.shape[-1]
    b_flat = bu.reshape(-1, 16)
    s_f32 = e8m0_to_float32(su.reshape(-1))[:, None]

    lo = b_flat & np.uint8(0x0F)
    hi = (b_flat >> np.uint8(4)) & np.uint8(0x0F)
    codes = np.empty((b_flat.shape[0], MXFP4_BLOCK), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    with np.errstate(over="ignore"):
        vals = FP4_E2M1_LUT[codes] * s_f32
    return vals.reshape(*lead, n_blocks * MXFP4_BLOCK).astype(np.float32, copy=False)


def dequantize_mxfp4_interleaved(raw) -> np.ndarray:
    """Decode interleaved 17-byte MXFP4 blocks (convert/readers.py SOURCES['MXFP4'] reader) to 1D float32."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, MXFP4_BYTES)
    scales = np.ascontiguousarray(blocks[:, 0])
    payload = np.ascontiguousarray(blocks[:, 1:])
    return dequantize_mxfp4_split(payload, scales).reshape(-1)
