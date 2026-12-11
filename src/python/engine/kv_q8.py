# engine/kv_q8.py (T1200 / T909.1): Q8_0 KV cache quantization, packing, and memory estimation.
from __future__ import annotations

from typing import Literal

import numpy as np

KvMode = Literal["fp32", "fp16", "q8_0"]

Q8_0_BLOCK_SIZE = 32
# GGML Q8_0 packed block layout: 2-byte float16 scale (d) + 32 int8 quants (qs) = 34 bytes / 32 elements.
Q8_0_BLOCK_BYTES = 2 + Q8_0_BLOCK_SIZE
Q8_0_BYTES_PER_ELEM = Q8_0_BLOCK_BYTES / Q8_0_BLOCK_SIZE  # 1.0625 bytes/element (46.875% smaller than FP16)


def quantize_q8_0(x: np.ndarray, block_size: int = Q8_0_BLOCK_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float array along its last axis into block-wise symmetric Q8_0 (int8 quants, float16 scales).

    If the last dimension is not a multiple of `block_size`, zero-padding is applied on the right so
    callers with arbitrary head sizes can still round-trip via `dequantize_q8_0(..., out_dim=D)`.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("quantize_q8_0 requires at least a 1D array")

    orig_dim = arr.shape[-1]
    pad = (-orig_dim) % block_size
    if pad:
        pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, pad)]
        arr = np.pad(arr, pad_width, mode="constant", constant_values=0.0)

    n_blocks = arr.shape[-1] // block_size
    blocks = arr.reshape(*arr.shape[:-1], n_blocks, block_size)
    amax = np.max(np.abs(blocks), axis=-1)
    scales_f16 = (amax / np.float32(127.0)).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)

    inv_scale = np.zeros_like(scales_f32)
    nonzero = scales_f32 > 0.0
    inv_scale[nonzero] = np.float32(1.0) / scales_f32[nonzero]

    scaled = blocks * inv_scale[..., None]
    quants = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
    return quants, scales_f16


def dequantize_q8_0(
    quants: np.ndarray,
    scales: np.ndarray,
    out_dim: int | None = None,
) -> np.ndarray:
    """Dequantize block-wise Q8_0 `(quants: int8, scales: float16)` back to `float32`."""
    q_arr = np.asarray(quants, dtype=np.int8)
    s_arr = np.asarray(scales, dtype=np.float16).astype(np.float32)
    if q_arr.ndim < 2 or q_arr.shape[:-1] != s_arr.shape:
        raise ValueError(f"shape mismatch: quants={q_arr.shape}, scales={s_arr.shape}")
    restored = (q_arr.astype(np.float32) * s_arr[..., None]).reshape(*q_arr.shape[:-2], -1)
    if out_dim is not None and out_dim < restored.shape[-1]:
        return np.ascontiguousarray(restored[..., :out_dim], dtype=np.float32)
    return np.ascontiguousarray(restored, dtype=np.float32)


def pack_q8_0_bytes(x: np.ndarray, block_size: int = Q8_0_BLOCK_SIZE) -> bytes:
    """Pack float array into contiguous GGML-style Q8_0 bytes: [f16 scale (2B) | block_size * int8] per block."""
    quants, scales = quantize_q8_0(x, block_size=block_size)
    n_total_blocks = int(scales.size)
    s_bytes = np.ascontiguousarray(scales, dtype="<f2").view(np.uint8).reshape(n_total_blocks, 2)
    q_bytes = np.ascontiguousarray(quants, dtype=np.int8).view(np.uint8).reshape(n_total_blocks, block_size)
    packed = np.concatenate([s_bytes, q_bytes], axis=1)
    return packed.tobytes()


def unpack_q8_0_bytes(
    raw: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
    block_size: int = Q8_0_BLOCK_SIZE,
) -> np.ndarray:
    """Unpack contiguous GGML-style Q8_0 bytes back into a `float32` array of `shape`."""
    if not shape:
        raise ValueError("shape must be non-empty")
    out_dim = shape[-1]
    n_blocks = (out_dim + block_size - 1) // block_size
    block_bytes = 2 + block_size
    outer = 1
    for s in shape[:-1]:
        outer *= s
    expected_blocks = outer * n_blocks
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size != expected_blocks * block_bytes:
        raise ValueError(f"expected {expected_blocks * block_bytes} bytes, got {buf.size}")
    rows = buf.reshape(expected_blocks, block_bytes)
    scales = np.ascontiguousarray(rows[:, :2]).view("<f2").reshape(*shape[:-1], n_blocks)
    quants = np.ascontiguousarray(rows[:, 2:]).view(np.int8).reshape(*shape[:-1], n_blocks, block_size)
    return dequantize_q8_0(quants, scales, out_dim=out_dim)


def kv_cache_bytes_estimate(
    n_layers: int,
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    mode: KvMode,
    block_size: int = Q8_0_BLOCK_SIZE,
) -> int:
    """Compute exact total KV cache bytes (K + V across all layers) for `mode`."""
    if mode == "fp32":
        per_vec = head_size * 4
    elif mode == "fp16":
        per_vec = head_size * 2
    elif mode == "q8_0":
        n_blocks = (head_size + block_size - 1) // block_size
        per_vec = n_blocks * (2 + block_size)
    else:
        raise ValueError(f"unsupported KV mode: {mode!r}")
    return 2 * n_layers * n_kv_heads * seq_len * per_vec


