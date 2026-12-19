# engine/kv_q4.py (T3160.1.1): Block-32 symmetric Q4_0 KV cache quantization, packing,
# WGSL buffer parity helpers, decode attention reference, and VRAM comparison metrics.
from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

Q4_0_BLOCK_SIZE = 32
Q4_0_PACKED_BYTES = Q4_0_BLOCK_SIZE // 2  # 16 bytes of packed 4-bit nibbles per 32-element block
# GGML Q4_0 packed block layout: 2-byte float16 scale (d) + 16-byte packed nibbles = 18 bytes / 32 elements.
Q4_0_BLOCK_BYTES = 2 + Q4_0_PACKED_BYTES
Q4_0_BYTES_PER_ELEM = Q4_0_BLOCK_BYTES / Q4_0_BLOCK_SIZE  # 0.5625 bytes/element (47.06% smaller than Q8_0, 71.875% vs FP16)
Q4_0_WORDS_PER_BLOCK = 4

__all__ = [
    "Q4_0_BLOCK_BYTES",
    "Q4_0_BLOCK_SIZE",
    "Q4_0_BYTES_PER_ELEM",
    "Q4_0_PACKED_BYTES",
    "Q4_0_WORDS_PER_BLOCK",
    "dequantize_q4_0",
    "kv_q4_0_attn_cpu",
    "kv_q4_0_vram_comparison",
    "pack_q4_0_bytes",
    "pack_q4_0_for_wgsl",
    "quantize_q4_0",
    "unpack_q4_0_bytes",
    "unpack_q4_0_from_wgsl",
]


def _validate_block_size(block_size: int) -> None:
    if isinstance(block_size, bool) or block_size <= 0 or (block_size % 2) != 0:
        raise ValueError(f"block_size must be a positive even integer, got {block_size}")


def quantize_q4_0(x: NDArray[Any], block_size: int = Q4_0_BLOCK_SIZE) -> tuple[NDArray[Any], NDArray[Any]]:
    """Quantize a float array along its last axis into block-wise symmetric Q4_0.

    Returns ``(packed_quants: uint8[..., n_blocks, block_size // 2], scales: float16[..., n_blocks])``.
    Each byte packs two offset-binary 4-bit nibbles ``q + 8`` (``q in [-8, 7]``):
    low nibble = even element, high nibble = odd element (matching WebGPU little-endian ``u32`` packing).
    """
    _validate_block_size(block_size)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError("quantize_q4_0 requires at least a 1D array")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("quantize_q4_0 encountered non-finite values")

    orig_dim = arr.shape[-1]
    pad = (-orig_dim) % block_size
    if pad:
        pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, pad)]
        arr = np.pad(arr, pad_width, mode="constant", constant_values=0.0)

    n_blocks = arr.shape[-1] // block_size
    blocks = arr.reshape(*arr.shape[:-1], n_blocks, block_size)
    amax = np.max(np.abs(blocks), axis=-1)
    scales_f16 = (amax / np.float32(7.0)).astype(np.float16)
    if not bool(np.all(np.isfinite(scales_f16))):
        raise ValueError("quantize_q4_0 block scale overflows float16")
    scales_f32 = scales_f16.astype(np.float32)

    inv_scale = np.zeros_like(scales_f32)
    nonzero = scales_f32 > 0.0
    inv_scale[nonzero] = np.float32(1.0) / scales_f32[nonzero]

    scaled = blocks * inv_scale[..., None]
    quants_signed = np.clip(np.floor(scaled + np.float32(0.5)), -8.0, 7.0).astype(np.int16)
    nibbles = (quants_signed + 8).astype(np.uint8)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << np.uint8(4))).astype(np.uint8)
    return np.ascontiguousarray(packed, dtype=np.uint8), np.ascontiguousarray(scales_f16, dtype=np.float16)


def dequantize_q4_0(
    packed_quants: NDArray[Any],
    scales: NDArray[Any],
    out_dim: int | None = None,
) -> NDArray[Any]:
    """Dequantize block-wise Q4_0 ``(packed_quants: uint8, scales: float16)`` back to ``float32``."""
    q_arr = np.asarray(packed_quants, dtype=np.uint8)
    s_arr = np.asarray(scales, dtype=np.float16).astype(np.float32)
    if q_arr.ndim < 2 or q_arr.shape[:-1] != s_arr.shape:
        raise ValueError(f"shape mismatch: packed_quants={q_arr.shape}, scales={s_arr.shape}")

    half_block = q_arr.shape[-1]
    block_size = half_block * 2
    low = (q_arr & np.uint8(0x0F)).astype(np.int16) - 8
    high = ((q_arr >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16) - 8

    unpacked = np.empty((*q_arr.shape[:-1], block_size), dtype=np.float32)
    unpacked[..., 0::2] = low.astype(np.float32)
    unpacked[..., 1::2] = high.astype(np.float32)

    restored = (unpacked * s_arr[..., None]).reshape(*q_arr.shape[:-2], -1)
    if out_dim is not None and out_dim < restored.shape[-1]:
        return np.ascontiguousarray(restored[..., :out_dim], dtype=np.float32)
    return np.ascontiguousarray(restored, dtype=np.float32)


def pack_q4_0_bytes(x: NDArray[Any], block_size: int = Q4_0_BLOCK_SIZE) -> bytes:
    """Pack float array into contiguous GGML-style Q4_0 bytes: ``[f16 scale (2B) | (block_size // 2) uint8]`` per block."""
    packed_q, scales = quantize_q4_0(x, block_size=block_size)
    n_total_blocks = int(scales.size)
    packed_bytes = block_size // 2
    s_bytes = np.ascontiguousarray(scales, dtype="<f2").view(np.uint8).reshape(n_total_blocks, 2)
    q_bytes = np.ascontiguousarray(packed_q, dtype=np.uint8).reshape(n_total_blocks, packed_bytes)
    combined = np.concatenate([s_bytes, q_bytes], axis=1)
    return combined.tobytes()


def unpack_q4_0_bytes(
    raw: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
    block_size: int = Q4_0_BLOCK_SIZE,
) -> NDArray[Any]:
    """Unpack contiguous GGML-style Q4_0 bytes back into a ``float32`` array of ``shape``."""
    _validate_block_size(block_size)
    if not shape:
        raise ValueError("shape must be non-empty")
    out_dim = shape[-1]
    n_blocks = (out_dim + block_size - 1) // block_size
    packed_bytes = block_size // 2
    block_bytes = 2 + packed_bytes
    outer = 1
    for s in shape[:-1]:
        outer *= s
    expected_blocks = outer * n_blocks
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size != expected_blocks * block_bytes:
        raise ValueError(f"expected {expected_blocks * block_bytes} bytes, got {buf.size}")
    rows = buf.reshape(expected_blocks, block_bytes)
    scales = np.ascontiguousarray(rows[:, :2]).view("<f2").reshape(*shape[:-1], n_blocks)
    packed_q = np.ascontiguousarray(rows[:, 2:]).reshape(*shape[:-1], n_blocks, packed_bytes)
    return dequantize_q4_0(packed_q, scales, out_dim=out_dim)


def pack_q4_0_for_wgsl(x: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Pack a 1D float32 array (length % 32 == 0) into WebGPU ``(quants: uint32, scales: uint32)``.

    Matches ``packKvQ4_0ForWgsl`` in ``src/runtime/shaders/kv-q4-0.ts`` bit-for-bit:
    8x 4-bit offset-binary nibbles per little-endian ``u32``, and 2x f16 scales per little-endian ``u32``.
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size % Q4_0_BLOCK_SIZE != 0:
        raise ValueError(f"pack_q4_0_for_wgsl requires length divisible by {Q4_0_BLOCK_SIZE}, got {arr.size}")
    packed_q, scales_f16 = quantize_q4_0(arr, block_size=Q4_0_BLOCK_SIZE)
    quants_u32 = np.ascontiguousarray(packed_q, dtype=np.uint8).view("<u4").reshape(-1)

    n_blocks = int(scales_f16.size)
    scales_u16 = np.ascontiguousarray(scales_f16, dtype="<f2").view("<u2").reshape(n_blocks)
    n_scale_words = (n_blocks + 1) // 2
    padded_u16 = np.zeros(n_scale_words * 2, dtype="<u2")
    padded_u16[:n_blocks] = scales_u16
    scales_u32 = padded_u16.view("<u4").reshape(n_scale_words)
    return np.ascontiguousarray(quants_u32, dtype=np.uint32), np.ascontiguousarray(scales_u32, dtype=np.uint32)


def unpack_q4_0_from_wgsl(
    quants: NDArray[Any],
    scales: NDArray[Any],
    num_elements: int,
) -> NDArray[Any]:
    """Dequantize WebGPU ``(quants: uint32, scales: uint32)`` back into a 1D ``float32`` array."""
    if num_elements < 0 or (num_elements % Q4_0_BLOCK_SIZE) != 0:
        raise ValueError(f"unpack_q4_0_from_wgsl requires num_elements divisible by {Q4_0_BLOCK_SIZE}, got {num_elements}")
    if num_elements == 0:
        return np.zeros(0, dtype=np.float32)
    n_blocks = num_elements // Q4_0_BLOCK_SIZE
    req_words = num_elements // 8
    req_scale_words = (n_blocks + 1) // 2
    q_u32 = np.ascontiguousarray(quants, dtype="<u4").reshape(-1)
    s_u32 = np.ascontiguousarray(scales, dtype="<u4").reshape(-1)
    if q_u32.size < req_words:
        raise ValueError(f"quants length ({q_u32.size}) is smaller than required ({req_words})")
    if s_u32.size < req_scale_words:
        raise ValueError(f"scales length ({s_u32.size}) is smaller than required ({req_scale_words})")

    packed_q = q_u32[:req_words].view(np.uint8).reshape(n_blocks, Q4_0_PACKED_BYTES)
    scales_f16 = s_u32[:req_scale_words].view("<f2")[:n_blocks]
    return dequantize_q4_0(packed_q, scales_f16, out_dim=num_elements).reshape(num_elements)


def kv_q4_0_attn_cpu(
    q: NDArray[Any],
    k_packed: NDArray[Any],
    k_scales: NDArray[Any],
    v_packed: NDArray[Any],
    v_scales: NDArray[Any],
    n_heads: int,
    n_kv_heads: int,
    head_size: int,
    pos: int,
) -> NDArray[Any]:
    """Reference GQA single-token decode attention over Q4_0 quantized K and V caches.

    Matches ``kvQ4_0AttnLikeCpu`` in ``src/runtime/shaders/kv-q4-0.ts``.
    ``k_packed`` / ``v_packed`` have shape ``(seq_len, n_kv_heads, head_size // 32, 16)`` (or flat per-pos),
    and ``k_scales`` / ``v_scales`` have shape ``(seq_len, n_kv_heads, head_size // 32)``.
    """
    if n_heads <= 0 or n_kv_heads <= 0 or (n_heads % n_kv_heads) != 0:
        raise ValueError(f"invalid GQA heads: n_heads={n_heads}, n_kv_heads={n_kv_heads}")
    if head_size <= 0 or (head_size % Q4_0_BLOCK_SIZE) != 0:
        raise ValueError(f"head_size ({head_size}) must be a positive multiple of {Q4_0_BLOCK_SIZE}")
    if pos < 0:
        raise ValueError(f"pos must be non-negative, got {pos}")

    seq_len = pos + 1
    q_arr = np.asarray(q, dtype=np.float32).reshape(n_heads, head_size)
    k_deq = dequantize_q4_0(k_packed[:seq_len], k_scales[:seq_len], out_dim=head_size).reshape(seq_len, n_kv_heads, head_size)
    v_deq = dequantize_q4_0(v_packed[:seq_len], v_scales[:seq_len], out_dim=head_size).reshape(seq_len, n_kv_heads, head_size)

    kv_mul = n_heads // n_kv_heads
    inv_sqrt = np.float32(1.0 / math.sqrt(head_size))
    out = np.zeros((n_heads, head_size), dtype=np.float32)

    for h in range(n_heads):
        kvh = h // kv_mul
        scores = np.matmul(k_deq[:, kvh, :], q_arr[h]) * inv_sqrt
        max_s = float(np.max(scores))
        weights: NDArray[np.float32] = np.asarray(np.exp(scores - max_s), dtype=np.float32)
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            weights = weights / w_sum
        out[h] = np.matmul(weights.astype(np.float32), v_deq[:, kvh, :])

    return out.reshape(-1)


def kv_q4_0_vram_comparison(
    n_layers: int,
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    block_size: int = Q4_0_BLOCK_SIZE,
) -> dict[str, int | float]:
    """Compute exact KV cache VRAM bytes across FP32, FP16, Q8_0, and Q4_0 plus reduction ratios."""
    _validate_block_size(block_size)
    for name, val in (
        ("n_layers", n_layers),
        ("n_kv_heads", n_kv_heads),
        ("head_size", head_size),
        ("seq_len", seq_len),
    ):
        if isinstance(val, bool) or val <= 0:
            raise ValueError(f"{name} must be a positive integer, got {val!r}")

    n_blocks = (head_size + block_size - 1) // block_size
    total_vecs = 2 * n_layers * n_kv_heads * seq_len
    total_elems = total_vecs * head_size

    fp32_bytes = total_elems * 4
    fp16_bytes = total_elems * 2
    q8_bytes = total_vecs * n_blocks * (2 + block_size)
    q4_bytes = total_vecs * n_blocks * (2 + block_size // 2)

    reduction_vs_q8 = 1.0 - (q4_bytes / q8_bytes) if q8_bytes > 0 else 0.0
    reduction_vs_fp16 = 1.0 - (q4_bytes / fp16_bytes) if fp16_bytes > 0 else 0.0
    compression_vs_q8 = (q8_bytes / q4_bytes) if q4_bytes > 0 else 0.0
    compression_vs_fp16 = (fp16_bytes / q4_bytes) if q4_bytes > 0 else 0.0

    return {
        "n_layers": n_layers,
        "n_kv_heads": n_kv_heads,
        "head_size": head_size,
        "seq_len": seq_len,
        "fp32_bytes": fp32_bytes,
        "fp16_bytes": fp16_bytes,
        "q8_0_bytes": q8_bytes,
        "q4_0_bytes": q4_bytes,
        "q4_0_bytes_per_elem": q4_bytes / total_elems,
        "q8_0_bytes_per_elem": q8_bytes / total_elems,
        "reduction_vs_q8_0": reduction_vs_q8,
        "reduction_vs_fp16": reduction_vs_fp16,
        "compression_vs_q8_0": compression_vs_q8,
        "compression_vs_fp16": compression_vs_fp16,
    }
