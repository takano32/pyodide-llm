# engine/kv_q8.py (T1200 / T909.1): Q8_0 KV cache quantization, packing, and memory estimation.
from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

KvMode = Literal["fp32", "fp16", "q8_0", "q4_0"]

Q8_0_BLOCK_SIZE = 32
# GGML Q8_0 packed block layout: 2-byte float16 scale (d) + 32 int8 quants (qs) = 34 bytes / 32 elements.
Q8_0_BLOCK_BYTES = 2 + Q8_0_BLOCK_SIZE
Q8_0_BYTES_PER_ELEM = Q8_0_BLOCK_BYTES / Q8_0_BLOCK_SIZE  # 1.0625 bytes/element (46.875% smaller than FP16)


def quantize_q8_0(x: NDArray[Any], block_size: int = Q8_0_BLOCK_SIZE) -> tuple[NDArray[Any], NDArray[Any]]:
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
    quants: NDArray[Any],
    scales: NDArray[Any],
    out_dim: int | None = None,
) -> NDArray[Any]:
    """Dequantize block-wise Q8_0 `(quants: int8, scales: float16)` back to `float32`."""
    q_arr = np.asarray(quants, dtype=np.int8)
    s_arr = np.asarray(scales, dtype=np.float16).astype(np.float32)
    if q_arr.ndim < 2 or q_arr.shape[:-1] != s_arr.shape:
        raise ValueError(f"shape mismatch: quants={q_arr.shape}, scales={s_arr.shape}")
    restored = (q_arr.astype(np.float32) * s_arr[..., None]).reshape(*q_arr.shape[:-2], -1)
    if out_dim is not None and out_dim < restored.shape[-1]:
        return np.ascontiguousarray(restored[..., :out_dim], dtype=np.float32)
    return np.ascontiguousarray(restored, dtype=np.float32)


def pack_q8_0_bytes(x: NDArray[Any], block_size: int = Q8_0_BLOCK_SIZE) -> bytes:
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
) -> NDArray[Any]:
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
    elif mode == "q4_0":
        if block_size <= 0 or (block_size % 2) != 0:
            raise ValueError(f"q4_0 block_size must be a positive even integer, got {block_size}")
        n_blocks = (head_size + block_size - 1) // block_size
        per_vec = n_blocks * (2 + block_size // 2)
    else:
        raise ValueError(f"unsupported KV mode: {mode!r}")
    return 2 * n_layers * n_kv_heads * seq_len * per_vec


def hybrid_kv_cache_bytes_estimate(
    layer_kinds: list[str] | tuple[str, ...],
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    mode: KvMode = "fp16",
    *,
    layer_windows: list[int] | tuple[int, ...] | None = None,
    recurrent_state_bytes: int = 0,
    block_size: int = Q8_0_BLOCK_SIZE,
) -> dict[str, int]:
    """Compute exact KV cache and O(1) recurrent state bytes for hybrid Attention + RNN/SSM/Conv models (T1190).

    Only layers whose kind is ``"attention"`` contribute to dynamic KV cache bytes.
    Constant-memory layers (``"conv"``, ``"linear"``, ``"ssm"``, ``"rnn"``, ``"rwkv"``, ``"delta"``)
    contribute 0 dynamic KV bytes and are accounted for in ``recurrent_state_bytes``.
    """
    if n_kv_heads < 0 or head_size < 0 or seq_len < 0 or recurrent_state_bytes < 0:
        raise ValueError("hybrid_kv_cache_bytes_estimate: dimensions, seq_len, and state bytes must be >= 0")
    if layer_windows is not None and len(layer_windows) != len(layer_kinds):
        raise ValueError("hybrid_kv_cache_bytes_estimate: layer_windows length must match layer_kinds")

    if mode == "fp32":
        per_vec = head_size * 4
    elif mode == "fp16":
        per_vec = head_size * 2
    elif mode == "q8_0":
        n_blocks = (head_size + block_size - 1) // block_size if head_size > 0 else 0
        per_vec = n_blocks * (2 + block_size)
    elif mode == "q4_0":
        if block_size <= 0 or (block_size % 2) != 0:
            raise ValueError(f"q4_0 block_size must be a positive even integer, got {block_size}")
        n_blocks = (head_size + block_size - 1) // block_size if head_size > 0 else 0
        per_vec = n_blocks * (2 + block_size // 2)
    else:
        raise ValueError(f"unsupported KV mode: {mode!r}")

    bytes_per_layer_token = 2 * n_kv_heads * per_vec
    attending_layers = 0
    constant_memory_layers = 0
    kv_bytes = 0
    unbounded_attending_layers = 0

    for idx, kind in enumerate(layer_kinds):
        if kind == "attention":
            attending_layers += 1
            win = 0 if layer_windows is None else int(layer_windows[idx])
            if win < 0:
                raise ValueError(f"hybrid_kv_cache_bytes_estimate: invalid window ({win}) at layer {idx}")
            effective_len = min(seq_len, win) if win > 0 else seq_len
            if win == 0:
                unbounded_attending_layers += 1
            kv_bytes += bytes_per_layer_token * effective_len
        else:
            constant_memory_layers += 1

    return {
        "total_layers": len(layer_kinds),
        "attending_layers": attending_layers,
        "constant_memory_layers": constant_memory_layers,
        "kv_bytes": kv_bytes,
        "kv_bytes_per_token": unbounded_attending_layers * bytes_per_layer_token,
        "recurrent_state_bytes": recurrent_state_bytes,
        "total_bytes": kv_bytes + recurrent_state_bytes,
    }
