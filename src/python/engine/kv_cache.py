# engine/kv_cache.py (T909.1): Python-canonical Q8_0 KV cache quantization, dequantization,
# and multi-mode (FP32 / FP16 / Q8_0) KV cache container with memory footprint accounting.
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


class KVCache:
    """Multi-mode KV cache supporting FP32, FP16, and block-32 Q8_0 storage with dynamic growth."""

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_size: int,
        seq_len: int,
        mode: KvMode = "fp16",
        kv_start: int = 256,
        block_size: int = Q8_0_BLOCK_SIZE,
    ) -> None:
        if mode not in ("fp32", "fp16", "q8_0"):
            raise ValueError(f"unsupported KV cache mode: {mode!r}")
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_size = head_size
        self.seq_len = seq_len
        self.mode: KvMode = mode
        self.block_size = block_size
        self.n_blocks = (head_size + block_size - 1) // block_size
        self.capacity = min(max(1, kv_start), seq_len)

        self._k_arr: np.ndarray | None = None
        self._v_arr: np.ndarray | None = None
        self._k_q: np.ndarray | None = None
        self._k_s: np.ndarray | None = None
        self._v_q: np.ndarray | None = None
        self._v_s: np.ndarray | None = None
        self._alloc(self.capacity)

    def _alloc(self, cap: int) -> None:
        if self.mode == "q8_0":
            q_shape = (self.n_layers, self.n_kv_heads, cap, self.n_blocks, self.block_size)
            s_shape = (self.n_layers, self.n_kv_heads, cap, self.n_blocks)
            self._k_q = np.zeros(q_shape, dtype=np.int8)
            self._k_s = np.zeros(s_shape, dtype=np.float16)
            self._v_q = np.zeros(q_shape, dtype=np.int8)
            self._v_s = np.zeros(s_shape, dtype=np.float16)
        else:
            dtype = np.float16 if self.mode == "fp16" else np.float32
            shape = (self.n_layers, self.n_kv_heads, cap, self.head_size)
            self._k_arr = np.zeros(shape, dtype=dtype)
            self._v_arr = np.zeros(shape, dtype=dtype)

    def _grow(self, pos: int) -> None:
        if pos < self.capacity:
            return
        if pos >= self.seq_len:
            raise IndexError(f"position {pos} exceeds seq_len {self.seq_len}")
        new_cap = min(max(self.capacity * 2, pos + 1), self.seq_len)
        add = new_cap - self.capacity
        if self.mode == "q8_0":
            assert self._k_q is not None and self._k_s is not None and self._v_q is not None and self._v_s is not None
            q_pad = (self.n_layers, self.n_kv_heads, add, self.n_blocks, self.block_size)
            s_pad = (self.n_layers, self.n_kv_heads, add, self.n_blocks)
            self._k_q = np.concatenate([self._k_q, np.zeros(q_pad, dtype=np.int8)], axis=2)
            self._k_s = np.concatenate([self._k_s, np.zeros(s_pad, dtype=np.float16)], axis=2)
            self._v_q = np.concatenate([self._v_q, np.zeros(q_pad, dtype=np.int8)], axis=2)
            self._v_s = np.concatenate([self._v_s, np.zeros(s_pad, dtype=np.float16)], axis=2)
        else:
            assert self._k_arr is not None and self._v_arr is not None
            pad_shape = (self.n_layers, self.n_kv_heads, add, self.head_size)
            self._k_arr = np.concatenate([self._k_arr, np.zeros(pad_shape, dtype=self._k_arr.dtype)], axis=2)
            self._v_arr = np.concatenate([self._v_arr, np.zeros(pad_shape, dtype=self._v_arr.dtype)], axis=2)
        self.capacity = new_cap

    def write(self, layer: int, pos: int, k: np.ndarray, v: np.ndarray) -> None:
        """Write one position's K and V of shape `(n_kv_heads, head_size)` into `layer` at `pos`."""
        if pos >= self.capacity:
            self._grow(pos)
        if self.mode == "q8_0":
            assert self._k_q is not None and self._k_s is not None and self._v_q is not None and self._v_s is not None
            kq, ks = quantize_q8_0(k, block_size=self.block_size)
            vq, vs = quantize_q8_0(v, block_size=self.block_size)
            self._k_q[layer, :, pos] = kq
            self._k_s[layer, :, pos] = ks
            self._v_q[layer, :, pos] = vq
            self._v_s[layer, :, pos] = vs
        else:
            assert self._k_arr is not None and self._v_arr is not None
            dtype = np.float16 if self.mode == "fp16" else np.float32
            self._k_arr[layer, :, pos] = np.asarray(k, dtype=dtype)
            self._v_arr[layer, :, pos] = np.asarray(v, dtype=dtype)

    def read(self, layer: int, first: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Read `[first, end)` positions for `layer` as float32 arrays `(n_kv_heads, end - first, head_size)`."""
        if self.mode == "q8_0":
            assert self._k_q is not None and self._k_s is not None and self._v_q is not None and self._v_s is not None
            keys = dequantize_q8_0(self._k_q[layer, :, first:end], self._k_s[layer, :, first:end], out_dim=self.head_size)
            values = dequantize_q8_0(self._v_q[layer, :, first:end], self._v_s[layer, :, first:end], out_dim=self.head_size)
            return keys, values
        assert self._k_arr is not None and self._v_arr is not None
        return (
            np.asarray(self._k_arr[layer, :, first:end], dtype=np.float32),
            np.asarray(self._v_arr[layer, :, first:end], dtype=np.float32),
        )

    def memory_bytes(self) -> int:
        """Exact currently allocated bytes held by this cache."""
        if self.mode == "q8_0":
            assert self._k_q is not None and self._k_s is not None and self._v_q is not None and self._v_s is not None
            return int(self._k_q.nbytes + self._k_s.nbytes + self._v_q.nbytes + self._v_s.nbytes)
        assert self._k_arr is not None and self._v_arr is not None
        return int(self._k_arr.nbytes + self._v_arr.nbytes)

    def projected_memory_bytes(self, seq_len: int | None = None) -> int:
        """Projected total KV cache bytes at `seq_len` (default: `self.seq_len`)."""
        return kv_cache_bytes_estimate(
            self.n_layers,
            self.n_kv_heads,
            self.head_size,
            self.seq_len if seq_len is None else seq_len,
            self.mode,
            block_size=self.block_size,
        )

    def memory_savings_vs_fp16(self, seq_len: int | None = None) -> float:
        """Fractional memory savings relative to FP16 KV cache (positive = smaller than FP16)."""
        target = self.seq_len if seq_len is None else seq_len
        fp16_bytes = kv_cache_bytes_estimate(
            self.n_layers, self.n_kv_heads, self.head_size, target, "fp16", block_size=self.block_size
        )
        cur_bytes = self.projected_memory_bytes(target)
        return 1.0 - (cur_bytes / fp16_bytes) if fp16_bytes > 0 else 0.0
