# engine/kv_cache.py (T909.1, T910.1, T910.2, T1200): multi-mode (FP32 / FP16 / Q8_0) KV cache container
# and facade re-exporting Q8_0 quantization (`engine.kv_q8`) and prefix/snapshot helpers (`engine.kv_snapshot`).
from __future__ import annotations

import numpy as np

from engine.kv_q8 import (
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_SIZE,
    Q8_0_BYTES_PER_ELEM,
    KvMode,
    dequantize_q8_0,
    kv_cache_bytes_estimate,
    pack_q8_0_bytes,
    quantize_q8_0,
    unpack_q8_0_bytes,
)
from engine.kv_snapshot import (
    KV_SNAPSHOT_MAGIC,
    KV_SNAPSHOT_VERSION,
    KvSnapshotError,
    KvSnapshotMismatchError,
    can_reuse_prefix,
    compute_prefix_hash,
    deserialize_kv_snapshot,
    longest_common_prefix,
    non_rewindable_reason,
    parse_kv_snapshot_header,
    serialize_kv_snapshot,
    truncate_kv_cache,
)

__all__ = [
    "KVCache",
    "KV_SNAPSHOT_MAGIC",
    "KV_SNAPSHOT_VERSION",
    "KvMode",
    "KvSnapshotError",
    "KvSnapshotMismatchError",
    "Q8_0_BLOCK_BYTES",
    "Q8_0_BLOCK_SIZE",
    "Q8_0_BYTES_PER_ELEM",
    "can_reuse_prefix",
    "compute_prefix_hash",
    "dequantize_q8_0",
    "deserialize_kv_snapshot",
    "kv_cache_bytes_estimate",
    "longest_common_prefix",
    "non_rewindable_reason",
    "pack_q8_0_bytes",
    "parse_kv_snapshot_header",
    "quantize_q8_0",
    "serialize_kv_snapshot",
    "truncate_kv_cache",
    "unpack_q8_0_bytes",
]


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
        for name, val in (
            ("n_layers", n_layers),
            ("n_kv_heads", n_kv_heads),
            ("head_size", head_size),
            ("seq_len", seq_len),
            ("block_size", block_size),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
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
        if layer < 0 or layer >= self.n_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        if pos < 0:
            raise IndexError(f"position {pos} must be non-negative")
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
        if layer < 0 or layer >= self.n_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        if first < 0 or end < first or end > self.capacity:
            raise IndexError(f"read range [{first}, {end}) out of bounds [0, {self.capacity}]")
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

    def truncate(self, pos: int) -> None:
        """T910.1.2: rewind KV cache to `pos`, zeroing all slots at `[pos, capacity)`."""
        if pos < 0 or pos > self.seq_len:
            raise ValueError(f"truncate position {pos} out of range [0, {self.seq_len}]")
        if pos >= self.capacity:
            return
        if self.mode == "q8_0":
            assert self._k_q is not None and self._k_s is not None and self._v_q is not None and self._v_s is not None
            self._k_q[:, :, pos:] = 0
            self._k_s[:, :, pos:] = 0
            self._v_q[:, :, pos:] = 0
            self._v_s[:, :, pos:] = 0
        else:
            assert self._k_arr is not None and self._v_arr is not None
            self._k_arr[:, :, pos:] = 0
            self._v_arr[:, :, pos:] = 0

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


# ---------------------------------------------------------------------------
# T910.1: Prefix reuse, KV rewind, and non-rewindable layer safety checks
# ---------------------------------------------------------------------------


