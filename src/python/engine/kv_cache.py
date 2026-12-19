# engine/kv_cache.py (T909.1, T910.1, T910.2, T1200): multi-mode (FP32 / FP16 / Q8_0) KV cache container
# and facade re-exporting Q8_0 quantization (`engine.kv_q8`) and prefix/snapshot helpers (`engine.kv_snapshot`).
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from engine.kv_q4 import (
    Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_SIZE,
    Q4_0_BYTES_PER_ELEM,
    dequantize_q4_0,
    kv_q4_0_vram_comparison,
    pack_q4_0_bytes,
    quantize_q4_0,
    unpack_q4_0_bytes,
)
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
    "Pos0InvariantReport",
    "KV_SNAPSHOT_MAGIC",
    "KV_SNAPSHOT_VERSION",
    "KvMode",
    "KvSnapshotError",
    "KvSnapshotMismatchError",
    "Q4_0_BLOCK_BYTES",
    "Q4_0_BLOCK_SIZE",
    "Q4_0_BYTES_PER_ELEM",
    "Q8_0_BLOCK_BYTES",
    "Q8_0_BLOCK_SIZE",
    "Q8_0_BYTES_PER_ELEM",
    "can_reuse_prefix",
    "compute_prefix_hash",
    "dequantize_q4_0",
    "dequantize_q8_0",
    "deserialize_kv_snapshot",
    "kv_cache_bytes_estimate",
    "kv_q4_0_vram_comparison",
    "longest_common_prefix",
    "non_rewindable_reason",
    "pack_q4_0_bytes",
    "pack_q8_0_bytes",
    "parse_kv_snapshot_header",
    "quantize_q4_0",
    "quantize_q8_0",
    "serialize_kv_snapshot",
    "truncate_kv_cache",
    "check_pos0_invariants",
    "reset_pos0_state",
    "unpack_q4_0_bytes",
    "unpack_q8_0_bytes",
    "verify_pos0_reevaluation",
]


class KVCache:
    """Multi-mode KV cache supporting FP32, FP16, block-32 Q8_0, and block-32 Q4_0 storage with dynamic growth."""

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
        if mode not in ("fp32", "fp16", "q8_0", "q4_0"):
            raise ValueError(f"unsupported KV cache mode: {mode!r}")
        for name, val in (
            ("n_layers", n_layers),
            ("n_kv_heads", n_kv_heads),
            ("head_size", head_size),
            ("seq_len", seq_len),
            ("block_size", block_size),
        ):
            val_obj = cast(object, val)
            if isinstance(val_obj, bool) or not isinstance(val_obj, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if mode == "q4_0" and (block_size % 2) != 0:
            raise ValueError(f"q4_0 block_size must be even, got {block_size!r}")
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_size = head_size
        self.seq_len = seq_len
        self.mode: KvMode = mode
        self.block_size = block_size
        self.n_blocks = (head_size + block_size - 1) // block_size
        self.capacity = min(max(1, kv_start), seq_len)

        self._k_arr: NDArray[Any] | None = None
        self._v_arr: NDArray[Any] | None = None
        self._k_q: NDArray[Any] | None = None
        self._k_s: NDArray[Any] | None = None
        self._v_q: NDArray[Any] | None = None
        self._v_s: NDArray[Any] | None = None
        self._alloc(self.capacity)

    def _alloc(self, cap: int) -> None:
        if self.mode in ("q8_0", "q4_0"):
            q_last = self.block_size if self.mode == "q8_0" else self.block_size // 2
            q_dtype = np.int8 if self.mode == "q8_0" else np.uint8
            q_shape = (self.n_layers, self.n_kv_heads, cap, self.n_blocks, q_last)
            s_shape = (self.n_layers, self.n_kv_heads, cap, self.n_blocks)
            self._k_q = np.zeros(q_shape, dtype=q_dtype)
            self._k_s = np.zeros(s_shape, dtype=np.float16)
            self._v_q = np.zeros(q_shape, dtype=q_dtype)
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
        if self.mode in ("q8_0", "q4_0"):
            if self._k_q is None or self._k_s is None or self._v_q is None or self._v_s is None:
                raise RuntimeError(f"{self.mode} KV cache buffers are not initialized")
            q_last = self.block_size if self.mode == "q8_0" else self.block_size // 2
            q_dtype = np.int8 if self.mode == "q8_0" else np.uint8
            q_pad = (self.n_layers, self.n_kv_heads, add, self.n_blocks, q_last)
            s_pad = (self.n_layers, self.n_kv_heads, add, self.n_blocks)
            self._k_q = np.concatenate([self._k_q, np.zeros(q_pad, dtype=q_dtype)], axis=2)
            self._k_s = np.concatenate([self._k_s, np.zeros(s_pad, dtype=np.float16)], axis=2)
            self._v_q = np.concatenate([self._v_q, np.zeros(q_pad, dtype=q_dtype)], axis=2)
            self._v_s = np.concatenate([self._v_s, np.zeros(s_pad, dtype=np.float16)], axis=2)
        else:
            if self._k_arr is None or self._v_arr is None:
                raise RuntimeError("KV cache buffers are not initialized")
            pad_shape = (self.n_layers, self.n_kv_heads, add, self.head_size)
            self._k_arr = np.concatenate([self._k_arr, np.zeros(pad_shape, dtype=self._k_arr.dtype)], axis=2)
            self._v_arr = np.concatenate([self._v_arr, np.zeros(pad_shape, dtype=self._v_arr.dtype)], axis=2)
        self.capacity = new_cap

    def write(self, layer: int, pos: int, k: NDArray[Any], v: NDArray[Any]) -> None:
        """Write one position's K and V of shape `(n_kv_heads, head_size)` into `layer` at `pos`."""
        if layer < 0 or layer >= self.n_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        if pos < 0:
            raise IndexError(f"position {pos} must be non-negative")
        if pos >= self.capacity:
            self._grow(pos)
        if self.mode in ("q8_0", "q4_0"):
            if self._k_q is None or self._k_s is None or self._v_q is None or self._v_s is None:
                raise RuntimeError(f"{self.mode} KV cache buffers are not initialized")
            quant_fn = quantize_q8_0 if self.mode == "q8_0" else quantize_q4_0
            kq, ks = quant_fn(k, block_size=self.block_size)
            vq, vs = quant_fn(v, block_size=self.block_size)
            self._k_q[layer, :, pos] = kq
            self._k_s[layer, :, pos] = ks
            self._v_q[layer, :, pos] = vq
            self._v_s[layer, :, pos] = vs
        else:
            if self._k_arr is None or self._v_arr is None:
                raise RuntimeError("KV cache buffers are not initialized")
            dtype = np.float16 if self.mode == "fp16" else np.float32
            self._k_arr[layer, :, pos] = np.asarray(k, dtype=dtype)
            self._v_arr[layer, :, pos] = np.asarray(v, dtype=dtype)

    def read(self, layer: int, first: int, end: int) -> tuple[NDArray[Any], NDArray[Any]]:
        """Read `[first, end)` positions for `layer` as float32 arrays `(n_kv_heads, end - first, head_size)`."""
        if layer < 0 or layer >= self.n_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.n_layers})")
        if first < 0 or end < first or end > self.capacity:
            raise IndexError(f"read range [{first}, {end}) out of bounds [0, {self.capacity}]")
        if self.mode in ("q8_0", "q4_0"):
            if self._k_q is None or self._k_s is None or self._v_q is None or self._v_s is None:
                raise RuntimeError(f"{self.mode} KV cache buffers are not initialized")
            dequant_fn = dequantize_q8_0 if self.mode == "q8_0" else dequantize_q4_0
            keys = dequant_fn(self._k_q[layer, :, first:end], self._k_s[layer, :, first:end], out_dim=self.head_size)
            values = dequant_fn(self._v_q[layer, :, first:end], self._v_s[layer, :, first:end], out_dim=self.head_size)
            return keys, values
        if self._k_arr is None or self._v_arr is None:
            raise RuntimeError("KV cache buffers are not initialized")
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
        if self.mode in ("q8_0", "q4_0"):
            if self._k_q is None or self._k_s is None or self._v_q is None or self._v_s is None:
                raise RuntimeError(f"{self.mode} KV cache buffers are not initialized")
            self._k_q[:, :, pos:] = 0
            self._k_s[:, :, pos:] = 0
            self._v_q[:, :, pos:] = 0
            self._v_s[:, :, pos:] = 0
        else:
            if self._k_arr is None or self._v_arr is None:
                raise RuntimeError("KV cache buffers are not initialized")
            self._k_arr[:, :, pos:] = 0
            self._v_arr[:, :, pos:] = 0

    def memory_bytes(self) -> int:
        """Exact currently allocated bytes held by this cache."""
        if self.mode in ("q8_0", "q4_0"):
            if self._k_q is None or self._k_s is None or self._v_q is None or self._v_s is None:
                raise RuntimeError(f"{self.mode} KV cache buffers are not initialized")
            return int(self._k_q.nbytes + self._k_s.nbytes + self._v_q.nbytes + self._v_s.nbytes)
        if self._k_arr is None or self._v_arr is None:
            raise RuntimeError("KV cache buffers are not initialized")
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

    def memory_savings_vs_q8(self, seq_len: int | None = None) -> float:
        """Fractional memory savings relative to Q8_0 KV cache (positive = smaller than Q8_0)."""
        target = self.seq_len if seq_len is None else seq_len
        q8_bytes = kv_cache_bytes_estimate(
            self.n_layers, self.n_kv_heads, self.head_size, target, "q8_0", block_size=self.block_size
        )
        cur_bytes = self.projected_memory_bytes(target)
        return 1.0 - (cur_bytes / q8_bytes) if q8_bytes > 0 else 0.0

    def check_nonzero_from(self, start_pos: int) -> list[str]:
        """Return violation messages for any non-zero KV buffer entries at positions >= start_pos."""
        found: list[str] = []
        buffers: tuple[tuple[str, NDArray[Any] | None], ...] = (
            (("_k_q", self._k_q), ("_k_s", self._k_s), ("_v_q", self._v_q), ("_v_s", self._v_s))
            if self.mode in ("q8_0", "q4_0")
            else (("_k_arr", self._k_arr), ("_v_arr", self._v_arr))
        )
        for lbl, arr in buffers:
            if arr is not None and start_pos < arr.shape[2] and bool(np.any(arr[:, :, start_pos:] != 0)):
                found.append(f"KVCache.{lbl} has non-zero entries at pos >= {start_pos}")
        return found


# ---------------------------------------------------------------------------
# T910.1: Prefix reuse, KV rewind, and non-rewindable layer safety checks
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# T314: pos-0 KV / conv / recurrent state re-evaluation invariant checks
# ---------------------------------------------------------------------------

_STATEFUL_ARRAY_ATTRS: tuple[str, ...] = (
    "conv_state",
    "delta_state",
    "mamba2_conv_state",
    "mamba2_ssm_state",
    "lightning_state",
    "ple_conv_state",
    "rwkv7_att_x_prev",
    "rwkv7_wkv_state",
    "rwkv7_ffn_x_prev",
)


@dataclass(frozen=True)
class Pos0InvariantReport:
    """Result of checking T314 pos-0 KV and conv/recurrent cache invariants."""

    ok: bool
    kv_clean: bool
    stateful_clean: bool
    state_at_valid: bool
    violations: tuple[str, ...] = ()


def _kv_slice_has_nonzero(arr: Any, start_pos: int) -> bool:
    if arr is None:
        return False
    if isinstance(arr, list):
        return any(_kv_slice_has_nonzero(item, start_pos) for item in cast(list[Any], arr))
    if isinstance(arr, np.ndarray):
        nd = cast(NDArray[Any], arr)
        if nd.ndim >= 2:
            if start_pos >= nd.shape[-2]:
                return False
            return bool(np.any(nd[..., start_pos:, :] != 0))
    return False


def _zero_kv_from(arr: Any, start_pos: int) -> None:
    if arr is None:
        return
    if isinstance(arr, list):
        for item in cast(list[Any], arr):
            _zero_kv_from(item, start_pos)
    elif isinstance(arr, np.ndarray):
        nd = cast(NDArray[Any], arr)
        if nd.ndim >= 2 and start_pos < nd.shape[-2]:
            nd[..., start_pos:, :] = 0


def reset_pos0_state(target: Any) -> None:
    """Reset KV caches and conv/recurrent states so a fresh pos=0 evaluation starts cleanly (T314)."""
    if isinstance(target, KVCache):
        target.truncate(0)
        return
    kv_obj = getattr(target, "kv_cache", None)
    if isinstance(kv_obj, KVCache):
        kv_obj.truncate(0)
    for name in ("key_cache", "value_cache"):
        _zero_kv_from(getattr(target, name, None), 0)
    for attr in ("mla_cache", "llama4_cache", "rwkv7_state", "stateful_runtime"):
        obj = getattr(target, attr, None)
        if obj is not None and callable(getattr(obj, "reset", None)):
            obj.reset()
    for attr in _STATEFUL_ARRAY_ATTRS:
        arr = getattr(target, attr, None)
        if isinstance(arr, np.ndarray):
            cast(NDArray[Any], arr).fill(0.0)
    if hasattr(target, "state_at"):
        target.state_at = 0
    if hasattr(target, "_forward_tokens"):
        target._forward_tokens = []


def check_pos0_invariants(target: Any, *, expect_post_pos0: bool = False) -> Pos0InvariantReport:
    """Verify T314 pos-0 KV/conv/recurrent cache invariants.

    When ``expect_post_pos0=False`` (default, pre-run / after reset):
    - All KV cache positions ``[0, cap)`` must be zero.
    - All conv/recurrent state arrays and ``stateful_runtime`` must be zeroed.
    - ``state_at`` (if present) must be 0.

    When ``expect_post_pos0=True`` (immediately after running token at ``pos=0``):
    - KV cache positions ``[1, cap)`` must remain zero (no stale tail from prior runs).
    - ``state_at`` (if present) must be 1.
    """
    violations: list[str] = []
    start_pos = 1 if expect_post_pos0 else 0
    kv_clean = True
    stateful_clean = True
    state_at_valid = True

    if isinstance(target, KVCache):
        found = target.check_nonzero_from(start_pos)
        return Pos0InvariantReport(
            ok=not found,
            kv_clean=not found,
            stateful_clean=True,
            state_at_valid=True,
            violations=tuple(found),
        )

    kv_obj = getattr(target, "kv_cache", None)
    if isinstance(kv_obj, KVCache):
        sub = check_pos0_invariants(kv_obj, expect_post_pos0=expect_post_pos0)
        if not sub.kv_clean:
            kv_clean = False
            violations.extend(sub.violations)

    for name in ("key_cache", "value_cache"):
        if _kv_slice_has_nonzero(getattr(target, name, None), start_pos):
            kv_clean = False
            violations.append(f"{name} has non-zero entries at pos >= {start_pos}")

    mla_cache = getattr(target, "mla_cache", None)
    if mla_cache is not None:
        buf = getattr(mla_cache, "_buf", None)
        if isinstance(buf, np.ndarray):
            buf_nd = cast(NDArray[Any], buf)
            if start_pos < buf_nd.shape[1] and bool(np.any(buf_nd[:, start_pos:, :] != 0)):
                kv_clean = False
                violations.append(f"mla_cache has non-zero entries at pos >= {start_pos}")

    if not expect_post_pos0:
        for attr in _STATEFUL_ARRAY_ATTRS:
            arr = getattr(target, attr, None)
            if isinstance(arr, np.ndarray) and bool(np.any(cast(NDArray[Any], arr) != 0)):
                stateful_clean = False
                violations.append(f"{attr} is non-zero before pos=0")
        rt = getattr(target, "stateful_runtime", None)
        if rt is not None and callable(getattr(rt, "is_zeroed", None)) and not rt.is_zeroed():
            stateful_clean = False
            violations.append("stateful_runtime is not zeroed before pos=0")
        rwkv_state = getattr(target, "rwkv7_state", None)
        if rwkv_state is not None:
            for s_attr in ("att_x_prev", "wkv_state", "ffn_x_prev"):
                arr = getattr(rwkv_state, s_attr, None)
                if isinstance(arr, np.ndarray) and bool(np.any(cast(NDArray[Any], arr) != 0)):
                    stateful_clean = False
                    violations.append(f"rwkv7_state.{s_attr} is non-zero before pos=0")

    if hasattr(target, "state_at"):
        expected = 1 if expect_post_pos0 else 0
        actual = target.state_at
        if actual != expected:
            state_at_valid = False
            violations.append(f"state_at is {actual}, expected {expected}")

    return Pos0InvariantReport(
        ok=not violations,
        kv_clean=kv_clean,
        stateful_clean=stateful_clean,
        state_at_valid=state_at_valid,
        violations=tuple(violations),
    )


def verify_pos0_reevaluation(
    model: Any,
    token: int,
    *,
    warmup_tokens: tuple[int, ...] = (1, 2),
    atol: float = 1e-5,
) -> tuple[bool, float]:
    """Verify re-evaluating ``token`` at ``pos=0`` matches a clean ``pos=0`` run (T314).

    Runs ``token`` at ``pos=0``, advances through ``warmup_tokens`` at ``pos=1..``,
    then re-evaluates ``token`` at ``pos=0`` and compares the resulting logits.
    Returns ``(matched, max_abs_diff)``.
    """
    reset_pos0_state(model)
    first = np.asarray(model.forward(int(token), 0), dtype=np.float32)
    for i, tok in enumerate(warmup_tokens, start=1):
        model.forward(int(tok), i)
    second = np.asarray(model.forward(int(token), 0), dtype=np.float32)
    diff = float(np.max(np.abs(first - second))) if first.size > 0 else 0.0
    return diff <= atol, diff
