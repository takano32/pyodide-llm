# engine/kv_cache.py (T909.1, T910.1, T910.2): Python-canonical Q8_0 KV cache quantization,
# multi-mode (FP32 / FP16 / Q8_0) KV cache container, prefix reuse & rewind helpers, and
# versioned binary KV snapshot serialization for OPFS persistence.
from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

KvMode = Literal["fp32", "fp16", "q8_0"]

Q8_0_BLOCK_SIZE = 32
# GGML Q8_0 packed block layout: 2-byte float16 scale (d) + 32 int8 quants (qs) = 34 bytes / 32 elements.
Q8_0_BLOCK_BYTES = 2 + Q8_0_BLOCK_SIZE
Q8_0_BYTES_PER_ELEM = Q8_0_BLOCK_BYTES / Q8_0_BLOCK_SIZE  # 1.0625 bytes/element (46.875% smaller than FP16)

# T910.2.1: binary snapshot envelope [magic: 4B][version: u32][header_len: u32][utf8 json header][K/V payload]
KV_SNAPSHOT_MAGIC = b"PKVS"
KV_SNAPSHOT_VERSION = 1
_SNAPSHOT_PREFIX = struct.Struct("<4sII")


class KvSnapshotError(ValueError):
    """Base error raised when parsing or validating a serialized KV snapshot fails."""


class KvSnapshotMismatchError(KvSnapshotError):
    """Raised when a KV snapshot's model_version, tokenizer_hash, or prefix_hash does not match."""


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


def longest_common_prefix(
    prev_tokens: Sequence[int],
    new_tokens: Sequence[int],
    *,
    max_reuse: int | None = None,
) -> int:
    """T910.1.1: return the longest common prefix length of `prev_tokens` and `new_tokens`.

    When `max_reuse` is provided (typically `len(new_tokens) - 1` so the final prompt token is
    always forwarded to produce logits for sampling), the returned length never exceeds `max_reuse`.
    """
    limit = min(len(prev_tokens), len(new_tokens))
    if max_reuse is not None:
        limit = min(limit, max(0, max_reuse))
    matched = 0
    while matched < limit and int(prev_tokens[matched]) == int(new_tokens[matched]):
        matched += 1
    return matched


def non_rewindable_reason(model: Any) -> str | None:
    """T910.1.3: return a reason string if `model` cannot safely rewind/reuse KV prefix, else `None`.

    Models with stateful layers (linear attention / Delta Rule / Mamba / short convolution),
    sliding-window / local attention layers (`window > 0`), or external backends without a
    `truncate` hook fall back to full prefill automatically.
    """
    external = getattr(model, "external_forward", None)
    if external is not None and not hasattr(external, "truncate"):
        return "external_backend"
    if getattr(model, "stateful", None) is not None:
        return f"stateful_layer:{model.stateful}"
    if getattr(model, "local", None):
        return "sliding_window_layer"
    layers = getattr(model, "layers", None)
    if layers is not None:
        for facts in layers:
            if not isinstance(facts, dict):
                continue
            kind = facts.get("kind", "attention")
            if kind != "attention":
                return f"non_attention_layer:{kind}"
            window = int(facts.get("window", 0) or 0)
            if window > 0:
                return "sliding_window_layer"
    if external is None and (getattr(model, "key_cache", None) is None or getattr(model, "value_cache", None) is None):
        return "no_kv_cache"
    return None


def can_reuse_prefix(model: Any) -> bool:
    """Return True iff `model` supports safe KV prefix reuse and `truncate(pos)`."""
    return non_rewindable_reason(model) is None


def _zero_cache_from(cache: Any, pos: int) -> None:
    if isinstance(cache, KVCache):
        cache.truncate(pos)
    elif isinstance(cache, np.ndarray):
        if pos < cache.shape[2]:
            cache[:, :, pos:] = 0
    elif isinstance(cache, list):
        for entry in cache:
            if entry is not None and pos < entry.shape[1]:
                entry[:, pos:] = 0


def truncate_kv_cache(model: Any, pos: int) -> int:
    """T910.1.2: rewind `model`'s KV cache to `pos`, zeroing stale positions `>= pos`.

    Returns the new valid cached token length (`len(model._kv_tokens)`).
    """
    if pos < 0:
        raise ValueError(f"truncate position must be non-negative, got {pos}")
    external = getattr(model, "external_forward", None)
    if external is not None and hasattr(external, "truncate"):
        external.truncate(pos)
    else:
        key_cache = getattr(model, "key_cache", None)
        value_cache = getattr(model, "value_cache", None)
        if key_cache is not None:
            _zero_cache_from(key_cache, pos)
        if value_cache is not None:
            _zero_cache_from(value_cache, pos)
    prev = list(getattr(model, "_kv_tokens", ()))
    model._kv_tokens = prev[:pos]
    return len(model._kv_tokens)


# ---------------------------------------------------------------------------
# T910.2.1: Versioned KV snapshot binary serialization (for OPFS persistence)
# ---------------------------------------------------------------------------


def compute_prefix_hash(tokens: Sequence[int]) -> str:
    """Compute a deterministic SHA-256 hex digest identifying a token prefix."""
    h = hashlib.sha256()
    arr = np.asarray([int(t) for t in tokens], dtype="<i4")
    h.update(arr.tobytes())
    return h.hexdigest()


def _iter_kv_layers(key_cache: Any, value_cache: Any) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
    if isinstance(key_cache, np.ndarray) and isinstance(value_cache, np.ndarray):
        return [(key_cache[i], value_cache[i]) for i in range(key_cache.shape[0])]
    if isinstance(key_cache, list) and isinstance(value_cache, list):
        if len(key_cache) != len(value_cache):
            raise ValueError("key_cache and value_cache layer counts differ")
        return list(zip(key_cache, value_cache, strict=True))
    raise TypeError("key_cache and value_cache must both be 4D ndarrays or lists of layer arrays")


def _encode_tensor(arr: np.ndarray, mode: KvMode, block_size: int) -> bytes:
    if mode == "fp32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if mode == "fp16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if mode == "q8_0":
        return pack_q8_0_bytes(arr, block_size=block_size)
    raise ValueError(f"unsupported snapshot mode: {mode!r}")


def _encoded_tensor_bytes(shape: tuple[int, ...], mode: KvMode, block_size: int) -> int:
    outer = 1
    for dim in shape[:-1]:
        outer *= dim
    head_size = shape[-1]
    if mode == "fp32":
        return outer * head_size * 4
    if mode == "fp16":
        return outer * head_size * 2
    if mode == "q8_0":
        n_blocks = (head_size + block_size - 1) // block_size
        return outer * n_blocks * (2 + block_size)
    raise ValueError(f"unsupported snapshot mode: {mode!r}")


def _decode_tensor(raw: memoryview, shape: tuple[int, ...], mode: KvMode, block_size: int) -> np.ndarray:
    if mode == "fp32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
    if mode == "fp16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32, copy=True)
    if mode == "q8_0":
        return unpack_q8_0_bytes(raw, shape, block_size=block_size)
    raise ValueError(f"unsupported snapshot mode: {mode!r}")


def serialize_kv_snapshot(
    key_cache: np.ndarray | list[np.ndarray | None],
    value_cache: np.ndarray | list[np.ndarray | None],
    tokens: Sequence[int],
    *,
    model_version: str,
    tokenizer_hash: str,
    mode: KvMode = "fp16",
    block_size: int = Q8_0_BLOCK_SIZE,
) -> bytes:
    """T910.2.1: serialize active KV prefix `[0, len(tokens))` with version and hash metadata."""
    if mode not in ("fp32", "fp16", "q8_0"):
        raise ValueError(f"unsupported KV snapshot mode: {mode!r}")
    token_list = [int(t) for t in tokens]
    n_tokens = len(token_list)
    layers_meta: list[dict[str, int] | None] = []
    payload_chunks: list[bytes] = []

    for k_layer, v_layer in _iter_kv_layers(key_cache, value_cache):
        if k_layer is None or v_layer is None:
            layers_meta.append(None)
            continue
        if k_layer.shape != v_layer.shape or k_layer.ndim != 3:
            raise ValueError(f"invalid layer KV shapes: K={k_layer.shape}, V={v_layer.shape}")
        if n_tokens > k_layer.shape[1]:
            raise ValueError(f"n_tokens={n_tokens} exceeds cache capacity {k_layer.shape[1]}")
        kv_heads, _, head_size = k_layer.shape
        layers_meta.append({"kv_heads": int(kv_heads), "head_size": int(head_size)})
        if n_tokens > 0:
            payload_chunks.append(_encode_tensor(k_layer[:, :n_tokens, :], mode, block_size))
            payload_chunks.append(_encode_tensor(v_layer[:, :n_tokens, :], mode, block_size))

    header = {
        "block_size": int(block_size),
        "format_version": KV_SNAPSHOT_VERSION,
        "layers": layers_meta,
        "mode": mode,
        "model_version": str(model_version),
        "n_tokens": n_tokens,
        "prefix_hash": compute_prefix_hash(token_list),
        "tokenizer_hash": str(tokenizer_hash),
        "tokens": token_list,
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prefix = _SNAPSHOT_PREFIX.pack(KV_SNAPSHOT_MAGIC, KV_SNAPSHOT_VERSION, len(header_bytes))
    return b"".join([prefix, header_bytes, *payload_chunks])


def parse_kv_snapshot_header(raw: bytes | bytearray | memoryview) -> tuple[dict[str, Any], int]:
    """Parse and validate only the header of a KV snapshot, returning `(header_dict, payload_offset)`."""
    view = memoryview(raw)
    if len(view) < _SNAPSHOT_PREFIX.size:
        raise KvSnapshotError("KV snapshot is truncated before prefix header")
    magic, version, header_len = _SNAPSHOT_PREFIX.unpack_from(view, 0)
    if magic != KV_SNAPSHOT_MAGIC:
        raise KvSnapshotError(f"invalid KV snapshot magic: {magic!r}")
    if version != KV_SNAPSHOT_VERSION:
        raise KvSnapshotError(f"unsupported KV snapshot version: {version}")
    payload_offset = _SNAPSHOT_PREFIX.size + header_len
    if len(view) < payload_offset:
        raise KvSnapshotError("KV snapshot is truncated inside JSON header")
    try:
        header = json.loads(bytes(view[_SNAPSHOT_PREFIX.size:payload_offset]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KvSnapshotError(f"corrupt KV snapshot JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise KvSnapshotError("KV snapshot header must be a JSON object")
    tokens = header.get("tokens")
    if not isinstance(tokens, list) or len(tokens) != header.get("n_tokens"):
        raise KvSnapshotError("KV snapshot tokens list does not match n_tokens")
    if header.get("prefix_hash") != compute_prefix_hash(tokens):
        raise KvSnapshotMismatchError("KV snapshot prefix_hash does not match tokens")
    return header, payload_offset


def deserialize_kv_snapshot(
    raw: bytes | bytearray | memoryview,
    *,
    expected_model_version: str | None = None,
    expected_tokenizer_hash: str | None = None,
    expected_prefix_hash: str | None = None,
) -> tuple[dict[str, Any], list[np.ndarray | None], list[np.ndarray | None]]:
    """T910.2.1: validate and deserialize a KV snapshot into `(header, keys_per_layer, values_per_layer)`."""
    header, offset = parse_kv_snapshot_header(raw)
    if expected_model_version is not None and header.get("model_version") != expected_model_version:
        raise KvSnapshotMismatchError(
            f"model_version mismatch: snapshot={header.get('model_version')!r}, expected={expected_model_version!r}"
        )
    if expected_tokenizer_hash is not None and header.get("tokenizer_hash") != expected_tokenizer_hash:
        raise KvSnapshotMismatchError(
            f"tokenizer_hash mismatch: snapshot={header.get('tokenizer_hash')!r}, expected={expected_tokenizer_hash!r}"
        )
    if expected_prefix_hash is not None and header.get("prefix_hash") != expected_prefix_hash:
        raise KvSnapshotMismatchError(
            f"prefix_hash mismatch: snapshot={header.get('prefix_hash')!r}, expected={expected_prefix_hash!r}"
        )

    mode = header.get("mode")
    if mode not in ("fp32", "fp16", "q8_0"):
        raise KvSnapshotError(f"unsupported snapshot mode: {mode!r}")
    block_size = int(header.get("block_size", Q8_0_BLOCK_SIZE))
    n_tokens = int(header["n_tokens"])
    layers_meta = header.get("layers")
    if not isinstance(layers_meta, list):
        raise KvSnapshotError("KV snapshot header missing layers metadata")

    view = memoryview(raw)
    keys: list[np.ndarray | None] = []
    values: list[np.ndarray | None] = []
    cursor = offset
    for layer_info in layers_meta:
        if layer_info is None:
            keys.append(None)
            values.append(None)
            continue
        kv_heads = int(layer_info["kv_heads"])
        head_size = int(layer_info["head_size"])
        shape = (kv_heads, n_tokens, head_size)
        if n_tokens == 0:
            keys.append(np.zeros(shape, dtype=np.float32))
            values.append(np.zeros(shape, dtype=np.float32))
            continue
        nbytes = _encoded_tensor_bytes(shape, mode, block_size)
        if cursor + 2 * nbytes > len(view):
            raise KvSnapshotError("KV snapshot payload is truncated")
        k_arr = _decode_tensor(view[cursor:cursor + nbytes], shape, mode, block_size)
        cursor += nbytes
        v_arr = _decode_tensor(view[cursor:cursor + nbytes], shape, mode, block_size)
        cursor += nbytes
        keys.append(k_arr)
        values.append(v_arr)
    if cursor != len(view):
        raise KvSnapshotError(f"KV snapshot has {len(view) - cursor} trailing unexpected bytes")
    return header, keys, values
