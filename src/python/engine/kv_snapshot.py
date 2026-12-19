# engine/kv_snapshot.py (T1200 / T910.1 / T910.2): KV prefix reuse, rewind/truncation, and OPFS binary snapshots.
from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from engine.kv_q4 import (
    pack_q4_0_bytes,
    unpack_q4_0_bytes,
)
from engine.kv_q8 import (
    Q8_0_BLOCK_SIZE,
    KvMode,
    pack_q8_0_bytes,
    unpack_q8_0_bytes,
)

# T910.2.1: binary snapshot envelope [magic: 4B][version: u32][header_len: u32][utf8 json header][K/V payload]
KV_SNAPSHOT_MAGIC = b"PKVS"
KV_SNAPSHOT_VERSION = 1
_SNAPSHOT_PREFIX = struct.Struct("<4sII")


class KvSnapshotError(ValueError):
    """Base error raised when parsing or validating a serialized KV snapshot fails."""


class KvSnapshotMismatchError(KvSnapshotError):
    """Raised when a KV snapshot's model_version, tokenizer_hash, or prefix_hash does not match."""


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
    if getattr(model, "ple_conv_state", None) is not None:
        return "stateful_layer:ple_conv_state"
    if getattr(model, "local", None):
        return "sliding_window_layer"
    layers = getattr(model, "layers", None)
    if layers is not None:
        for facts in layers:
            if not isinstance(facts, dict):
                continue
            facts_dict = cast(dict[str, Any], facts)
            kind = facts_dict.get("kind", "attention")
            if kind != "attention":
                return f"non_attention_layer:{kind}"
            window = int(facts_dict.get("window", 0) or 0)
            if window > 0:
                return "sliding_window_layer"
    if external is None and (getattr(model, "key_cache", None) is None or getattr(model, "value_cache", None) is None):
        return "no_kv_cache"
    return None


def can_reuse_prefix(model: Any) -> bool:
    """Return True iff `model` supports safe KV prefix reuse and `truncate(pos)`."""
    return non_rewindable_reason(model) is None


def _zero_cache_from(cache: Any, pos: int) -> None:
    if hasattr(cache, "truncate") and callable(cache.truncate):
        cache.truncate(pos)
    elif isinstance(cache, np.ndarray):
        cache_arr = cast(NDArray[Any], cache)
        if pos < cache_arr.shape[2]:
            cache_arr[:, :, pos:] = 0
    elif isinstance(cache, list):
        for entry in cast(list[Any], cache):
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
    indexer_k_cache = getattr(model, "indexer_k_cache", None)
    if isinstance(indexer_k_cache, np.ndarray):
        idx_arr = cast(NDArray[Any], indexer_k_cache)
        if idx_arr.ndim >= 2 and pos < idx_arr.shape[1]:
            idx_arr[:, pos:] = 0
    if pos == 0:
        for state_name in getattr(model, "states", ()):
            arr = getattr(model, state_name, None)
            if isinstance(arr, np.ndarray):
                arr.fill(0)
        ple_conv_state = getattr(model, "ple_conv_state", None)
        if isinstance(ple_conv_state, np.ndarray):
            ple_conv_state.fill(0)
        if hasattr(model, "state_at"):
            model.state_at = 0
    if hasattr(model, "_forward_tokens"):
        prev_fwd = list(getattr(model, "_forward_tokens", ()))
        model._forward_tokens = prev_fwd[:pos]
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


def _iter_kv_layers(key_cache: Any, value_cache: Any) -> list[tuple[NDArray[Any] | None, NDArray[Any] | None]]:
    if isinstance(key_cache, np.ndarray) and isinstance(value_cache, np.ndarray):
        k_arr = cast(NDArray[Any], key_cache)
        v_arr = cast(NDArray[Any], value_cache)
        return [(k_arr[i], v_arr[i]) for i in range(k_arr.shape[0])]
    if isinstance(key_cache, list) and isinstance(value_cache, list):
        k_list = cast(list[NDArray[Any] | None], key_cache)
        v_list = cast(list[NDArray[Any] | None], value_cache)
        if len(k_list) != len(v_list):
            raise ValueError("key_cache and value_cache layer counts differ")
        return list(zip(k_list, v_list, strict=True))
    raise TypeError("key_cache and value_cache must both be 4D ndarrays or lists of layer arrays")


def _encode_tensor(arr: NDArray[Any], mode: KvMode, block_size: int) -> bytes:
    if mode == "fp32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if mode == "fp16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if mode == "q8_0":
        return pack_q8_0_bytes(arr, block_size=block_size)
    if mode == "q4_0":
        return pack_q4_0_bytes(arr, block_size=block_size)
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
    if mode == "q4_0":
        n_blocks = (head_size + block_size - 1) // block_size
        return outer * n_blocks * (2 + block_size // 2)
    raise ValueError(f"unsupported snapshot mode: {mode!r}")


def _decode_tensor(raw: memoryview, shape: tuple[int, ...], mode: KvMode, block_size: int) -> NDArray[Any]:
    if mode == "fp32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
    if mode == "fp16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32, copy=True)
    if mode == "q8_0":
        return unpack_q8_0_bytes(raw, shape, block_size=block_size)
    if mode == "q4_0":
        return unpack_q4_0_bytes(raw, shape, block_size=block_size)
    raise ValueError(f"unsupported snapshot mode: {mode!r}")


def serialize_kv_snapshot(
    key_cache: NDArray[Any] | list[NDArray[Any] | None],
    value_cache: NDArray[Any] | list[NDArray[Any] | None],
    tokens: Sequence[int],
    *,
    model_version: str,
    tokenizer_hash: str,
    mode: KvMode = "fp16",
    block_size: int = Q8_0_BLOCK_SIZE,
) -> bytes:
    """T910.2.1: serialize active KV prefix `[0, len(tokens))` with version and hash metadata."""
    if mode not in ("fp32", "fp16", "q8_0", "q4_0"):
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
    header_dict = cast(dict[str, Any], header)
    tokens = header_dict.get("tokens")
    if not isinstance(tokens, list):
        raise KvSnapshotError("KV snapshot tokens list does not match n_tokens")
    token_list = cast(list[int], tokens)
    if len(token_list) != header_dict.get("n_tokens"):
        raise KvSnapshotError("KV snapshot tokens list does not match n_tokens")
    if header_dict.get("prefix_hash") != compute_prefix_hash(token_list):
        raise KvSnapshotMismatchError("KV snapshot prefix_hash does not match tokens")
    return header_dict, payload_offset


def deserialize_kv_snapshot(
    raw: bytes | bytearray | memoryview,
    *,
    expected_model_version: str | None = None,
    expected_tokenizer_hash: str | None = None,
    expected_prefix_hash: str | None = None,
) -> tuple[dict[str, Any], list[NDArray[Any] | None], list[NDArray[Any] | None]]:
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
    if mode not in ("fp32", "fp16", "q8_0", "q4_0"):
        raise KvSnapshotError(f"unsupported snapshot mode: {mode!r}")
    block_size = int(header.get("block_size", Q8_0_BLOCK_SIZE))
    n_tokens = int(header["n_tokens"])
    layers_meta = header.get("layers")
    if not isinstance(layers_meta, list):
        raise KvSnapshotError("KV snapshot header missing layers metadata")

    view = memoryview(raw)
    keys: list[NDArray[Any] | None] = []
    values: list[NDArray[Any] | None] = []
    cursor = offset
    for layer_info in cast(list[dict[str, Any] | None], layers_meta):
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
