"""T837.1.2 / T1670: Qwen Sparse Attention (4-token block Indexer with MQA 4 Q / 1 shared K + Top-K block selection).

Provides the NumPy reference implementation for:
- Block-level key aggregation (4-token blocks by default)
- MQA block indexer scoring (index_heads queries against 1 shared key per block)
- Deterministic Top-K block selection (always retaining the current active block)
- Causal sparse attention attending only to tokens within selected blocks
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

Float32Array = NDArray[np.float32]
Int64Array = NDArray[np.int64]

MAX_ELEMENTS: Final[int] = 64 * 1024 * 1024
MAX_BLOCK_SIZE: Final[int] = 4096

__all__ = [
    "MAX_BLOCK_SIZE",
    "MAX_ELEMENTS",
    "aggregate_key_blocks",
    "select_sparse_blocks",
    "sparse_attention",
]


def _strict_int(value: Any, label: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{label} must be <= {max_value}, got {value}")
    return value


def _as_numeric_f32(
    raw: ArrayLike,
    label: str,
    *,
    ndim: int,
    check_finite: bool = True,
) -> Float32Array:
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{label} must be a numeric array, got {type(raw).__name__}")
    arr = np.asarray(raw)
    if arr.dtype == object or arr.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"{label} must have a numeric dtype, got {arr.dtype}")
    if arr.ndim != ndim:
        raise ValueError(f"{label} must be {ndim}D, got shape {arr.shape}")
    if arr.size == 0 or any(d <= 0 for d in arr.shape):
        raise ValueError(f"{label} must be non-empty, got shape {arr.shape}")
    if arr.size > MAX_ELEMENTS:
        raise ValueError(f"{label} element count ({arr.size}) exceeds maximum ({MAX_ELEMENTS})")
    f32 = arr.astype(np.float32, copy=False)
    if check_finite and not np.all(np.isfinite(f32)):
        raise ValueError(f"{label} contains non-finite (NaN/Inf) values")
    return f32


def _as_block_indices(raw: ArrayLike) -> Int64Array:
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"selected_blocks must be a 1D integer array, got {type(raw).__name__}")
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"selected_blocks must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    if arr.dtype == object or arr.dtype.kind not in ("i", "u"):
        raise TypeError(f"selected_blocks must have an integer dtype, got {arr.dtype}")
    if arr.size > MAX_ELEMENTS:
        raise ValueError(f"selected_blocks count ({arr.size}) exceeds maximum ({MAX_ELEMENTS})")
    idx = arr.astype(np.int64, copy=False)
    if np.any(idx < 0):
        raise ValueError("selected_blocks must contain non-negative block indices")
    return idx


def aggregate_key_blocks(k_index: ArrayLike, pos: int, block_size: int = 4) -> Float32Array:
    """Aggregate per-token shared indexer keys (seq_len, index_dim) up to `pos` inclusive into
    `(num_blocks, index_dim)` block representatives via mean pooling over each block."""
    bs = _strict_int(block_size, "block_size", min_value=1, max_value=MAX_BLOCK_SIZE)
    k_f = _as_numeric_f32(k_index, "k_index", ndim=2, check_finite=False)
    seq_len, index_dim = k_f.shape
    p = _strict_int(pos, "pos", min_value=0, max_value=seq_len - 1)
    length = p + 1
    if not np.all(np.isfinite(k_f[:length])):
        raise ValueError("k_index contains non-finite (NaN/Inf) values within [0..pos]")

    num_blocks = (length + bs - 1) // bs
    blocks = np.zeros((num_blocks, index_dim), dtype=np.float32)
    for b in range(num_blocks):
        start = b * bs
        end = min(start + bs, length)
        blocks[b] = np.mean(k_f[start:end], axis=0, dtype=np.float32)
    return blocks


def select_sparse_blocks(
    q_index: ArrayLike,
    k_blocks: ArrayLike,
    top_blocks: int = 512,
) -> Int64Array:
    """Score blocks with MQA indexer queries `q_index` (index_heads, index_dim) against shared block keys
    `k_blocks` (num_blocks, index_dim), returning sorted int64 block indices (always keeping the latest block)."""
    top_k = _strict_int(top_blocks, "top_blocks", min_value=1)
    q_f = _as_numeric_f32(q_index, "q_index", ndim=2, check_finite=True)
    k_f = _as_numeric_f32(k_blocks, "k_blocks", ndim=2, check_finite=True)
    if q_f.shape[1] != k_f.shape[1]:
        raise ValueError(f"index_dim mismatch: q_index has {q_f.shape[1]}, k_blocks has {k_f.shape[1]}")

    num_blocks = k_f.shape[0]
    if num_blocks <= top_k:
        return np.arange(num_blocks, dtype=np.int64)

    scale = np.float32(1.0 / math.sqrt(q_f.shape[-1]))
    # MQA score: mean dot product across index_heads for stability
    head_scores = (q_f @ k_f.T) * scale  # (index_heads, num_blocks)
    scores = np.mean(head_scores, axis=0, dtype=np.float32)
    if not np.all(np.isfinite(scores)):
        raise ValueError("block indexer scores overflowed to non-finite values")

    # Always include the latest (current) block; pick top_blocks - 1 from earlier blocks deterministically
    latest = num_blocks - 1
    if top_k == 1:
        return np.array([latest], dtype=np.int64)
    earlier = scores[:latest]
    order = np.argsort(-earlier, kind="stable")[: top_k - 1]
    selected = np.sort(np.append(order.astype(np.int64), latest))
    return selected


def sparse_attention(
    q: ArrayLike,
    keys: ArrayLike,
    values: ArrayLike,
    selected_blocks: ArrayLike,
    pos: int,
    block_size: int = 4,
) -> Float32Array:
    """Causal multi-head / GQA attention attending only to tokens inside `selected_blocks`.

    Args:
        q: (n_heads, head_size) float32
        keys: (n_kv_heads, seq_len, head_size) float32
        values: (n_kv_heads, seq_len, head_size) float32
        selected_blocks: 1D non-negative int array of block indices
        pos: current causal position (inclusive)
        block_size: tokens per block
    Returns:
        (n_heads * head_size,) float32
    """
    bs = _strict_int(block_size, "block_size", min_value=1, max_value=MAX_BLOCK_SIZE)
    q_f = _as_numeric_f32(q, "q", ndim=2, check_finite=True)
    k_f = _as_numeric_f32(keys, "keys", ndim=3, check_finite=False)
    v_f = _as_numeric_f32(values, "values", ndim=3, check_finite=False)
    blocks = _as_block_indices(selected_blocks)

    n_heads, head_size = q_f.shape
    n_kv_heads, seq_len, k_head = k_f.shape
    if k_f.shape != v_f.shape:
        raise ValueError(f"keys shape {k_f.shape} != values shape {v_f.shape}")
    if k_head != head_size:
        raise ValueError(f"head_size mismatch: q has {head_size}, keys/values have {k_head}")
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

    p = _strict_int(pos, "pos", min_value=0, max_value=seq_len - 1)
    kv_mul = n_heads // n_kv_heads
    scale = np.float32(1.0 / math.sqrt(head_size))

    # Gather causal token indices belonging to selected_blocks
    tok_indices: list[int] = []
    limit = p + 1
    for b in blocks:
        start = int(b) * bs
        end = min(start + bs, limit)
        if start < end:
            tok_indices.extend(range(start, end))
    if not tok_indices:
        return np.zeros(n_heads * head_size, dtype=np.float32)
    idx = np.asarray(tok_indices, dtype=np.int64)

    k_sel = k_f[:, idx, :]  # (n_kv_heads, M, head_size)
    v_sel = v_f[:, idx, :]  # (n_kv_heads, M, head_size)
    if not np.all(np.isfinite(k_sel)) or not np.all(np.isfinite(v_sel)):
        raise ValueError("selected keys/values contain non-finite (NaN/Inf) values")

    q_grouped = q_f.reshape(n_kv_heads, kv_mul, head_size)
    att = (q_grouped @ k_sel.transpose(0, 2, 1)) * scale  # (n_kv_heads, kv_mul, M)
    if not np.all(np.isfinite(att)):
        raise ValueError("attention logits overflowed to non-finite values")
    att = np.exp(att - np.max(att, axis=-1, keepdims=True))
    att /= np.sum(att, axis=-1, keepdims=True)
    out = (att @ v_sel).reshape(n_heads * head_size).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("sparse_attention output overflowed to non-finite values")
    return out
