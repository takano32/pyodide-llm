"""T837.1.2: Qwen Sparse Attention (4-token block Indexer with MQA 4 Q / 1 shared K + Top-K block selection).

Provides the NumPy reference implementation for:
- Block-level key aggregation (4-token blocks by default)
- MQA block indexer scoring (index_heads queries against 1 shared key per block)
- Deterministic Top-K block selection (always retaining the current active block)
- Causal sparse attention attending only to tokens within selected blocks
"""

from __future__ import annotations

import math

import numpy as np


def aggregate_key_blocks(k_index: np.ndarray, pos: int, block_size: int = 4) -> np.ndarray:
    """Aggregate per-token shared indexer keys (seq_len, index_dim) up to `pos` inclusive into
    `(num_blocks, index_dim)` block representatives via mean pooling over each block."""
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    length = pos + 1
    num_blocks = (length + block_size - 1) // block_size
    index_dim = k_index.shape[-1]
    blocks = np.zeros((num_blocks, index_dim), dtype=np.float32)
    for b in range(num_blocks):
        start = b * block_size
        end = min(start + block_size, length)
        blocks[b] = np.mean(k_index[start:end], axis=0, dtype=np.float32)
    return blocks


def select_sparse_blocks(
    q_index: np.ndarray,
    k_blocks: np.ndarray,
    top_blocks: int = 512,
) -> np.ndarray:
    """Score blocks with MQA indexer queries `q_index` (index_heads, index_dim) against shared block keys
    `k_blocks` (num_blocks, index_dim), returning sorted int64 block indices (always keeping the latest block)."""
    if top_blocks < 1:
        raise ValueError("top_blocks must be >= 1")
    num_blocks = k_blocks.shape[0]
    if num_blocks <= top_blocks:
        return np.arange(num_blocks, dtype=np.int64)

    q_f = np.asarray(q_index, dtype=np.float32)
    k_f = np.asarray(k_blocks, dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(q_f.shape[-1]))
    # MQA score: sum of ReLU-gated or max-head dot products across index_heads (mean over heads for stability)
    head_scores = (q_f @ k_f.T) * scale  # (index_heads, num_blocks)
    scores = np.mean(head_scores, axis=0, dtype=np.float32)

    # Always include the latest (current) block; pick top_blocks - 1 from earlier blocks deterministically
    latest = num_blocks - 1
    if top_blocks == 1:
        return np.array([latest], dtype=np.int64)
    earlier = scores[:latest]
    order = np.argsort(-earlier, kind="stable")[: top_blocks - 1]
    selected = np.sort(np.append(order.astype(np.int64), latest))
    return selected


def sparse_attention(
    q: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    selected_blocks: np.ndarray,
    pos: int,
    block_size: int = 4,
) -> np.ndarray:
    """Causal multi-head / GQA attention attending only to tokens inside `selected_blocks`.

    Args:
        q: (n_heads, head_size) float32
        keys: (n_kv_heads, seq_len, head_size) float32
        values: (n_kv_heads, seq_len, head_size) float32
        selected_blocks: 1D int array of block indices
        pos: current causal position (inclusive)
        block_size: tokens per block
    Returns:
        (n_heads * head_size,) float32
    """
    q_f = np.asarray(q, dtype=np.float32)
    n_heads, head_size = q_f.shape
    n_kv_heads = keys.shape[0]
    kv_mul = n_heads // n_kv_heads
    scale = np.float32(1.0 / math.sqrt(head_size))

    # Gather causal token indices belonging to selected_blocks
    tok_indices: list[int] = []
    limit = pos + 1
    for b in selected_blocks:
        start = int(b) * block_size
        end = min(start + block_size, limit)
        if start < end:
            tok_indices.extend(range(start, end))
    if not tok_indices:
        return np.zeros(n_heads * head_size, dtype=np.float32)
    idx = np.asarray(tok_indices, dtype=np.int64)

    k_sel = keys[:, idx, :]  # (n_kv_heads, M, head_size)
    v_sel = values[:, idx, :]  # (n_kv_heads, M, head_size)
    q_grouped = q_f.reshape(n_kv_heads, kv_mul, head_size)
    att = (q_grouped @ k_sel.transpose(0, 2, 1)) * scale  # (n_kv_heads, kv_mul, M)
    att = np.exp(att - np.max(att, axis=-1, keepdims=True))
    att /= np.sum(att, axis=-1, keepdims=True)
    out = (att @ v_sel).reshape(n_heads * head_size).astype(np.float32, copy=False)
    return out
