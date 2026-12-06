"""Unit tests for T837.1.2 Qwen Sparse Attention block Indexer & causal sparse attention."""

from __future__ import annotations

import math

import numpy as np
from engine.sparse_attn import aggregate_key_blocks, select_sparse_blocks, sparse_attention


def _dense_attention(q: np.ndarray, keys: np.ndarray, values: np.ndarray, pos: int) -> np.ndarray:
    n_heads, head_size = q.shape
    n_kv_heads = keys.shape[0]
    kv_mul = n_heads // n_kv_heads
    k = keys[:, : pos + 1, :]
    v = values[:, : pos + 1, :]
    att = (q.reshape(n_kv_heads, kv_mul, head_size) @ k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(head_size))
    att = np.exp(att - np.max(att, axis=-1, keepdims=True))
    att /= np.sum(att, axis=-1, keepdims=True)
    return (att @ v).reshape(n_heads * head_size).astype(np.float32)


def test_sparse_attention_matches_dense_when_all_blocks_selected():
    rng = np.random.default_rng(7)
    n_heads, n_kv_heads, head_size, seq_len = 8, 2, 32, 24
    pos = 21
    q = rng.standard_normal((n_heads, head_size)).astype(np.float32)
    keys = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
    values = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
    k_idx = rng.standard_normal((seq_len, 16)).astype(np.float32)
    q_idx = rng.standard_normal((4, 16)).astype(np.float32)

    k_blocks = aggregate_key_blocks(k_idx, pos, block_size=4)
    assert k_blocks.shape == (6, 16)
    selected = select_sparse_blocks(q_idx, k_blocks, top_blocks=16)
    assert np.array_equal(selected, np.arange(6))

    out_sparse = sparse_attention(q, keys, values, selected, pos, block_size=4)
    out_dense = _dense_attention(q, keys, values, pos)
    assert np.allclose(out_sparse, out_dense, atol=1e-5)


def test_sparse_attention_ignores_unselected_blocks():
    rng = np.random.default_rng(99)
    n_heads, n_kv_heads, head_size, seq_len = 8, 2, 32, 32
    pos = 31
    q = rng.standard_normal((n_heads, head_size)).astype(np.float32)
    keys = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
    values = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
    k_idx = rng.standard_normal((seq_len, 16)).astype(np.float32)
    q_idx = rng.standard_normal((4, 16)).astype(np.float32)

    k_blocks = aggregate_key_blocks(k_idx, pos, block_size=4)
    selected = select_sparse_blocks(q_idx, k_blocks, top_blocks=3)
    assert len(selected) == 3
    assert 7 in selected  # latest block always retained

    out1 = sparse_attention(q, keys, values, selected, pos, block_size=4)
    keys2, values2 = keys.copy(), values.copy()
    selected_set = set(int(b) for b in selected)
    for b in range(8):
        if b not in selected_set:
            keys2[:, b * 4 : (b + 1) * 4, :] = 999.0
            values2[:, b * 4 : (b + 1) * 4, :] = -999.0
    out2 = sparse_attention(q, keys2, values2, selected, pos, block_size=4)
    assert np.allclose(out1, out2, atol=1e-6)


def test_sparse_attn_edge_cases():
    """Guard invalid top_blocks and empty causal block selection cleanly."""
    import pytest
    k_blocks = np.zeros((4, 8), dtype=np.float32)
    q_idx = np.zeros((2, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        select_sparse_blocks(q_idx, k_blocks, top_blocks=0)
    q = np.ones((2, 8), dtype=np.float32)
    keys = np.ones((2, 16, 8), dtype=np.float32)
    values = np.ones((2, 16, 8), dtype=np.float32)
    out = sparse_attention(q, keys, values, np.array([], dtype=np.int64), pos=5, block_size=4)
    assert out.shape == (16,)
    assert np.all(out == 0.0)
