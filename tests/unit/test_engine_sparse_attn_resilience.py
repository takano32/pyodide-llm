"""T1670: Resilience, boundary, and malformed-input unit tests for engine/sparse_attn.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from engine import sparse_attn as sa_mod
from engine.sparse_attn import (
    MAX_BLOCK_SIZE,
    aggregate_key_blocks,
    select_sparse_blocks,
    sparse_attention,
)


class TestAggregateKeyBlocks:
    def test_single_token_and_partial_last_block(self) -> None:
        k = np.arange(20, dtype=np.float32).reshape(5, 4)
        b0 = aggregate_key_blocks(k, pos=0, block_size=4)
        assert b0.shape == (1, 4) and b0.dtype == np.float32
        assert np.allclose(b0[0], k[0])

        # pos=4 -> 5 tokens, block_size=4 -> 2 blocks (4 tokens + 1 token)
        b_all = aggregate_key_blocks(k, pos=4, block_size=4)
        assert b_all.shape == (2, 4)
        assert np.allclose(b_all[0], k[:4].mean(axis=0))
        assert np.allclose(b_all[1], k[4])

        # Non-finite values strictly past pos are ignored
        k_tail_nan = k.copy()
        k_tail_nan[3:, :] = np.nan
        b_safe = aggregate_key_blocks(k_tail_nan, pos=2, block_size=2)
        assert b_safe.shape == (2, 4) and np.all(np.isfinite(b_safe))

    @pytest.mark.parametrize("bad_pos", [-1, 5, 100, True, False, "0", 1.5])
    def test_rejects_invalid_pos(self, bad_pos: Any) -> None:
        k = np.ones((5, 4), dtype=np.float32)
        with pytest.raises((TypeError, ValueError)):
            aggregate_key_blocks(k, pos=bad_pos, block_size=4)

    @pytest.mark.parametrize("bad_bs", [0, -4, MAX_BLOCK_SIZE + 1, True, "4"])
    def test_rejects_invalid_block_size(self, bad_bs: Any) -> None:
        k = np.ones((5, 4), dtype=np.float32)
        with pytest.raises((TypeError, ValueError)):
            aggregate_key_blocks(k, pos=2, block_size=bad_bs)

    def test_rejects_empty_wrong_rank_and_non_finite_active_keys(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            aggregate_key_blocks(np.zeros((0, 4), dtype=np.float32), pos=0)
        with pytest.raises(ValueError, match="must be 2D"):
            aggregate_key_blocks(np.ones((4,), dtype=np.float32), pos=0)
        with pytest.raises(TypeError, match="numeric array"):
            aggregate_key_blocks(None, pos=0)  # type: ignore[arg-type]

        k_nan = np.ones((4, 4), dtype=np.float32)
        k_nan[1, 2] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            aggregate_key_blocks(k_nan, pos=2, block_size=2)


class TestSelectSparseBlocks:
    def test_top_blocks_one_always_picks_latest_and_deterministic_ties(self) -> None:
        q = np.ones((2, 8), dtype=np.float32)
        k = np.ones((6, 8), dtype=np.float32)
        sel1 = select_sparse_blocks(q, k, top_blocks=1)
        assert np.array_equal(sel1, np.array([5], dtype=np.int64))

        # All equal scores -> stable sort deterministically picks [0, 1, 5]
        sel3 = select_sparse_blocks(q, k, top_blocks=3)
        assert np.array_equal(sel3, np.array([0, 1, 5], dtype=np.int64))

    def test_rejects_invalid_top_blocks_dims_and_non_finite_even_on_early_return(self) -> None:
        q = np.ones((2, 8), dtype=np.float32)
        k = np.ones((4, 8), dtype=np.float32)

        with pytest.raises(ValueError, match="top_blocks"):
            select_sparse_blocks(q, k, top_blocks=0)
        with pytest.raises(TypeError, match="top_blocks"):
            select_sparse_blocks(q, k, top_blocks=True)  # type: ignore[arg-type]

        # Must still validate index_dim mismatch and NaN even when num_blocks <= top_blocks
        with pytest.raises(ValueError, match="index_dim mismatch"):
            select_sparse_blocks(np.ones((2, 6), dtype=np.float32), k, top_blocks=16)

        q_nan = q.copy()
        q_nan[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            select_sparse_blocks(q_nan, k, top_blocks=16)

        k_inf = k.copy()
        k_inf[0, 0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            select_sparse_blocks(q, k_inf, top_blocks=16)

    def test_rejects_score_overflow(self) -> None:
        q = np.full((2, 4), 1e25, dtype=np.float32)
        k = np.full((6, 4), 1e25, dtype=np.float32)
        with pytest.raises(ValueError, match="overflowed"):
            select_sparse_blocks(q, k, top_blocks=2)


class TestSparseAttentionResilience:
    def test_rejects_negative_and_malformed_selected_blocks(self) -> None:
        q = np.ones((4, 8), dtype=np.float32)
        keys = np.ones((2, 16, 8), dtype=np.float32)
        values = np.ones((2, 16, 8), dtype=np.float32)

        # Negative block index must NOT wrap around to negative token indices
        with pytest.raises(ValueError, match="non-negative"):
            sparse_attention(q, keys, values, np.array([-1, 0], dtype=np.int64), pos=7, block_size=4)
        with pytest.raises(TypeError, match="integer dtype"):
            sparse_attention(q, keys, values, np.array([0.0, 1.0], dtype=np.float32), pos=7, block_size=4)
        with pytest.raises(ValueError, match="must be 1D"):
            sparse_attention(q, keys, values, np.array([[0]], dtype=np.int64), pos=7, block_size=4)

        # Out-of-range future block > pos simply contributes no causal tokens -> zeros
        out_future = sparse_attention(q, keys, values, np.array([10], dtype=np.int64), pos=3, block_size=4)
        assert out_future.shape == (32,) and np.all(out_future == 0.0)

    def test_rejects_shape_gqa_pos_and_block_size_violations(self) -> None:
        q = np.ones((4, 8), dtype=np.float32)
        keys = np.ones((2, 16, 8), dtype=np.float32)
        values = np.ones((2, 16, 8), dtype=np.float32)
        sel = np.array([0], dtype=np.int64)

        with pytest.raises(ValueError, match="keys shape"):
            sparse_attention(q, keys, np.ones((2, 12, 8), dtype=np.float32), sel, pos=3)
        with pytest.raises(ValueError, match="head_size mismatch"):
            sparse_attention(np.ones((4, 6), dtype=np.float32), keys, values, sel, pos=3)
        with pytest.raises(ValueError, match="divisible by n_kv_heads"):
            sparse_attention(np.ones((5, 8), dtype=np.float32), keys, values, sel, pos=3)
        with pytest.raises(ValueError, match="pos must be"):
            sparse_attention(q, keys, values, sel, pos=-1)
        with pytest.raises(ValueError, match="pos must be"):
            sparse_attention(q, keys, values, sel, pos=16)
        with pytest.raises(ValueError, match="block_size"):
            sparse_attention(q, keys, values, sel, pos=3, block_size=0)

    def test_nan_in_selected_vs_unselected_kv_and_exports(self) -> None:
        q = np.ones((2, 4), dtype=np.float32)
        keys = np.ones((1, 8, 4), dtype=np.float32)
        values = np.ones((1, 8, 4), dtype=np.float32)

        # NaN in unselected block 1 is safely ignored when only block 0 is selected
        keys[:, 4:, :] = np.nan
        values[:, 4:, :] = np.nan
        out = sparse_attention(q, keys, values, np.array([0], dtype=np.int64), pos=7, block_size=4)
        assert out.shape == (8,) and np.all(np.isfinite(out))

        # NaN in selected block 0 raises ValueError
        keys[:, 0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            sparse_attention(q, keys, values, np.array([0], dtype=np.int64), pos=7, block_size=4)

        for name in sa_mod.__all__:
            assert hasattr(sa_mod, name)
