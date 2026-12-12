"""T1618: Unit test coverage, error guards, NaN/Inf rejection, and memory boundary tests for engine.embeddings."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.embeddings import (
    MAX_EMBEDDING_DIM,
    MAX_HASH_TEXT_CHARS,
    MAX_TOKEN_IDS,
    cosine_similarity,
    extract_embedding,
    extract_model_embedding,
    hash_embed,
    l2_normalize,
    mean_pool,
)


class _TableModel:
    def __init__(self, table: Any) -> None:
        self.embed_tokens = table


class _EncodeHiddenModel:
    def __init__(self, hidden: np.ndarray) -> None:
        self._hidden = hidden

    def encode_hidden(self, _ids: list[int]) -> np.ndarray:
        return self._hidden


class _HiddenStatesModel:
    def __init__(self, hidden: np.ndarray) -> None:
        self._hidden = hidden

    def hidden_states(self, _ids: list[int]) -> np.ndarray:
        return self._hidden


class TestL2NormalizeResilience:
    def test_handles_empty_zero_and_huge_float32_without_overflow(self) -> None:
        assert l2_normalize(np.zeros((0,), dtype=np.float32)).shape == (0,)
        assert l2_normalize(np.zeros((0, 4), dtype=np.float32)).shape == (0, 4)
        assert l2_normalize(np.zeros((2, 0), dtype=np.float32)).shape == (2, 0)

        # 1e30 would overflow float32 squared norm (1e60 > FLT_MAX), float64 norm prevents NaN
        huge = np.array([3e30, 4e30], dtype=np.float32)
        normed = l2_normalize(huge)
        np.testing.assert_allclose(normed, [0.6, 0.8], atol=1e-6)

        batch = np.array([[0.0, 0.0], [3e30, 4e30]], dtype=np.float32)
        out = l2_normalize(batch)
        np.testing.assert_allclose(out[0], [0.0, 0.0])
        np.testing.assert_allclose(out[1], [0.6, 0.8], atol=1e-6)

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_vectors(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            l2_normalize(np.array([1.0, bad_val], dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            l2_normalize(np.array([[1.0, 2.0], [bad_val, 0.0]], dtype=np.float32))

    @pytest.mark.parametrize("bad_eps", [-1e-6, math.nan, math.inf, True, "1e-6"])
    def test_rejects_invalid_eps_and_rank(self, bad_eps: Any) -> None:
        with pytest.raises(ValueError, match="eps"):
            l2_normalize(np.ones((4,), dtype=np.float32), eps=bad_eps)
        with pytest.raises(ValueError, match="1D or 2D"):
            l2_normalize(np.ones((2, 2, 2), dtype=np.float32))


class TestMeanPoolResilience:
    def test_empty_sequences_and_all_zero_masks(self) -> None:
        assert np.all(mean_pool(np.zeros((0, 8), dtype=np.float32)) == 0.0)
        assert mean_pool(np.zeros((0, 8), dtype=np.float32)).shape == (8,)
        assert mean_pool(np.zeros((2, 0, 8), dtype=np.float32)).shape == (2, 8)

        hs2 = np.ones((3, 4), dtype=np.float32)
        assert np.all(mean_pool(hs2, attention_mask=np.zeros((3,), dtype=np.float32)) == 0.0)

        hs3 = np.ones((2, 3, 4), dtype=np.float32)
        pooled3 = mean_pool(hs3, attention_mask=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32))
        np.testing.assert_allclose(pooled3[0], np.ones(4, dtype=np.float32))
        np.testing.assert_allclose(pooled3[1], np.zeros(4, dtype=np.float32))

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_hidden_states_and_masks(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            mean_pool(np.array([[1.0, bad_val]], dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            mean_pool(np.ones((2, 4), dtype=np.float32), attention_mask=np.array([1.0, bad_val], dtype=np.float32))

    def test_rejects_negative_mask_and_bad_shapes(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            mean_pool(np.ones((2, 4), dtype=np.float32), attention_mask=np.array([1.0, -0.5], dtype=np.float32))
        with pytest.raises(ValueError, match="length"):
            mean_pool(np.ones((3, 4), dtype=np.float32), attention_mask=np.ones((2,), dtype=np.float32))
        with pytest.raises(ValueError, match="2D or 3D"):
            mean_pool(np.ones((4,), dtype=np.float32))
        with pytest.raises(ValueError, match="attention_mask"):
            mean_pool(np.ones((2, 3, 4), dtype=np.float32), attention_mask=np.ones((2, 2), dtype=np.float32))


class TestExtractModelEmbeddingResilience:
    def test_rejects_negative_and_out_of_bounds_token_ids(self) -> None:
        model = _TableModel(np.arange(16, dtype=np.float32).reshape(4, 4))
        with pytest.raises(ValueError, match="Negative token ID"):
            extract_model_embedding(model, [-1])
        with pytest.raises(ValueError, match="Negative token ID"):
            extract_model_embedding(model, np.array([0, -2], dtype=np.int64))
        with pytest.raises(ValueError, match="out of bounds"):
            extract_model_embedding(model, [0, 4])
        with pytest.raises(ValueError, match="out of bounds"):
            extract_model_embedding(model, [999])

    @pytest.mark.parametrize("bad_ids", ["123", b"12", [True], [1.5], np.array([[0, 1]]), np.array([1.0, 2.0])])
    def test_rejects_malformed_token_id_types(self, bad_ids: Any) -> None:
        model = _TableModel(np.ones((4, 4), dtype=np.float32))
        with pytest.raises((TypeError, ValueError)):
            extract_model_embedding(model, bad_ids)

    def test_rejects_malformed_or_empty_weight_tables_and_bad_model(self) -> None:
        for bad_table in (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((4, 0), dtype=np.float32),
            np.ones((4,), dtype=np.float32),
            np.ones((2, 2, 2), dtype=np.float32),
        ):
            with pytest.raises(ValueError, match="non-empty 2D"):
                extract_model_embedding(_TableModel(bad_table), [])

        # NaN in looked-up row rejected
        nan_table = np.ones((4, 4), dtype=np.float32)
        nan_table[2, 1] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            extract_model_embedding(_TableModel(nan_table), [2])

        with pytest.raises(TypeError, match="encode_hidden"):
            extract_model_embedding(object(), [0])

    def test_memory_boundary_max_token_ids_enforced(self) -> None:
        model = _TableModel(np.ones((2, 4), dtype=np.float32))
        oversized = np.zeros((MAX_TOKEN_IDS + 1,), dtype=np.int32)
        with pytest.raises(ValueError, match="MAX_TOKEN_IDS"):
            extract_model_embedding(model, oversized)

    def test_valid_paths_for_all_model_interfaces(self) -> None:
        hidden = np.array([[3.0, 4.0], [3.0, 4.0]], dtype=np.float32)
        np.testing.assert_allclose(extract_model_embedding(_EncodeHiddenModel(hidden), [0, 1]), [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(extract_model_embedding(_HiddenStatesModel(hidden), [0, 1]), [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(
            extract_embedding(hidden, normalize=False), [3.0, 4.0], atol=1e-6
        )
        # Empty token_ids on valid table returns zero vector of embedding dim
        zero = extract_model_embedding(_TableModel(np.ones((4, 8), dtype=np.float32)), [])
        assert zero.shape == (8,) and np.all(zero == 0.0)


class TestHashEmbedAndCosineResilience:
    def test_hash_embed_boundaries_and_determinism(self) -> None:
        assert np.all(hash_embed("   ", dim=16) == 0.0)
        v1 = hash_embed("日本語とPythonのテスト", dim=64)
        v2 = hash_embed("日本語とPythonのテスト", dim=64)
        np.testing.assert_array_equal(v1, v2)
        assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5

        with pytest.raises(TypeError, match="str"):
            hash_embed(123)  # type: ignore[arg-type]
        for bad_dim in (0, -16, True, False, MAX_EMBEDDING_DIM + 1):
            with pytest.raises(ValueError):
                hash_embed("hello", dim=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="MAX_HASH_TEXT_CHARS"):
            hash_embed("a" * (MAX_HASH_TEXT_CHARS + 1), dim=16)

    def test_cosine_similarity_boundaries_and_dim_mismatch(self) -> None:
        q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        empty_m = np.zeros((0, 3), dtype=np.float32)
        assert cosine_similarity(q, empty_m).shape == (0,)

        with pytest.raises(ValueError, match="1D query"):
            cosine_similarity(np.ones((1, 3), dtype=np.float32), np.ones((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="2D matrix"):
            cosine_similarity(q, np.ones((3,), dtype=np.float32))
        with pytest.raises(ValueError, match="Query dim"):
            cosine_similarity(q, np.ones((2, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            cosine_similarity(np.array([1.0, np.nan, 0.0], dtype=np.float32), np.ones((2, 3), dtype=np.float32))
