"""T1595: Unit tests for GGUF tokenizer.ggml.scores / token_type missing-default handling."""

from __future__ import annotations

from typing import Any

import pytest
from convert.gguf_tokenizer import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    gguf_tokenizer,
    sentencepiece_bpe,
)


def _bytebpe_base() -> dict[str, Any]:
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "gpt2",
        "tokenizer.ggml.tokens": ["<s>", "a", "b", "ab", "c"],
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 0,
    }


def _sp_base() -> dict[str, Any]:
    return {
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>", "\u2581a", "\u2581b", "\u2581ab"],
        "tokenizer.ggml.scores": [0.0, -1.0, -2.0, -3.0, -4.0, -5.0],
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
    }


class TestByteBpeDefaults:
    def test_missing_scores_only_matches_explicit_zero_scores(self) -> None:
        base = _bytebpe_base()
        explicit_kinds = [CONTROL, NORMAL, NORMAL, NORMAL, NORMAL]
        without_scores = {**base, "tokenizer.ggml.token_type": explicit_kinds}
        with_none_scores = {**without_scores, "tokenizer.ggml.scores": None}
        with_empty_scores = {**without_scores, "tokenizer.ggml.scores": []}
        with_explicit_scores = {**without_scores, "tokenizer.ggml.scores": [0.0] * 5}

        expected = gguf_tokenizer(with_explicit_scores, 5)
        assert gguf_tokenizer(without_scores, 5) == expected
        assert gguf_tokenizer(with_none_scores, 5) == expected
        assert gguf_tokenizer(with_empty_scores, 5) == expected

    def test_missing_token_type_only_matches_explicit_normal_types(self) -> None:
        base = _bytebpe_base()
        explicit_scores = [0.0] * 5
        without_kinds = {**base, "tokenizer.ggml.scores": explicit_scores}
        with_none_kinds = {**without_kinds, "tokenizer.ggml.token_type": None}
        with_empty_kinds = {**without_kinds, "tokenizer.ggml.token_type": []}
        with_explicit_normal = {**without_kinds, "tokenizer.ggml.token_type": [NORMAL] * 5}

        expected = gguf_tokenizer(with_explicit_normal, 5)
        assert gguf_tokenizer(without_kinds, 5) == expected
        assert gguf_tokenizer(with_none_kinds, 5) == expected
        assert gguf_tokenizer(with_empty_kinds, 5) == expected
        # No controls or user-defined tokens when all default to NORMAL
        assert expected[3] == []
        assert expected[4] == []

    def test_both_scores_and_token_type_missing_matches_explicit_defaults(self) -> None:
        base = _bytebpe_base()
        explicit = {
            **base,
            "tokenizer.ggml.scores": [0.0] * 5,
            "tokenizer.ggml.token_type": [NORMAL] * 5,
        }
        assert gguf_tokenizer(base, 5) == gguf_tokenizer(explicit, 5)
        assert gguf_tokenizer({**base, "tokenizer.ggml.scores": None, "tokenizer.ggml.token_type": None}, 5) == gguf_tokenizer(explicit, 5)
        assert gguf_tokenizer({**base, "tokenizer.ggml.scores": [], "tokenizer.ggml.token_type": []}, 5) == gguf_tokenizer(explicit, 5)

    def test_mismatched_non_empty_lengths_raise_value_error(self) -> None:
        base = _bytebpe_base()
        with pytest.raises(ValueError, match=r"token_type length \(2\) does not match tokens \(5\)"):
            gguf_tokenizer({**base, "tokenizer.ggml.token_type": [CONTROL, NORMAL]}, 5)
        with pytest.raises(ValueError, match=r"token_type length \(6\) does not match tokens \(5\)"):
            gguf_tokenizer({**base, "tokenizer.ggml.token_type": [NORMAL] * 6}, 5)
        with pytest.raises(ValueError, match=r"scores length \(3\) does not match tokens \(5\)"):
            gguf_tokenizer({**base, "tokenizer.ggml.scores": [0.0, -1.0, -2.0]}, 5)


class TestSentencePieceDefaults:
    def test_missing_token_type_defaults_to_normal_and_matches_explicit(self) -> None:
        without_kinds = _sp_base()
        with_empty_kinds = {**without_kinds, "tokenizer.ggml.token_type": []}
        with_explicit_normal = {**without_kinds, "tokenizer.ggml.token_type": [NORMAL] * 6}

        assert sentencepiece_bpe(without_kinds) is True
        assert sentencepiece_bpe(with_empty_kinds) is True
        expected = gguf_tokenizer(with_explicit_normal, 6)
        assert gguf_tokenizer(without_kinds, 6) == expected
        assert gguf_tokenizer(with_empty_kinds, 6) == expected

    def test_missing_scores_refuses_cleanly_without_crashing(self) -> None:
        base = _sp_base()
        base.pop("tokenizer.ggml.scores")
        with_kinds = {**base, "tokenizer.ggml.token_type": [UNKNOWN, CONTROL, CONTROL, NORMAL, NORMAL, NORMAL]}
        for meta in (
            with_kinds,
            {**with_kinds, "tokenizer.ggml.scores": None},
            {**with_kinds, "tokenizer.ggml.scores": []},
            base,  # both scores and token_type missing
        ):
            assert sentencepiece_bpe(meta) is False
            with pytest.raises(ValueError, match="vocabulary"):
                gguf_tokenizer(meta, 6)

    def test_mismatched_non_empty_lengths_raise_value_error(self) -> None:
        base = _sp_base()
        with pytest.raises(ValueError, match=r"token_type length \(2\) does not match tokens \(6\)"):
            gguf_tokenizer({**base, "tokenizer.ggml.token_type": [UNKNOWN, CONTROL]}, 6)
        with pytest.raises(ValueError, match=r"scores length \(2\) does not match tokens \(6\)"):
            gguf_tokenizer({**base, "tokenizer.ggml.scores": [0.0, -1.0]}, 6)
