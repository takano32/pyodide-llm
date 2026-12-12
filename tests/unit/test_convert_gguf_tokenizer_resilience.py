"""T1535: Resilience, boundary-value, and malformed-input tests for convert.gguf_tokenizer."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.gguf_tokenizer import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    gguf_bytebpe,
    gguf_sentencepiece,
    gguf_tokenizer,
    sentencepiece_bpe,
)


def _valid_bytebpe_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "gpt2",
        "tokenizer.ggml.tokens": ["<s>", "a", "b", "ab", "<pad>"],
        "tokenizer.ggml.token_type": [CONTROL, NORMAL, NORMAL, NORMAL, UNUSED],
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 0,
    }
    meta.update(overrides)
    return meta


def _valid_sp_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>", "\u2581a", "\u2581b", "\u2581ab"],
        "tokenizer.ggml.token_type": [UNKNOWN, CONTROL, CONTROL, NORMAL, NORMAL, NORMAL],
        "tokenizer.ggml.scores": [0.0, 0.0, 0.0, -1.0, -2.0, -3.0],
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
    }
    meta.update(overrides)
    return meta


class TestGgufTokenizerMalformedInputs:
    @pytest.mark.parametrize("bad_meta", [None, [], "bad", 42, True])
    def test_non_mapping_metadata_rejected(self, bad_meta: Any) -> None:
        with pytest.raises(ValueError, match="mapping"):
            gguf_tokenizer(bad_meta, 5)
        with pytest.raises(ValueError, match="mapping"):
            gguf_bytebpe(bad_meta, ["a"], lambda _i: NORMAL)

    @pytest.mark.parametrize("bad_vocab", [0, -1, -100, True, False, 5.5, "5", None])
    def test_invalid_vocab_size_rejected(self, bad_vocab: Any) -> None:
        with pytest.raises(ValueError, match="vocab_size"):
            gguf_tokenizer(_valid_bytebpe_meta(), bad_vocab)

    @pytest.mark.parametrize("bad_model", [None, 123, ["gpt2"], {"m": "gpt2"}, "unigram"])
    def test_invalid_or_unhashable_model_rejected(self, bad_model: Any) -> None:
        with pytest.raises(ValueError, match="vocabulary"):
            gguf_tokenizer(_valid_bytebpe_meta(**{"tokenizer.ggml.model": bad_model}), 5)

    @pytest.mark.parametrize("bad_tokens", [None, "abc", 123, {"a": 1}, ["ok", 42], ["ok", None]])
    def test_malformed_tokens_rejected(self, bad_tokens: Any) -> None:
        with pytest.raises(ValueError, match="tokens"):
            gguf_tokenizer(_valid_bytebpe_meta(**{"tokenizer.ggml.tokens": bad_tokens}), 5)

    @pytest.mark.parametrize("bad_kinds", ["123", 123, {"0": 1}, [NORMAL, True], [NORMAL, "1"], [NORMAL, 1.5]])
    def test_malformed_token_type_rejected(self, bad_kinds: Any) -> None:
        with pytest.raises(ValueError, match="token_type"):
            gguf_tokenizer(_valid_bytebpe_meta(**{"tokenizer.ggml.token_type": bad_kinds}), 5)

    def test_negative_and_bool_special_token_ids_do_not_index_tokens(self) -> None:
        meta = _valid_bytebpe_meta(
            **{
                "tokenizer.ggml.bos_token_id": -1,
                "tokenizer.ggml.eos_token_id": True,
            }
        )
        _blob, _opts, cfg, _controls, _added = gguf_tokenizer(meta, 5)
        assert cfg["bos_token"] == ""
        assert cfg["eos_token"] == ""

    @pytest.mark.parametrize("bad_tpl", [123, ["tpl"], {"a": 1}, True])
    def test_non_string_chat_template_rejected(self, bad_tpl: Any) -> None:
        meta = _valid_bytebpe_meta(**{"tokenizer.chat_template": bad_tpl})
        with pytest.raises(ValueError, match="chat_template"):
            gguf_tokenizer(meta, 5)

    def test_readonly_mapping_and_none_token_type_supported(self) -> None:
        meta = MappingProxyType(_valid_bytebpe_meta(**{"tokenizer.ggml.token_type": None}))
        blob, opts, cfg, controls, added = gguf_tokenizer(meta, 5)
        assert isinstance(blob, bytes) and len(blob) > 0
        assert opts["tokenizer_kind"] == "bytebpe"
        assert cfg["bos_token"] == "<s>"
        assert controls == []
        assert added == []


class TestGgufByteBpeResilience:
    @pytest.mark.parametrize("bad_pre", [None, 123, ["gpt2"], {"pre": "gpt2"}, "unknown-pre"])
    def test_invalid_or_unhashable_pretokenizer_rejected(self, bad_pre: Any) -> None:
        with pytest.raises(ValueError, match="splits text"):
            gguf_bytebpe(_valid_bytebpe_meta(**{"tokenizer.ggml.pre": bad_pre}), ["a"], lambda _i: NORMAL)

    @pytest.mark.parametrize("bad_merges", ["a b", 123, {"a": "b"}])
    def test_non_sequence_merges_rejected(self, bad_merges: Any) -> None:
        with pytest.raises(ValueError, match="merges"):
            gguf_bytebpe(_valid_bytebpe_meta(**{"tokenizer.ggml.merges": bad_merges}), ["a", "b"], lambda _i: NORMAL)

    @pytest.mark.parametrize("bad_entry", [123, None, "", "ab", "a b c", " a", "a "])
    def test_malformed_merge_entry_rejected(self, bad_entry: Any) -> None:
        meta = _valid_bytebpe_meta(**{"tokenizer.ggml.merges": [bad_entry]})
        with pytest.raises(ValueError, match="merge entry"):
            gguf_bytebpe(meta, ["a", "b", "ab"], lambda _i: NORMAL)

    def test_non_callable_kind_rejected(self) -> None:
        with pytest.raises(ValueError, match="callable"):
            gguf_bytebpe(_valid_bytebpe_meta(), ["a"], "not-callable")  # type: ignore[arg-type]


class TestSentencePieceResilience:
    @pytest.mark.parametrize("bad_meta", [None, [], "bad", 42])
    def test_sentencepiece_bpe_non_mapping_returns_false(self, bad_meta: Any) -> None:
        assert sentencepiece_bpe(bad_meta) is False

    @pytest.mark.parametrize("field", ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.scores"])
    @pytest.mark.parametrize("bad_val", [None, "123456", 6, {"a": 1}])
    def test_sentencepiece_bpe_non_sequence_fields_return_false(self, field: str, bad_val: Any) -> None:
        assert sentencepiece_bpe(_valid_sp_meta(**{field: bad_val})) is False

    @pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, True, False, "1.0", None, [1.0]])
    def test_sentencepiece_bpe_rejects_corrupted_normal_scores(self, bad_score: Any) -> None:
        meta = _valid_sp_meta(**{"tokenizer.ggml.scores": [0.0, 0.0, 0.0, bad_score, -2.0, -3.0]})
        assert sentencepiece_bpe(meta) is False

    def test_sentencepiece_bpe_does_not_treat_bool_kind_as_normal(self) -> None:
        meta = _valid_sp_meta(**{"tokenizer.ggml.token_type": [UNKNOWN, CONTROL, CONTROL, True, True, True]})
        assert sentencepiece_bpe(meta) is False

    @pytest.mark.parametrize("bad_ctrl_score", [math.nan, math.inf, True, "0.0", None])
    def test_gguf_sentencepiece_rejects_non_finite_special_token_score(self, bad_ctrl_score: Any) -> None:
        meta = _valid_sp_meta(**{"tokenizer.ggml.scores": [bad_ctrl_score, 0.0, 0.0, -1.0, -2.0, -3.0]})
        with pytest.raises(ValueError, match="finite number"):
            gguf_sentencepiece(meta, meta["tokenizer.ggml.tokens"], lambda i: meta["tokenizer.ggml.token_type"][i])

    def test_gguf_sentencepiece_happy_path_and_controls(self) -> None:
        meta = _valid_sp_meta(
            **{
                "tokenizer.ggml.token_type": [UNKNOWN, CONTROL, USER_DEFINED, NORMAL, NORMAL, NORMAL],
                "tokenizer.ggml.remove_extra_whitespaces": True,
            }
        )
        blob, opts, cfg, controls, added = gguf_tokenizer(meta, 6)
        assert isinstance(blob, bytes) and len(blob) > 0
        assert opts == {"tokenizer_kind": "bpe", "collapse": True, "unknown": 0}
        assert cfg["bos_token"] == "<s>"
        assert cfg["eos_token"] == "</s>"
        assert controls == ["<s>"]
        assert added == []
