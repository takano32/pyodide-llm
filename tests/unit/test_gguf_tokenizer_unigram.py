"""T3094: Unit tests for Unigram SentencePiece GGUF vocabulary reading (t5 / ugm)."""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.gguf_tokenizer import (
    BYTE,
    CONTROL,
    NORMAL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    gguf_tokenizer,
    gguf_unigram,
)
from convert.tokenizer import UNMATCHABLE
from engine.tokenizer import Tokenizer


def _decode_all(tok: Tokenizer, ids: list[int]) -> str:
    prev = 3  # BOS
    out: list[bytes] = []
    for token in ids:
        out.append(tok.decode(prev, token))
        prev = token
    return b"".join(out).decode().lstrip(" ")


def _unpack_rows(blob: bytes, vocab_size: int) -> list[tuple[bytes, float]]:
    rows: list[tuple[bytes, float]] = []
    at = 4
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fi", blob, at)
        rows.append((blob[at + 8 : at + 8 + length], score))
        at += 8 + length
    return rows


def _unigram_meta(model: str = "ugm", **overrides: Any) -> dict[str, Any]:
    tokens = [
        "<pad>",
        "</s>",
        "<unk>",
        "<s>",
        "\u2581hello",
        "\u2581world",
        "\u2581",
        "h",
        "e",
        "l",
        "o",
        "w",
        "r",
        "d",
        "\u2581こんにちは",
        "<extra_id_0>",
        "<unused0>",
    ]
    scores = [
        0.0,
        0.0,
        0.0,
        0.0,
        -1.25,
        -1.5,
        -2.75,
        -5.1,
        -5.2,
        -5.3,
        -5.4,
        -5.5,
        -5.6,
        -5.7,
        -1.1,
        -0.5,
        0.0,
    ]
    kinds = [
        CONTROL,
        CONTROL,
        UNKNOWN,
        CONTROL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        NORMAL,
        USER_DEFINED,
        UNUSED,
    ]
    meta: dict[str, Any] = {
        "tokenizer.ggml.model": model,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.scores": scores,
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.bos_token_id": 3,
        "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.ggml.unknown_token_id": 2,
        "tokenizer.ggml.padding_token_id": 0,
    }
    meta.update(overrides)
    return meta


class TestGgufUnigramConversion:
    @pytest.mark.parametrize("model", ["t5", "ugm"])
    def test_converts_logprob_scores_token_types_and_specials(self, model: str) -> None:
        meta = _unigram_meta(model=model)
        tokens = meta["tokenizer.ggml.tokens"]
        blob, options, config, controls, added = gguf_tokenizer(meta, len(tokens))

        assert options == {"tokenizer_kind": "unigram", "unknown": 2}
        assert config == {
            "chat_template": None,
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
        }
        assert controls == ["<pad>", "</s>", "<s>"]
        assert added == []

        rows = _unpack_rows(blob, len(tokens))
        assert rows[0] == (b"<pad>", UNMATCHABLE)
        assert rows[1] == (b"</s>", UNMATCHABLE)
        assert rows[2] == (b"<unk>", UNMATCHABLE)
        assert rows[3] == (b"<s>", UNMATCHABLE)
        assert rows[4] == (b" hello", pytest.approx(-1.25))
        assert rows[5] == (b" world", pytest.approx(-1.5))
        assert rows[14] == (" こんにちは".encode(), pytest.approx(-1.1))
        assert rows[15] == (b"<extra_id_0>", pytest.approx(-0.5))
        assert rows[16] == (b"<unused0>", UNMATCHABLE)

    def test_encode_decode_round_trip(self) -> None:
        meta = _unigram_meta(model="ugm")
        vocab_size = len(meta["tokenizer.ggml.tokens"])
        blob, options, _config, _controls, _added = gguf_tokenizer(meta, vocab_size)

        tok = Tokenizer(blob, vocab_size, kind=options["tokenizer_kind"], unknown=options["unknown"])
        ids = tok.encode("hello world")
        assert ids == [4, 5]
        assert _decode_all(tok, ids) == "hello world"

        jp_ids = tok.encode("こんにちは")
        assert jp_ids == [14]
        assert _decode_all(tok, jp_ids) == "こんにちは"

        # User-defined piece is matchable
        assert tok.encode("hello <extra_id_0> world") == [4, 6, 15, 5]

    def test_sentencepiece_options_and_byte_fallback_suppresses_unknown(self) -> None:
        meta = _unigram_meta(
            model="t5",
            **{
                "tokenizer.ggml.add_space_prefix": False,
                "tokenizer.ggml.remove_extra_whitespaces": True,
                "tokenizer.ggml.pre": "t5",
            },
        )
        blob, options, _config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options == {
            "tokenizer_kind": "unigram",
            "collapse": True,
            "unknown": 2,
            "prefixed": "never",
        }
        tok = Tokenizer(
            blob,
            len(meta["tokenizer.ggml.tokens"]),
            kind=options["tokenizer_kind"],
            collapse=options["collapse"],
            unknown=options["unknown"],
            prefixed=options["prefixed"],
        )
        assert tok.encode("hello") == [7, 8, 9, 9, 10]
        assert _decode_all(tok, [7, 8, 9, 9, 10]) == "hello"

        # When BYTE pieces are present, unknown option is omitted (byte fallback takes precedence)
        byte_meta = _unigram_meta(model="ugm")
        byte_meta["tokenizer.ggml.tokens"].append("<0x41>")
        byte_meta["tokenizer.ggml.scores"].append(-10.0)
        byte_meta["tokenizer.ggml.token_type"].append(BYTE)
        blob2, opts2, _cfg2, _ctrls2, _added2 = gguf_tokenizer(byte_meta, len(byte_meta["tokenizer.ggml.tokens"]))
        assert opts2 == {"tokenizer_kind": "unigram"}
        rows = _unpack_rows(blob2, len(byte_meta["tokenizer.ggml.tokens"]))
        assert rows[-1] == (b"<0x41>", UNMATCHABLE)

    @pytest.mark.parametrize("pre", [None, "default", "t5", "ugm", "gemma"])
    def test_optional_pretokenizer_string_accepted(self, pre: Any) -> None:
        meta = _unigram_meta(model="ugm", **{"tokenizer.ggml.pre": pre})
        _blob, options, _config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options["tokenizer_kind"] == "unigram"

    def test_missing_token_type_defaults_to_normal_and_uses_unknown_token_id(self) -> None:
        meta = _unigram_meta(model="t5")
        meta.pop("tokenizer.ggml.token_type")
        _blob, options, config, controls, added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options == {"tokenizer_kind": "unigram", "unknown": 2}
        assert config["unk_token"] == "<unk>"
        assert config["pad_token"] == "<pad>"
        assert controls == []
        assert added == []

    def test_negative_or_out_of_range_special_ids_return_empty_strings(self) -> None:
        meta = _unigram_meta(
            model="t5",
            **{
                "tokenizer.ggml.bos_token_id": -1,
                "tokenizer.ggml.eos_token_id": 999,
                "tokenizer.ggml.unknown_token_id": -1,
                "tokenizer.ggml.padding_token_id": False,
            },
        )
        _blob, options, config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert config["bos_token"] == ""
        assert config["eos_token"] == ""
        assert config["unk_token"] == ""
        assert config["pad_token"] == ""
        # Falls back to UNKNOWN token_type index (2)
        assert options["unknown"] == 2


class TestGgufUnigramValidation:
    def test_missing_or_invalid_scores_rejected(self) -> None:
        meta = _unigram_meta(model="ugm")
        meta.pop("tokenizer.ggml.scores")
        with pytest.raises(ValueError, match="scores"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

        for bad_scores in (None, "bad", 123, {"0": 0.0}):
            with pytest.raises(ValueError, match="scores"):
                gguf_tokenizer(_unigram_meta(model="t5", **{"tokenizer.ggml.scores": bad_scores}), 17)

    @pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, True, "0.0", None])
    def test_non_finite_score_rejected(self, bad_score: Any) -> None:
        meta = _unigram_meta(model="ugm")
        meta["tokenizer.ggml.scores"][4] = bad_score
        with pytest.raises(ValueError, match="finite number"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_mismatched_scores_length_rejected(self) -> None:
        meta = _unigram_meta(model="ugm")
        meta["tokenizer.ggml.scores"] = [0.0, -1.0]
        with pytest.raises(ValueError, match="scores length"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_empty_tokens_rejected(self) -> None:
        meta = {
            "tokenizer.ggml.model": "ugm",
            "tokenizer.ggml.tokens": [],
            "tokenizer.ggml.scores": [],
        }
        with pytest.raises(ValueError, match="must not be empty"):
            gguf_tokenizer(meta, 1)

    @pytest.mark.parametrize("bad_pre", [123, ["t5"], {"pre": "t5"}, True])
    def test_non_string_pretokenizer_rejected(self, bad_pre: Any) -> None:
        meta = _unigram_meta(model="t5", **{"tokenizer.ggml.pre": bad_pre})
        with pytest.raises(ValueError, match=r"tokenizer\.ggml\.pre"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize(
        "field",
        ["tokenizer.ggml.add_space_prefix", "tokenizer.ggml.remove_extra_whitespaces"],
    )
    @pytest.mark.parametrize("bad_val", [1, 0, "true", []])
    def test_non_bool_whitespace_flags_rejected(self, field: str, bad_val: Any) -> None:
        meta = _unigram_meta(model="ugm", **{field: bad_val})
        with pytest.raises(ValueError, match="bool"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("bad_unk", [True, False, "2", 2.5, [2]])
    def test_non_int_unknown_token_id_rejected(self, bad_unk: Any) -> None:
        meta = _unigram_meta(model="ugm", **{"tokenizer.ggml.unknown_token_id": bad_unk})
        with pytest.raises(ValueError, match="unknown_token_id"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_direct_gguf_unigram_guards(self) -> None:
        with pytest.raises(ValueError, match="mapping"):
            gguf_unigram("bad", ["a"], lambda _i: NORMAL)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="callable"):
            gguf_unigram(_unigram_meta(), ["a"], "not-callable")  # type: ignore[arg-type]
