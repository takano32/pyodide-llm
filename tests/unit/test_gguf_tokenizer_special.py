"""T3096: Unit tests for special GGUF vocabulary readers (rwkv Trie / plamo2 Byte-Trie)."""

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
    gguf_plamo2,
    gguf_rwkv,
    gguf_tokenizer,
)
from convert.tokenizer import UNMATCHABLE
from engine.tokenizer import Tokenizer


def _decode_all(tok: Tokenizer, ids: list[int], bos: int = 1) -> str:
    prev = bos
    out: list[bytes] = []
    for token in ids:
        out.append(tok.decode(prev, token, bos=bos))
        prev = token
    return b"".join(out).decode("utf-8")


def _unpack_rows(blob: bytes, vocab_size: int) -> list[tuple[bytes, float]]:
    rows: list[tuple[bytes, float]] = []
    at = 4
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fi", blob, at)
        rows.append((blob[at + 8 : at + 8 + length], score))
        at += 8 + length
    return rows


def _rwkv_meta(**overrides: Any) -> dict[str, Any]:
    tokens = [
        "<|endoftext|>",
        "<s>",
        "<unk>",
        "<pad>",
        "h",
        "he",
        "hell",
        "hello",
        " ",
        "world",
        "o",
        "こんにちは",
        "こん",
        "custom_tok",
        "<unused0>",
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
        USER_DEFINED,
        UNUSED,
    ]
    meta: dict[str, Any] = {
        "tokenizer.ggml.model": "rwkv",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 0,
        "tokenizer.ggml.unknown_token_id": 2,
        "tokenizer.ggml.padding_token_id": 3,
    }
    meta.update(overrides)
    return meta


def _plamo2_meta(**overrides: Any) -> dict[str, Any]:
    tokens = [
        "<|plamo:bos|>",
        "<|plamo:eos|>",
        "<unk>",
        "<pad>",
        "ab",
        "cd",
        "a",
        "b",
        "c",
        "d",
        "abcd",
        " ",
        "世界",
        "世",
        "界",
        "<|tag|>",
        "<unused0>",
    ]
    scores = [
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -4.0,
        -4.0,
        -4.0,
        -4.0,
        -10.0,  # Worse than "ab" + "cd" (-2.0), so Viterbi splits as [4, 5]
        -0.5,
        -0.8,
        -3.5,
        -3.5,
        -0.2,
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
        "tokenizer.ggml.model": "plamo2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.scores": scores,
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.ggml.unknown_token_id": 2,
        "tokenizer.ggml.padding_token_id": 3,
    }
    meta.update(overrides)
    return meta


class TestGgufRwkvConversion:
    def test_converts_rwkv_metadata_and_tokenizer_bin(self) -> None:
        meta = _rwkv_meta()
        tokens = meta["tokenizer.ggml.tokens"]
        blob, options, config, controls, added = gguf_tokenizer(meta, len(tokens))

        assert options == {"tokenizer_kind": "rwkv", "unknown": 2}
        assert config == {
            "chat_template": None,
            "bos_token": "<s>",
            "eos_token": "<|endoftext|>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
        }
        assert controls == ["<|endoftext|>", "<s>", "<pad>"]
        assert added == ["custom_tok"]

        rows = _unpack_rows(blob, len(tokens))
        assert rows[0] == (b"<|endoftext|>", UNMATCHABLE)
        assert rows[1] == (b"<s>", UNMATCHABLE)
        assert rows[2] == (b"<unk>", UNMATCHABLE)
        assert rows[3] == (b"<pad>", UNMATCHABLE)
        assert rows[7] == (b"hello", pytest.approx(0.0))
        assert rows[11] == ("こんにちは".encode(), pytest.approx(0.0))
        assert rows[13] == (b"custom_tok", pytest.approx(0.0))
        assert rows[14] == (b"<unused0>", UNMATCHABLE)

    def test_greedy_longest_match_trie_roundtrip(self) -> None:
        meta = _rwkv_meta()
        vocab_size = len(meta["tokenizer.ggml.tokens"])
        blob, options, _config, _controls, _added = gguf_tokenizer(meta, vocab_size)

        tok = Tokenizer(blob, vocab_size, kind=options["tokenizer_kind"], unknown=options["unknown"])
        ids = tok.encode("hello world")
        assert ids == [7, 8, 9]
        assert _decode_all(tok, ids) == "hello world"

        # Overlapping prefixes: "hello" > "hell" > "he" > "h", "hell" + "o" for "hello" takes [7]
        assert tok.encode("hello") == [7]
        assert tok.encode("hell") == [6]
        assert tok.encode("he") == [5]
        assert tok.encode("ho") == [4, 10]
        assert _decode_all(tok, [4, 10]) == "ho"

        # Multi-byte UTF-8 longest match
        jp_ids = tok.encode("こんにちは")
        assert jp_ids == [11]
        assert _decode_all(tok, jp_ids) == "こんにちは"

        # USER_DEFINED piece is matchable
        ud_ids = tok.encode("hello custom_tok world")
        assert ud_ids == [7, 8, 13, 8, 9]
        assert _decode_all(tok, ud_ids) == "hello custom_tok world"

    def test_scores_pretokenizer_and_byte_fallback(self) -> None:
        base_tokens = _rwkv_meta()["tokenizer.ggml.tokens"]
        scores = [-float(i) * 0.25 for i in range(len(base_tokens))]
        meta = _rwkv_meta(**{"tokenizer.ggml.scores": scores, "tokenizer.ggml.pre": "rwkv-world"})
        blob, options, _config, _controls, _added = gguf_tokenizer(meta, len(base_tokens))
        assert options == {"tokenizer_kind": "rwkv", "pretokenizer": "rwkv-world", "unknown": 2}
        rows = _unpack_rows(blob, len(base_tokens))
        assert rows[7] == (b"hello", pytest.approx(-1.75))

        # Adding BYTE tokens suppresses unknown option so byte fallback takes precedence
        byte_meta = _rwkv_meta()
        byte_meta["tokenizer.ggml.tokens"].append("<0x5A>")  # 'Z'
        byte_meta["tokenizer.ggml.token_type"].append(BYTE)
        blob2, opts2, _cfg2, _ctrls2, _added2 = gguf_tokenizer(byte_meta, len(byte_meta["tokenizer.ggml.tokens"]))
        assert opts2 == {"tokenizer_kind": "rwkv"}
        tok2 = Tokenizer(blob2, len(byte_meta["tokenizer.ggml.tokens"]), kind=opts2["tokenizer_kind"])
        z_ids = tok2.encode("Z")
        assert z_ids == [len(byte_meta["tokenizer.ggml.tokens"]) - 1]
        assert _decode_all(tok2, z_ids) == "Z"

    def test_missing_token_type_and_out_of_range_specials(self) -> None:
        meta = _rwkv_meta(
            **{
                "tokenizer.ggml.bos_token_id": -1,
                "tokenizer.ggml.eos_token_id": 999,
                "tokenizer.ggml.unknown_token_id": -1,
                "tokenizer.ggml.padding_token_id": 999,
            }
        )
        meta.pop("tokenizer.ggml.token_type")
        _blob, options, config, controls, added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options == {"tokenizer_kind": "rwkv"}
        assert config["bos_token"] == ""
        assert config["eos_token"] == ""
        assert config["unk_token"] == ""
        assert config["pad_token"] == ""
        assert controls == []
        assert added == []


class TestGgufPlamo2Conversion:
    def test_converts_plamo2_metadata_and_tokenizer_bin(self) -> None:
        meta = _plamo2_meta()
        tokens = meta["tokenizer.ggml.tokens"]
        blob, options, config, controls, added = gguf_tokenizer(meta, len(tokens))

        assert options == {"tokenizer_kind": "plamo2", "unknown": 2}
        assert config == {
            "chat_template": None,
            "bos_token": "<|plamo:bos|>",
            "eos_token": "<|plamo:eos|>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
        }
        assert controls == ["<|plamo:bos|>", "<|plamo:eos|>", "<pad>"]
        assert added == ["<|tag|>"]

        rows = _unpack_rows(blob, len(tokens))
        assert rows[0] == (b"<|plamo:bos|>", UNMATCHABLE)
        assert rows[1] == (b"<|plamo:eos|>", UNMATCHABLE)
        assert rows[2] == (b"<unk>", UNMATCHABLE)
        assert rows[3] == (b"<pad>", UNMATCHABLE)
        assert rows[4] == (b"ab", pytest.approx(-1.0))
        assert rows[10] == (b"abcd", pytest.approx(-10.0))
        assert rows[12] == ("世界".encode(), pytest.approx(-0.8))
        assert rows[15] == (b"<|tag|>", pytest.approx(-0.2))
        assert rows[16] == (b"<unused0>", UNMATCHABLE)

    def test_byte_trie_viterbi_roundtrip(self) -> None:
        meta = _plamo2_meta(
            **{"tokenizer.ggml.pre": "plamo2"},
        )
        vocab_size = len(meta["tokenizer.ggml.tokens"])
        blob, options, _config, _controls, _added = gguf_tokenizer(meta, vocab_size)
        assert options == {"tokenizer_kind": "plamo2", "pretokenizer": "plamo2", "unknown": 2}

        tok = Tokenizer(blob, vocab_size, kind=options["tokenizer_kind"], unknown=options["unknown"])
        # Viterbi chooses "ab" + "cd" (-2.0) over "abcd" (-10.0)
        ids = tok.encode("abcd")
        assert ids == [4, 5]
        assert _decode_all(tok, ids, bos=0) == "abcd"

        # Multi-byte UTF-8 prefers "世界" (-0.8) over "世" + "界" (-7.0)
        jp_ids = tok.encode("世界")
        assert jp_ids == [12]
        assert _decode_all(tok, jp_ids, bos=0) == "世界"

        # USER_DEFINED piece is matchable
        tag_ids = tok.encode("ab <|tag|> 世界")
        assert tag_ids == [4, 11, 15, 11, 12]
        assert _decode_all(tok, tag_ids, bos=0) == "ab <|tag|> 世界"

        assert tok.encode("") == []

    def test_byte_fallback_suppresses_unknown_and_roundtrips_raw_bytes(self) -> None:
        meta = _plamo2_meta()
        byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
        meta["tokenizer.ggml.tokens"].extend(byte_tokens)
        meta["tokenizer.ggml.scores"].extend([-10.0] * 256)
        meta["tokenizer.ggml.token_type"].extend([BYTE] * 256)
        vocab_size = len(meta["tokenizer.ggml.tokens"])

        blob, options, _config, _controls, _added = gguf_tokenizer(meta, vocab_size)
        assert options == {"tokenizer_kind": "plamo2"}

        tok = Tokenizer(blob, vocab_size, kind=options["tokenizer_kind"])
        ids = tok.encode("Z!")
        assert len(ids) == 2
        assert _decode_all(tok, ids, bos=0) == "Z!"

    def test_missing_token_type_defaults_to_normal_and_uses_unknown_id(self) -> None:
        meta = _plamo2_meta()
        meta.pop("tokenizer.ggml.token_type")
        _blob, options, config, controls, added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options == {"tokenizer_kind": "plamo2", "unknown": 2}
        assert config["unk_token"] == "<unk>"
        assert config["pad_token"] == "<pad>"
        assert controls == []
        assert added == []


class TestGgufSpecialValidation:
    @pytest.mark.parametrize("model", ["rwkv", "plamo2"])
    def test_empty_tokens_rejected(self, model: str) -> None:
        meta: dict[str, Any] = {"tokenizer.ggml.model": model, "tokenizer.ggml.tokens": []}
        if model == "plamo2":
            meta["tokenizer.ggml.scores"] = []
        with pytest.raises(ValueError, match="must not be empty"):
            gguf_tokenizer(meta, 1)

    @pytest.mark.parametrize("model", ["rwkv", "plamo2"])
    @pytest.mark.parametrize("bad_pre", [123, ["rwkv"], {"pre": "rwkv"}, True])
    def test_non_string_pretokenizer_rejected(self, model: str, bad_pre: Any) -> None:
        base = _rwkv_meta() if model == "rwkv" else _plamo2_meta()
        base["tokenizer.ggml.pre"] = bad_pre
        with pytest.raises(ValueError, match=r"tokenizer\.ggml\.pre"):
            gguf_tokenizer(base, len(base["tokenizer.ggml.tokens"]))

    def test_plamo2_missing_or_invalid_scores_rejected(self) -> None:
        meta = _plamo2_meta()
        meta.pop("tokenizer.ggml.scores")
        with pytest.raises(ValueError, match="scores"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

        for bad_scores in (None, "bad", 123, {"0": 0.0}):
            bad = _plamo2_meta(**{"tokenizer.ggml.scores": bad_scores})
            with pytest.raises(ValueError, match="scores"):
                gguf_tokenizer(bad, len(bad["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("bad_scores", ["bad", 123, {"0": 0.0}])
    def test_rwkv_invalid_scores_type_rejected(self, bad_scores: Any) -> None:
        meta = _rwkv_meta(**{"tokenizer.ggml.scores": bad_scores})
        with pytest.raises(ValueError, match="scores"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("model", ["rwkv", "plamo2"])
    @pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, True, "0.0", None])
    def test_non_finite_score_rejected(self, model: str, bad_score: Any) -> None:
        meta = _rwkv_meta() if model == "rwkv" else _plamo2_meta()
        meta["tokenizer.ggml.scores"] = [0.0] * len(meta["tokenizer.ggml.tokens"])
        meta["tokenizer.ggml.scores"][4] = bad_score
        with pytest.raises(ValueError, match="finite number"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("model", ["rwkv", "plamo2"])
    def test_mismatched_scores_length_rejected(self, model: str) -> None:
        meta = _rwkv_meta() if model == "rwkv" else _plamo2_meta()
        meta["tokenizer.ggml.scores"] = [0.0, -1.0]
        with pytest.raises(ValueError, match="scores length"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("model", ["rwkv", "plamo2"])
    @pytest.mark.parametrize(
        "key",
        [
            "tokenizer.ggml.unknown_token_id",
            "tokenizer.ggml.padding_token_id",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
        ],
    )
    @pytest.mark.parametrize("bad_id", [True, False, "1", 1.5, [1]])
    def test_non_int_special_token_id_rejected(self, model: str, key: str, bad_id: Any) -> None:
        meta = _rwkv_meta() if model == "rwkv" else _plamo2_meta()
        meta[key] = bad_id
        with pytest.raises(ValueError, match="integer"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_direct_reader_guards(self) -> None:
        with pytest.raises(ValueError, match="mapping"):
            gguf_rwkv("bad", ["a"], lambda _i: NORMAL)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="callable"):
            gguf_rwkv(_rwkv_meta(), ["a"], "not-callable")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mapping"):
            gguf_plamo2("bad", ["a"], lambda _i: NORMAL)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="callable"):
            gguf_plamo2(_plamo2_meta(), ["a"], "not-callable")  # type: ignore[arg-type]
