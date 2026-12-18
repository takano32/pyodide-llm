"""T3095: Unit tests for WordPiece GGUF vocabulary reading (bert / wpm)."""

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
    gguf_wordpiece,
)
from convert.tokenizer import UNMATCHABLE


def _unpack_rows(blob: bytes, vocab_size: int) -> list[tuple[bytes, float]]:
    rows: list[tuple[bytes, float]] = []
    at = 4
    for _ in range(vocab_size):
        score, length = struct.unpack_from("<fi", blob, at)
        rows.append((blob[at + 8 : at + 8 + length], score))
        at += 8 + length
    return rows


def _wordpiece_meta(model: str = "bert", **overrides: Any) -> dict[str, Any]:
    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "hello",
        "world",
        "play",
        "##ing",
        "##s",
        "##",
        "custom_tok",
        "[unused0]",
    ]
    kinds = [
        CONTROL,
        UNKNOWN,
        CONTROL,
        CONTROL,
        CONTROL,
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
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.padding_token_id": 0,
        "tokenizer.ggml.unknown_token_id": 1,
        "tokenizer.ggml.cls_token_id": 2,
        "tokenizer.ggml.sep_token_id": 3,
        "tokenizer.ggml.mask_token_id": 4,
    }
    meta.update(overrides)
    return meta


class TestGgufWordpieceConversion:
    @pytest.mark.parametrize("model", ["bert", "wpm"])
    def test_converts_wordpiece_specials_and_continuations(self, model: str) -> None:
        meta = _wordpiece_meta(model=model)
        tokens = meta["tokenizer.ggml.tokens"]
        blob, options, config, controls, added = gguf_tokenizer(meta, len(tokens))

        assert options == {
            "tokenizer_kind": "wordpiece",
            "continuing_subword_prefix": "##",
            "nfc": False,
            "unknown": 1,
        }
        assert config == {
            "chat_template": None,
            "bos_token": "[CLS]",
            "eos_token": "[SEP]",
            "cls_token": "[CLS]",
            "sep_token": "[SEP]",
            "unk_token": "[UNK]",
            "pad_token": "[PAD]",
            "mask_token": "[MASK]",
        }
        assert controls == ["[PAD]", "[CLS]", "[SEP]", "[MASK]"]
        assert added == ["custom_tok"]

        rows = _unpack_rows(blob, len(tokens))
        assert rows[0] == (b"[PAD]", UNMATCHABLE)
        assert rows[1] == (b"[UNK]", UNMATCHABLE)
        assert rows[2] == (b"[CLS]", UNMATCHABLE)
        assert rows[3] == (b"[SEP]", UNMATCHABLE)
        assert rows[4] == (b"[MASK]", UNMATCHABLE)
        assert rows[5] == (b"hello", pytest.approx(0.0))
        assert rows[8] == (b"##ing", pytest.approx(0.0))
        assert rows[9] == (b"##s", pytest.approx(0.0))
        assert rows[10] == (b"##", pytest.approx(0.0))
        assert rows[11] == (b"custom_tok", pytest.approx(0.0))
        assert rows[12] == (b"[unused0]", UNMATCHABLE)

    def test_bos_eos_take_precedence_and_fallback_to_cls_sep(self) -> None:
        meta = _wordpiece_meta(
            model="bert",
            **{
                "tokenizer.ggml.bos_token_id": 5,
                "tokenizer.ggml.eos_token_id": 6,
            },
        )
        _blob, _options, config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert config["bos_token"] == "hello"
        assert config["eos_token"] == "world"
        assert config["cls_token"] == "[CLS]"
        assert config["sep_token"] == "[SEP]"

        # When cls/sep absent, fall back to bos/eos
        meta2 = _wordpiece_meta(model="wpm")
        meta2.pop("tokenizer.ggml.cls_token_id")
        meta2.pop("tokenizer.ggml.sep_token_id")
        meta2["tokenizer.ggml.bos_token_id"] = 2
        meta2["tokenizer.ggml.eos_token_id"] = 3
        _blob2, _opts2, cfg2, _ctrls2, _added2 = gguf_tokenizer(meta2, len(meta2["tokenizer.ggml.tokens"]))
        assert cfg2["bos_token"] == "[CLS]"
        assert cfg2["cls_token"] == "[CLS]"
        assert cfg2["eos_token"] == "[SEP]"
        assert cfg2["sep_token"] == "[SEP]"

    def test_scores_nfc_lowercase_and_pretokenizer_options(self) -> None:
        tokens = _wordpiece_meta()["tokenizer.ggml.tokens"]
        scores = [-float(i) * 0.1 for i in range(len(tokens))]
        meta = _wordpiece_meta(
            model="wpm",
            **{
                "tokenizer.ggml.scores": scores,
                "tokenizer.ggml.nfc": True,
                "tokenizer.ggml.do_lower_case": True,
                "tokenizer.ggml.pre": "bert",
            },
        )
        blob, options, _config, _controls, _added = gguf_tokenizer(meta, len(tokens))
        assert options == {
            "tokenizer_kind": "wordpiece",
            "continuing_subword_prefix": "##",
            "nfc": True,
            "lowercase": True,
            "pretokenizer": "bert",
            "unknown": 1,
        }
        rows = _unpack_rows(blob, len(tokens))
        assert rows[5] == (b"hello", pytest.approx(-0.5))
        assert rows[8] == (b"##ing", pytest.approx(-0.8))

    def test_lowercase_alias_and_matching_flags_accepted(self) -> None:
        meta = _wordpiece_meta(
            model="bert",
            **{
                "tokenizer.ggml.do_lower_case": False,
                "tokenizer.ggml.lowercase": False,
            },
        )
        _blob, options, _config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options["lowercase"] is False

    def test_byte_type_is_unmatchable(self) -> None:
        meta = _wordpiece_meta(model="bert")
        meta["tokenizer.ggml.tokens"].append("<0x41>")
        meta["tokenizer.ggml.token_type"].append(BYTE)
        blob, _options, _config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        rows = _unpack_rows(blob, len(meta["tokenizer.ggml.tokens"]))
        assert rows[-1] == (b"<0x41>", UNMATCHABLE)

    def test_missing_token_type_defaults_to_normal_and_preserves_unknown(self) -> None:
        meta = _wordpiece_meta(model="bert")
        meta.pop("tokenizer.ggml.token_type")
        _blob, options, config, controls, added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert options["unknown"] == 1
        assert config["unk_token"] == "[UNK]"
        assert config["mask_token"] == "[MASK]"
        assert controls == []
        assert added == []

    def test_out_of_range_special_ids_return_empty_strings(self) -> None:
        meta = _wordpiece_meta(
            model="wpm",
            **{
                "tokenizer.ggml.padding_token_id": -1,
                "tokenizer.ggml.unknown_token_id": 999,
                "tokenizer.ggml.cls_token_id": -2,
                "tokenizer.ggml.sep_token_id": 100,
                "tokenizer.ggml.mask_token_id": -5,
            },
        )
        _blob, options, config, _controls, _added = gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))
        assert config["pad_token"] == ""
        assert config["unk_token"] == ""
        assert config["cls_token"] == ""
        assert config["sep_token"] == ""
        assert config["bos_token"] == ""
        assert config["eos_token"] == ""
        assert config["mask_token"] == ""
        # Falls back to UNKNOWN token_type index (1)
        assert options["unknown"] == 1


class TestGgufWordpieceValidation:
    def test_empty_tokens_rejected(self) -> None:
        meta = {"tokenizer.ggml.model": "bert", "tokenizer.ggml.tokens": []}
        with pytest.raises(ValueError, match="must not be empty"):
            gguf_tokenizer(meta, 1)

    @pytest.mark.parametrize("bad_pre", [123, ["bert"], {"pre": "bert"}, True])
    def test_non_string_pretokenizer_rejected(self, bad_pre: Any) -> None:
        meta = _wordpiece_meta(model="bert", **{"tokenizer.ggml.pre": bad_pre})
        with pytest.raises(ValueError, match=r"tokenizer\.ggml\.pre"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("bad_scores", ["bad", 123, {"0": 0.0}])
    def test_invalid_scores_type_rejected(self, bad_scores: Any) -> None:
        meta = _wordpiece_meta(model="bert", **{"tokenizer.ggml.scores": bad_scores})
        with pytest.raises(ValueError, match="scores"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, True, "0.0", None])
    def test_non_finite_score_rejected(self, bad_score: Any) -> None:
        meta = _wordpiece_meta(model="wpm")
        meta["tokenizer.ggml.scores"] = [0.0] * len(meta["tokenizer.ggml.tokens"])
        meta["tokenizer.ggml.scores"][5] = bad_score
        with pytest.raises(ValueError, match="finite number"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_mismatched_scores_length_rejected(self) -> None:
        meta = _wordpiece_meta(model="wpm", **{"tokenizer.ggml.scores": [0.0, 0.1]})
        with pytest.raises(ValueError, match="scores length"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize(
        "flag",
        ["tokenizer.ggml.nfc", "tokenizer.ggml.do_lower_case", "tokenizer.ggml.lowercase"],
    )
    @pytest.mark.parametrize("bad_val", [1, 0, "true", []])
    def test_non_bool_normalization_flags_rejected(self, flag: str, bad_val: Any) -> None:
        meta = _wordpiece_meta(model="bert", **{flag: bad_val})
        with pytest.raises(ValueError, match="bool"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_conflicting_lowercase_flags_rejected(self) -> None:
        meta = _wordpiece_meta(
            model="bert",
            **{"tokenizer.ggml.do_lower_case": True, "tokenizer.ggml.lowercase": False},
        )
        with pytest.raises(ValueError, match="disagree"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    @pytest.mark.parametrize(
        "key",
        [
            "tokenizer.ggml.unknown_token_id",
            "tokenizer.ggml.padding_token_id",
            "tokenizer.ggml.cls_token_id",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.sep_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.mask_token_id",
        ],
    )
    @pytest.mark.parametrize("bad_id", [True, False, "1", 1.5, [1]])
    def test_non_int_special_token_id_rejected(self, key: str, bad_id: Any) -> None:
        meta = _wordpiece_meta(model="bert", **{key: bad_id})
        with pytest.raises(ValueError, match="integer"):
            gguf_tokenizer(meta, len(meta["tokenizer.ggml.tokens"]))

    def test_direct_gguf_wordpiece_guards(self) -> None:
        with pytest.raises(ValueError, match="mapping"):
            gguf_wordpiece("bad", ["a"], lambda _i: NORMAL)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="callable"):
            gguf_wordpiece(_wordpiece_meta(), ["a"], "not-callable")  # type: ignore[arg-type]
