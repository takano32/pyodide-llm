"""T1503: Resilience and boundary-guard unit tests for convert/beginning.py."""

from __future__ import annotations

import struct
from types import SimpleNamespace
from typing import Any

import pytest
from convert.beginning import Beginning, beginning_and_stops, options_of, turn_head
from convert.tokenizer import tokenizer_bin
from convert.vocabulary import Vocabulary
from engine.layout import FORM

BYTE_LEVEL: dict[str, Any] = {
    "tokenizer_kind": "bytebpe",
    "nfkc": False,
    "nfc": False,
    "pretokenizer": "gpt2",
    "ignore_merges": False,
}
SIZE = 8
MARKS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")


def _make_vocab(
    *tokens: str,
    options: Any = None,
    described: Any = None,
    specials: Any = (),
    added: Any = (),
    bos: Any = None,
    dropped: Any = None,
    raw_tokenizer: Any = None,
) -> Vocabulary:
    if raw_tokenizer is None:
        pieces = [(text, 0.0, False) for text in tokens] + [(f"w{i}", -1.0, True) for i in range(len(tokens), SIZE)]
        raw_tokenizer = tokenizer_bin(pieces, SIZE, spaces=False)
    return Vocabulary(
        raw_tokenizer,
        BYTE_LEVEL if options is None else options,
        {} if described is None else described,
        specials,
        added,
        bos,
        dropped,
    )


class TestTurnHeadResilience:
    def test_empty_and_none_turn_return_noop(self) -> None:
        assert turn_head(None, "<s>", ["<s>"], BYTE_LEVEL, {b"<s>": 0}) == (None, None, None)
        assert turn_head("", "<s>", ["<s>"], BYTE_LEVEL, {b"<s>": 0}) == ("", None, None)

    def test_invalid_argument_types_raise_type_error(self) -> None:
        with pytest.raises(TypeError, match="turn must be a str or None"):
            turn_head(123, None, [], BYTE_LEVEL, {})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="named must be a str or None"):
            turn_head("hello", 99, [], BYTE_LEVEL, {})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="options must be a mapping or None"):
            turn_head("hello", None, [], ["not-a-dict"], {})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="ids must be a mapping or None"):
            turn_head("hello", None, [], BYTE_LEVEL, ["not-a-dict"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="tokens must be an iterable of strings or None"):
            turn_head("hello", None, "<s>", BYTE_LEVEL, {})

    def test_missing_tokenizer_kind_and_none_mappings_do_not_crash(self) -> None:
        assert turn_head("<|user|>{prompt}", None, ["<|user|>"], {}, {b"<|user|>": 3}) == (
            "<|user|>{prompt}",
            None,
            None,
        )
        assert turn_head("<|user|>{prompt}", None, None, None, None) == ("<|user|>{prompt}", None, None)

    def test_ignores_bool_negative_ids_non_str_tokens_and_surrogates(self) -> None:
        ids: dict[bytes, Any] = {b"<|bool|>": True, b"<|neg|>": -1, b"<|ok|>": 5}
        assert turn_head("<|bool|>{prompt}", None, ["<|bool|>"], BYTE_LEVEL, ids) == ("<|bool|>{prompt}", None, None)
        assert turn_head("<|neg|>{prompt}", None, ["<|neg|>"], BYTE_LEVEL, ids) == ("<|neg|>{prompt}", None, None)
        assert turn_head("<|ok|>{prompt}", None, [None, 42, "\ud800", "<|ok|>"], BYTE_LEVEL, ids) == (
            "{prompt}",
            5,
            "<|ok|>",
        )


class TestBeginningAndStopsResilience:
    @pytest.mark.parametrize("bad_vocab_size", [None, 0, -1, True, False, "16", 16.5])
    def test_invalid_vocab_size_raises_value_error(self, bad_vocab_size: Any) -> None:
        vocab = _make_vocab(*MARKS)
        with pytest.raises(ValueError, match="vocab_size"):
            beginning_and_stops({"vocab_size": bad_vocab_size}, vocab)

    def test_invalid_top_level_types_raise_type_error(self) -> None:
        vocab = _make_vocab(*MARKS)
        with pytest.raises(TypeError, match="config must be a mapping"):
            beginning_and_stops(["not-a-dict"], vocab)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="vocabulary must not be None"):
            beginning_and_stops({"vocab_size": SIZE}, None)
        with pytest.raises(TypeError, match="missing required attribute"):
            beginning_and_stops({"vocab_size": SIZE}, SimpleNamespace(tokenizer=b""))
        with pytest.raises(TypeError, match="chat_template must be a str or None"):
            beginning_and_stops({"vocab_size": SIZE}, vocab, chat_template=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="headless must be a str or None"):
            beginning_and_stops({"vocab_size": SIZE}, vocab, headless=123)  # type: ignore[arg-type]

    def test_malformed_vocabulary_fields_raise_type_error(self) -> None:
        with pytest.raises(TypeError, match="vocabulary.described"):
            beginning_and_stops({"vocab_size": SIZE}, _make_vocab(*MARKS, described=["bad"]))
        with pytest.raises(TypeError, match="vocabulary.options"):
            beginning_and_stops({"vocab_size": SIZE}, _make_vocab(*MARKS, options="bad"))
        with pytest.raises(TypeError, match="vocabulary.dropped"):
            beginning_and_stops({"vocab_size": SIZE}, _make_vocab(*MARKS, dropped=["bad"]))
        with pytest.raises(TypeError, match="vocabulary.tokenizer"):
            beginning_and_stops({"vocab_size": SIZE}, _make_vocab(raw_tokenizer="not-bytes"))

    def test_truncated_and_corrupted_tokenizer_bin_raise_value_error(self) -> None:
        # Empty / shorter than 4-byte header
        with pytest.raises(ValueError, match="Truncated tokenizer.bin"):
            beginning_and_stops({"vocab_size": 1}, _make_vocab(raw_tokenizer=b"\x00\x00"))
        # Header only, missing piece record
        with pytest.raises(ValueError, match="Truncated tokenizer.bin at token 0/1"):
            beginning_and_stops({"vocab_size": 1}, _make_vocab(raw_tokenizer=struct.pack("<i", 4)))
        # Negative piece length
        neg_payload = struct.pack("<ifi", 4, 0.0, -3)
        with pytest.raises(ValueError, match="negative piece length -3"):
            beginning_and_stops({"vocab_size": 1}, _make_vocab(raw_tokenizer=neg_payload))
        # Piece length exceeds remaining bytes
        short_payload = struct.pack("<ifi", 10, 0.0, 10) + b"abc"
        with pytest.raises(ValueError, match="exceeds remaining 3 bytes"):
            beginning_and_stops({"vocab_size": 1}, _make_vocab(raw_tokenizer=short_payload))

    def test_bool_negative_and_malformed_bos_eos_are_sanitized(self) -> None:
        vocab = _make_vocab(*MARKS, specials=MARKS, bos=True)
        cfg = {"vocab_size": SIZE, "bos_token_id": False, "eos_token_id": [2, True, -5, "bad", None]}
        result = beginning_and_stops(cfg, vocab)
        assert result.bos == 1
        assert result.stop_tokens == [2]

    def test_non_string_dropped_token_text_does_not_crash(self) -> None:
        vocab = _make_vocab(*MARKS, specials=MARKS, dropped={SIZE: None, SIZE + 1: 42})
        result = beginning_and_stops({"vocab_size": SIZE, "bos_token_id": 0, "eos_token_id": 2}, vocab)
        assert result == Beginning(0, [0, 2], None, [])


class TestOptionsOfResilience:
    def _valid_form(self) -> dict[str, Any]:
        return {**FORM, "bias": False, "arch": "llama"}

    def _valid_beginning(self) -> Beginning:
        return Beginning(1, [2], None, [])

    def test_invalid_argument_types_raise_errors(self) -> None:
        vocab = _make_vocab(*MARKS)
        form = self._valid_form()
        begun = self._valid_beginning()
        with pytest.raises(TypeError, match="form must be a mapping"):
            options_of([], "int8", {"model_type": "llama"}, vocab, begun)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dtype must be a str"):
            options_of(form, 123, {"model_type": "llama"}, vocab, begun)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-empty string"):
            options_of(form, "   ", {"model_type": "llama"}, vocab, begun)
        with pytest.raises(TypeError, match="config must be a mapping"):
            options_of(form, "int8", "bad", vocab, begun)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="mapping 'options'"):
            options_of(form, "int8", {"model_type": "llama"}, SimpleNamespace(options="bad"), begun)
        with pytest.raises(TypeError, match="Beginning instance"):
            options_of(form, "int8", {"model_type": "llama"}, vocab, (1, [2], None, []))  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_theta", [0, -100.0, float("nan"), float("inf"), float("-inf"), True, "10000"])
    def test_invalid_rope_theta_raises_value_error(self, bad_theta: Any) -> None:
        vocab = _make_vocab(*MARKS)
        with pytest.raises(ValueError, match="rope_theta"):
            options_of(self._valid_form(), "int8", {"model_type": "llama", "rope_theta": bad_theta}, vocab, self._valid_beginning())

    def test_none_rope_theta_falls_back_to_default(self) -> None:
        vocab = _make_vocab(*MARKS, options={})
        opts = options_of(self._valid_form(), "int8", {"model_type": "llama", "rope_theta": None}, vocab, self._valid_beginning())
        assert opts["rope_theta"] == 10000.0

    @pytest.mark.parametrize("bad_eps", [True, False, 0, -1e-5, float("nan"), float("inf"), "1e-6"])
    def test_malformed_rms_norm_eps_falls_back_to_default(self, bad_eps: Any) -> None:
        vocab = _make_vocab(*MARKS, options={})
        opts = options_of(self._valid_form(), "int8", {"model_type": "llama", "rms_norm_eps": bad_eps}, vocab, self._valid_beginning())
        assert "rms_norm_eps" not in opts

    def test_malformed_rope_scaling_and_unknown_form_key_raise_errors(self) -> None:
        vocab = _make_vocab(*MARKS, options={})
        with pytest.raises(TypeError, match="rope_scaling"):
            options_of(self._valid_form(), "int8", {"model_type": "llama", "rope_scaling": "linear"}, vocab, self._valid_beginning())
        with pytest.raises(ValueError, match="Unknown form key"):
            options_of({**self._valid_form(), "bogus_key": 1}, "int8", {"model_type": "llama"}, vocab, self._valid_beginning())
