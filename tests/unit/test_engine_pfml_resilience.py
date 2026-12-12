"""Resilience, boundary, and malformed-input tests for src/python/engine/pfml.py (T1657)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from src.python.engine import pfml
from src.python.engine.pfml import (
    EASY_ALIAS,
    EASY_JAPANESE,
    FORMED,
    FORMS,
    LANGUAGES,
    MAX_PFML_PAIRS,
    MAX_PFML_TEXT_CHARS,
    MAX_PFML_TOTAL_CHARS,
    mark,
    pfml_pieces,
    pfml_tokens,
    written,
)

_UNSET: Any = object()


class _DummyTokenizer:
    """Minimal well-behaved PFML tokenizer stub for deterministic unit tests."""

    def __init__(
        self,
        index: Mapping[bytes, Any] | None = None,
        encode_result: Any = _UNSET,
    ) -> None:
        default_index: dict[bytes, int] = {
            mark(name).encode("utf-8"): idx + 10
            for idx, name in enumerate(("tag", "msg", "key", "val", "index", "item"))
        }
        self.index: Mapping[bytes, Any] = default_index if index is None else index
        self._encode_result = encode_result
        self.calls: list[tuple[str, bool]] = []

    def encode(self, text: str, *, literal: bool = False) -> Any:
        self.calls.append((text, literal))
        if self._encode_result is not _UNSET:
            return self._encode_result
        return [100 + len(text)]


def test_public_api_exports_and_constants() -> None:
    expected = {
        "EASY_ALIAS",
        "EASY_JAPANESE",
        "FORMED",
        "FORMS",
        "LANGUAGES",
        "MAX_PFML_PAIRS",
        "MAX_PFML_TEXT_CHARS",
        "MAX_PFML_TOTAL_CHARS",
        "PfmlTokenizer",
        "mark",
        "pfml_pieces",
        "pfml_tokens",
        "written",
    }
    assert set(pfml.__all__) == expected
    assert len(pfml.__all__) == len(expected)
    for name in pfml.__all__:
        assert hasattr(pfml, name)
    assert len(LANGUAGES) == 53
    assert EASY_JAPANESE == "ja-easy"
    assert EASY_ALIAS == "ja(easy)"
    assert FORMS == ("plain", "polite")
    assert FORMED == "ja"
    assert MAX_PFML_TEXT_CHARS > 0
    assert MAX_PFML_PAIRS > 0
    assert MAX_PFML_TOTAL_CHARS >= MAX_PFML_TEXT_CHARS


def test_mark_normal_and_invalid_inputs() -> None:
    assert mark("tag") == "<|plamo:tag|>"
    assert mark("bos") == "<|plamo:bos|>"

    bad_names: list[Any] = [
        "",
        "   ",
        "tag name",
        "tag\n",
        "tag\t",
        "tag\x00",
        "tag\x7f",
        "<tag>",
        "a|b",
        "bad\ud800",
        None,
        123,
        True,
        float("nan"),
        float("inf"),
        ["tag"],
    ]
    for bad in bad_names:
        with pytest.raises(ValueError):
            mark(bad)


def test_written_validation_and_boundaries() -> None:
    written("hello", "the text")
    written("", "the context", empty=True)
    written("   ", "the context", empty=True)

    # Exact upper length boundary succeeds.
    written("a" * MAX_PFML_TEXT_CHARS, "the text")
    # One character over boundary fails.
    with pytest.raises(ValueError, match="exceeds the maximum length"):
        written("a" * (MAX_PFML_TEXT_CHARS + 1), "the text")

    # Lone Unicode surrogate fails cleanly.
    with pytest.raises(ValueError, match="Unicode surrogates"):
        written("bad\ud800text", "the text")

    # Invalid field label fails.
    for bad_said in ("", None, 42):
        with pytest.raises(ValueError, match="Field description"):
            written("hello", bad_said)  # type: ignore[arg-type]

    # Non-string values (including NaN/Inf/bool/bytes) fail.
    for bad_val in (None, 0, 3.14, float("nan"), float("inf"), True, b"bytes", ["x"]):
        with pytest.raises(ValueError, match="is a text"):
            written(bad_val, "the text")

    # Whitespace-only fails when empty=False.
    with pytest.raises(ValueError, match="is empty"):
        written(" \t\r\n ", "the text")


def test_pfml_pieces_normal_paths_and_aliases() -> None:
    pieces = pfml_pieces(
        "Hello",
        EASY_ALIAS,
        source=EASY_ALIAS,
        context="Manual",
        glossary=[("Hello", "こんにちは")],
        history=[("Hi", "やあ")],
    )
    rendered = "".join(piece for _, piece in pieces)
    assert rendered.startswith("<|plamo:tag|>dataset<|plamo:msg|>translation")
    assert "<|plamo:tag|>context<|plamo:msg|>Manual" in rendered
    assert "<|plamo:tag|>glossary<|plamo:index|>Hello<|plamo:item|>こんにちは" in rendered
    assert rendered.count(f"<|plamo:val|>{EASY_JAPANESE}<|plamo:msg|>") == 4
    assert EASY_ALIAS not in rendered

    # Empty context omitted, whitespace-only context kept.
    assert pfml_pieces("x", "ja", context="") == pfml_pieces("x", "ja")
    assert any(not is_mark and piece == " " for is_mark, piece in pfml_pieces("x", "ja", context=" "))


@pytest.mark.parametrize(
    "bad_lang",
    [
        "",
        "xx",
        "JA",
        123,
        True,
        float("nan"),
        float("inf"),
        ["ja"],
        {"ja": 1},
    ],
)
def test_pfml_pieces_rejects_invalid_and_unhashable_languages(bad_lang: Any) -> None:
    with pytest.raises(ValueError, match="target language"):
        pfml_pieces("hello", bad_lang)
    with pytest.raises(ValueError, match="source language"):
        pfml_pieces("hello", "en", source=bad_lang)


@pytest.mark.parametrize(
    "bad_form",
    [
        "",
        "casual",
        123,
        True,
        float("nan"),
        ["plain"],
        {"form": "plain"},
    ],
)
def test_pfml_pieces_rejects_invalid_and_unhashable_forms(bad_form: Any) -> None:
    with pytest.raises(ValueError, match="A form is one of"):
        pfml_pieces("hello", "ja", form=bad_form)


@pytest.mark.parametrize(
    "bad_container",
    [
        "ab",
        b"ab",
        bytearray(b"ab"),
        123,
        float("nan"),
        float("inf"),
        {"a": "b"},
        True,
    ],
)
def test_pfml_pieces_rejects_non_sequence_history_and_glossary(bad_container: Any) -> None:
    with pytest.raises(ValueError, match="must be a sequence of two-text pairs"):
        pfml_pieces("hello", "en", history=bad_container)
    with pytest.raises(ValueError, match="must be a sequence of two-text pairs"):
        pfml_pieces("hello", "en", glossary=bad_container)


def test_pfml_pieces_rejects_malformed_pairs_and_surrogates() -> None:
    with pytest.raises(ValueError, match="two texts"):
        pfml_pieces("hello", "en", history=[("only_one",)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="two texts"):
        pfml_pieces("hello", "en", glossary=[("a", "b", "c")])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Translated pair 1 is a text"):
        pfml_pieces("hello", "en", history=[(123, "b")])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Glossary pair 1 is a text"):
        pfml_pieces("hello", "en", glossary=[("a", float("nan"))])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Unicode surrogates"):
        pfml_pieces("hello\udfff", "en")
    with pytest.raises(ValueError, match="Unicode surrogates"):
        pfml_pieces("hello", "en", context="ctx\ud800")


def test_pfml_pieces_memory_and_pair_count_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    # Pair count bound for history and glossary.
    monkeypatch.setattr(pfml, "MAX_PFML_PAIRS", 3)
    assert len(pfml_pieces("x", "en", history=[("a", "b")] * 3)) > 0
    with pytest.raises(ValueError, match="exceeds the maximum of 3 pairs"):
        pfml_pieces("x", "en", history=[("a", "b")] * 4)
    with pytest.raises(ValueError, match="exceeds the maximum of 3 pairs"):
        pfml_pieces("x", "en", glossary=[("a", "b")] * 4)

    # Total combined character budget bound across all pieces.
    monkeypatch.setattr(pfml, "MAX_PFML_TOTAL_CHARS", 200)
    with pytest.raises(ValueError, match="exceeds the maximum total length"):
        pfml_pieces("a" * 80, "en", context="b" * 80)


def test_pfml_tokens_normal_and_literal_calls() -> None:
    tok = _DummyTokenizer()
    ids = pfml_tokens(tok, "hello", "ja", source="en", form="polite", glossary=[("hi", "やあ")])
    assert all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)
    assert tok.calls
    assert all(literal is True for _, literal in tok.calls)


@pytest.mark.parametrize(
    "bad_tokenizer",
    [
        None,
        object(),
        type("NoEncode", (), {"index": {}})(),
        type("BadIndex", (), {"index": [1, 2], "encode": lambda self, text, *, literal=False: [1]})(),
        type("BadEncode", (), {"index": {}, "encode": "not-callable"})(),
    ],
)
def test_pfml_tokens_rejects_invalid_tokenizer(bad_tokenizer: Any) -> None:
    with pytest.raises(ValueError, match="Tokenizer must provide"):
        pfml_tokens(bad_tokenizer, "hello", "en")


def test_pfml_tokens_rejects_missing_or_corrupted_mark_token_ids() -> None:
    # Missing required mark in vocabulary.
    tok_missing = _DummyTokenizer(index={})
    with pytest.raises(ValueError, match="This vocabulary has no <|plamo:tag|>: not PLaMo's."):
        pfml_tokens(tok_missing, "hello", "en")

    # Corrupted mark token ids (negative, bool, float, NaN, str).
    for bad_id in (-1, True, False, 1.5, float("nan"), "10"):
        bad_index = {
            mark(name).encode("utf-8"): (bad_id if name == "tag" else idx + 10)
            for idx, name in enumerate(("tag", "msg", "key", "val", "index", "item"))
        }
        tok = _DummyTokenizer(index=bad_index)
        with pytest.raises(ValueError, match="Invalid token id"):
            pfml_tokens(tok, "hello", "en")


@pytest.mark.parametrize(
    "bad_encoded",
    [
        None,
        123,
        "123",
        b"123",
        [-1],
        [True],
        [False],
        [1.0],
        [float("nan")],
        [None],
    ],
)
def test_pfml_tokens_rejects_corrupted_encode_outputs(bad_encoded: Any) -> None:
    tok = _DummyTokenizer(encode_result=bad_encoded)
    with pytest.raises(ValueError, match="Tokenizer encode\\(\\)"):
        pfml_tokens(tok, "hello", "en")


def test_pfml_tokens_accepts_empty_encode_sequence() -> None:
    tok = _DummyTokenizer(encode_result=())
    ids: Sequence[int] = pfml_tokens(tok, "hello", "en")
    # Only mark tokens are emitted when encode returns an empty sequence.
    assert len(ids) > 0
    assert all(i >= 10 for i in ids)
