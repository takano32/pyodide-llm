"""tests/unit/test_engine_sentence_stream_resilience.py (T1669): Resilience & boundary tests for engine.sentence_stream."""

from __future__ import annotations

import engine.sentence_stream as ss
import pytest
from engine.sentence_stream import (
    MAX_BUFFER_CHARS,
    MAX_TEXT_CHARS,
    SentenceStreamSplitter,
    split_sentences_preserve,
    strip_for_speech,
)


def test_strip_for_speech_normal_empty_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    assert strip_for_speech("") == ""
    assert strip_for_speech("   \t\n  ") == ""
    assert strip_for_speech("**Hello** [world](https://example.com) `code` ```py\nx=1\n```!") == "Hello world code !"

    for bad in (None, 123, b"hello", ["hello"]):
        with pytest.raises(TypeError, match="str"):
            strip_for_speech(bad)  # type: ignore[arg-type]

    assert MAX_TEXT_CHARS > 0
    monkeypatch.setattr(ss, "MAX_TEXT_CHARS", 16)
    assert strip_for_speech("a" * 16) == "a" * 16
    with pytest.raises(ValueError, match="maximum supported length"):
        strip_for_speech("a" * 17)


def test_splitter_init_and_input_type_guards() -> None:
    assert MAX_BUFFER_CHARS > 0
    for bad_max in (0, -10, True, 1.5, "100"):
        with pytest.raises(ValueError, match="max_buffer_chars"):
            SentenceStreamSplitter(max_buffer_chars=bad_max)  # type: ignore[arg-type]

    splitter = SentenceStreamSplitter()
    assert splitter.push("") == []
    assert splitter.flush() == []

    for bad_chunk in (None, 42, b"hi"):
        with pytest.raises(TypeError, match="str"):
            splitter.push(bad_chunk)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="str"):
        SentenceStreamSplitter.find_boundary(None, final=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="final"):
        SentenceStreamSplitter.find_boundary("Hello.", final=1)  # type: ignore[arg-type]


def test_splitter_enforces_buffer_ceiling_for_unterminated_text_and_code_fences() -> None:
    # Unterminated plain text without punctuation forces emission instead of unbounded growth
    splitter = SentenceStreamSplitter(max_buffer_chars=32)
    emitted = splitter.push("a" * 40)
    assert emitted == ["a" * 40]
    assert splitter.flush() == []

    # Unterminated code fence trims internal buffer while preserving split closing ``` detection
    fence_splitter = SentenceStreamSplitter(max_buffer_chars=32)
    assert fence_splitter.push("Before fence. ```python\n") == ["Before fence."]
    assert fence_splitter.push("x = 1\n" * 20) == []
    assert len(fence_splitter._buf) <= 2
    assert fence_splitter.push("``") == []
    assert fence_splitter.push("`After fence.") == []
    assert fence_splitter.flush() == ["After fence."]


def test_splitter_reset_and_unclosed_quotes_brackets() -> None:
    splitter = SentenceStreamSplitter()
    assert splitter.push('He said "unclosed quote. Still inside') == []
    splitter.reset()
    assert splitter.flush() == []

    # Unclosed bracket is still flushed cleanly at end of stream
    assert splitter.push("Open (parenthesis. Not closed") == []
    assert splitter.flush() == ["Open (parenthesis. Not closed"]


def test_split_sentences_preserve_lossless_roundtrip_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = [
        "",
        "   \n\n  ",
        "Dr. Smith visited the U.S.A. on Jan. 1. It cost 3.14 dollars...",
        "1. First item.\n2. Second item at https://example.com/a.b.c done!\n",
        "こんにちは。「元気ですか？」はい、元気です！\n\n次の段落。",
        'Quote "with. period." followed by (parens. inside) end.',
    ]
    for sample in samples:
        parts = split_sentences_preserve(sample)
        assert "".join(parts) == sample

    for bad in (None, 123, b"abc"):
        with pytest.raises(TypeError, match="str"):
            split_sentences_preserve(bad)  # type: ignore[arg-type]

    monkeypatch.setattr(ss, "MAX_TEXT_CHARS", 10)
    with pytest.raises(ValueError, match="maximum supported length"):
        split_sentences_preserve("a" * 11)
