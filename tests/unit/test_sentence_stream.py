"""Unit tests for engine.sentence_stream (T934.3.1)."""

from __future__ import annotations

from engine.sentence_stream import SentenceStreamSplitter, strip_for_speech


def test_strip_for_speech_removes_markdown_urls_and_code() -> None:
    text = (
        "## Title\n"
        "See [docs](https://example.com/a) and https://example.org/b.\n"
        "Use `inline_code` and **bold** text.\n"
        "```python\nprint('ignore me')\n```\n"
    )
    cleaned = strip_for_speech(text)
    assert "Title" in cleaned
    assert "docs" in cleaned
    assert "https://" not in cleaned
    assert "ignore me" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned


def test_mixed_japanese_and_english_streaming_boundaries() -> None:
    splitter = SentenceStreamSplitter()
    chunks = ["こんにちは", "世界。", "Hello ", "world! ", "元気ですか？", "Yes."]
    out: list[str] = []
    for c in chunks:
        out.extend(splitter.push(c))
    out.extend(splitter.flush())
    assert out == ["こんにちは世界。", "Hello world!", "元気ですか？", "Yes."]


def test_avoids_false_splits_on_decimals_abbreviations_ellipsis_and_parens() -> None:
    splitter = SentenceStreamSplitter()
    text = (
        "Dr. Smith measured 3.14 seconds... wait (e.g. test. inside) now. "
        "次の文（「引用。」を含む）です。"
    )
    out = splitter.push(text) + splitter.flush()
    assert len(out) == 2
    assert out[0].startswith("Dr. Smith measured 3.14 seconds...")
    assert "(e.g. test. inside) now." in out[0]
    assert out[1] == "次の文（「引用。」を含む）です。"


def test_skips_streamed_fenced_code_blocks_across_chunks() -> None:
    splitter = SentenceStreamSplitter()
    chunks = ["Before code. ", "```py\nx = 1.0\n", "y = 2.0\n```", " After code."]
    out: list[str] = []
    for c in chunks:
        out.extend(splitter.push(c))
    out.extend(splitter.flush())
    assert out == ["Before code.", "After code."]
