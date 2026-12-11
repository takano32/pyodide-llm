"""Unit tests for engine.sentence_stream (T934.3.1)."""

from __future__ import annotations

from engine.sentence_stream import SentenceStreamSplitter, split_sentences_preserve, strip_for_speech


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


def test_t1351_abbreviations_initialisms_decimals_urls_and_lists_do_not_false_split() -> None:
    splitter = SentenceStreamSplitter()
    text = (
        "Dr. Tanaka and Mr. Lee visited the U.S. office (e.g. Ph.D. labs) at 9.30 a.m. yesterday. "
        "See https://example.com/v2.1/docs for details.\n"
        "1. First item with 3.14 ratio.\n"
        "2. Second item from U.K. branch."
    )
    out = splitter.push(text) + splitter.flush()
    assert len(out) == 4
    assert "Dr. Tanaka" in out[0] and "U.S." in out[0] and "Ph.D." in out[0]
    assert out[1].startswith("See ") and out[1].endswith("for details.")
    assert out[2] == "1. First item with 3.14 ratio."
    assert out[3] == "2. Second item from U.K. branch."


def test_t1351_split_sentences_preserve_lossless_en_ja_paragraphs() -> None:
    en_paragraph = (
        "Dr. Smith met Mr. Sato in the U.S. (e.g. Boston) on Jan. 5.\n\n"
        "- Check https://example.org/api/v1.2/spec for schema.\n"
        "- Ratio is 0.95 (approx. 95%).\n"
        "1. First step: verify symbols & quotes \"a.b\"!\n"
        "2. Second step: done."
    )
    en_parts = split_sentences_preserve(en_paragraph)
    assert "".join(en_parts) == en_paragraph
    assert len(en_parts) == 5
    assert en_parts[0].endswith("\n\n")
    assert "https://example.org/api/v1.2/spec" in en_parts[1]
    assert en_parts[3].startswith("1. First step:")

    ja_paragraph = (
        "田中博士は米国（U.S.）で3.14秒の計測を行いました。詳細はこちらです！\n\n"
        "・項目1：「引用文。途中で切れない。」を確認する。\n"
        "・項目2：URL https://example.jp/v1.0/doc を保持する？"
    )
    ja_parts = split_sentences_preserve(ja_paragraph)
    assert "".join(ja_parts) == ja_paragraph
    assert len(ja_parts) == 4
    assert ja_parts[0] == "田中博士は米国（U.S.）で3.14秒の計測を行いました。"
    assert ja_parts[1] == "詳細はこちらです！\n\n"
    assert "「引用文。途中で切れない。」" in ja_parts[2]
    assert "https://example.jp/v1.0/doc" in ja_parts[3]
