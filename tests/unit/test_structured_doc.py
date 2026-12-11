"""Unit tests for engine/structured_doc.py (T955.3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.structured_doc import (
    detect_format,
    format_glossary_prompt,
    parse_glossary,
    parse_structured_document,
    pre_replace_glossary,
    reconstruct_document,
    restore_placeholders,
    translate_structured,
)


def _mock_ja_translator(text: str) -> str:
    """Deterministic mock translator that preserves sentinel tokens and wraps prose."""
    return f"【訳】{text}"


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def test_detect_format_by_extension_and_content():
    assert detect_format("plain text", filename="README.md") == "markdown"
    assert detect_format("plain text", filename="movie.srt") == "srt"
    assert detect_format("plain text", filename="captions.vtt") == "vtt"
    assert detect_format("plain text", filename="en.json") == "json"
    assert detect_format("plain text", filename="messages.po") == "po"
    assert detect_format("plain text", filename="notes.txt") == "text"

    assert detect_format("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHi\n") == "vtt"
    assert detect_format("1\n00:00:01,000 --> 00:00:02,000\nHi\n") == "srt"
    assert detect_format('{"hello": "world"}') == "json"
    assert detect_format('msgid "Hello"\nmsgstr ""\n') == "po"
    assert detect_format("# Heading\n\nSome `code` here.\n") == "markdown"
    assert detect_format("Just a normal paragraph without syntax.") == "text"


# ---------------------------------------------------------------------------
# T955.3.1: Markdown structure preservation
# ---------------------------------------------------------------------------

SAMPLE_MARKDOWN = """---
title: Pyodide LLM Guide
tags: [wasm, python]
---

# Getting Started

Install `pyodide-llm` and visit [Official Docs](https://example.com/docs/intro) or <https://example.org/api>.

![Architecture diagram](assets/arch.png)

- First item with `inline_var = 42`
- Second item referencing https://example.net/spec

> Note: Keep `const x = 1` intact.

```python
def hello(name: str) -> str:
    # Do not translate code comments
    return f"Hello, {name}!"
```

<!-- internal HTML comment -->

| Key | Value |
| --- | --- |
| Model | Gemma |
"""


def test_markdown_identity_roundtrip_exact():
    doc = parse_structured_document(SAMPLE_MARKDOWN, fmt="markdown")
    rebuilt = reconstruct_document(doc, [seg.text for seg in doc.translatable_segments])
    assert rebuilt == SAMPLE_MARKDOWN


def test_markdown_preserves_frontmatter_code_urls_and_syntax():
    res = translate_structured(SAMPLE_MARKDOWN, _mock_ja_translator, filename="guide.md")
    assert res.format == "markdown"
    out = res.output

    # Frontmatter untouched
    assert out.startswith("---\ntitle: Pyodide LLM Guide\ntags: [wasm, python]\n---\n")
    # Heading, list, blockquote prefixes preserved
    assert "# 【訳】Getting Started\n" in out
    assert "- 【訳】First item with `inline_var = 42`\n" in out
    assert "> 【訳】Note: Keep `const x = 1` intact.\n" in out
    # Link URLs, image URLs, autolinks, bare URLs untouched
    assert "(https://example.com/docs/intro)" in out
    assert "<https://example.org/api>" in out
    assert "(assets/arch.png)" in out
    assert "https://example.net/spec" in out
    # Fenced code block completely untouched
    assert '```python\ndef hello(name: str) -> str:\n    # Do not translate code comments\n    return f"Hello, {name}!"\n```' in out
    # HTML comment & table separator untouched
    assert "<!-- internal HTML comment -->" in out
    assert "| --- | --- |" in out


def test_markdown_tilde_fence_and_toml_frontmatter():
    md = "+++\ntitle = 'Test'\n+++\n\nHello world\n\n~~~bash\necho hello\n~~~\n"
    res = translate_structured(md, _mock_ja_translator, fmt="markdown")
    assert res.output.startswith("+++\ntitle = 'Test'\n+++\n")
    assert "【訳】Hello world\n" in res.output
    assert "~~~bash\necho hello\n~~~" in res.output


# ---------------------------------------------------------------------------
# T955.3.2: .srt, .vtt, .json, .po preservation
# ---------------------------------------------------------------------------

SAMPLE_SRT = """1
00:00:01,000 --> 00:00:04,500
<i>Hello</i>, welcome to the demo.

2
00:00:05,000 --> 00:00:08,250
{\\an8}Second cue line one
and line two.
"""


def test_srt_roundtrip_and_timecode_preservation():
    doc = parse_structured_document(SAMPLE_SRT, filename="clip.srt")
    assert reconstruct_document(doc, [seg.text for seg in doc.translatable_segments]) == SAMPLE_SRT

    res = translate_structured(SAMPLE_SRT, _mock_ja_translator, filename="clip.srt")
    assert res.format == "srt"
    assert "1\n00:00:01,000 --> 00:00:04,500\n" in res.output
    assert "2\n00:00:05,000 --> 00:00:08,250\n" in res.output
    assert "<i>" in res.output and "</i>" in res.output
    assert "{\\an8}" in res.output
    assert len(res.translated_segments) == 2


SAMPLE_VTT = """WEBVTT - Demo Subtitles

NOTE This comment must stay intact.

intro
00:00:00.500 --> 00:00:03.000 align:start position:0%
<v Alice>Welcome <00:00:01.200>everyone!

00:00:03.500 --> 00:00:06.000
<c.yellow>Let's begin.</c>
"""


def test_vtt_roundtrip_and_metadata_preservation():
    doc = parse_structured_document(SAMPLE_VTT, filename="demo.vtt")
    assert reconstruct_document(doc, [seg.text for seg in doc.translatable_segments]) == SAMPLE_VTT

    res = translate_structured(SAMPLE_VTT, _mock_ja_translator, filename="demo.vtt")
    assert res.format == "vtt"
    assert res.output.startswith("WEBVTT - Demo Subtitles\n")
    assert "NOTE This comment must stay intact." in res.output
    assert "intro\n00:00:00.500 --> 00:00:03.000 align:start position:0%\n" in res.output
    assert "<v Alice>" in res.output
    assert "<00:00:01.200>" in res.output
    assert "<c.yellow>" in res.output and "</c>" in res.output


SAMPLE_JSON = """{
  "app": {
    "title": "Welcome, {name}!",
    "items": [
      "Loaded {{count}} files in %.2f seconds",
      "User %(user)s logged in via ${provider}"
    ],
    "version": 3,
    "enabled": true
  }
}
"""


def test_json_keys_primitives_and_placeholders_preserved():
    res = translate_structured(SAMPLE_JSON, _mock_ja_translator, filename="en.json")
    assert res.format == "json"
    parsed = json.loads(res.output)
    assert set(parsed["app"].keys()) == {"title", "items", "version", "enabled"}
    assert parsed["app"]["version"] == 3
    assert parsed["app"]["enabled"] is True
    assert "{name}" in parsed["app"]["title"]
    assert "{{count}}" in parsed["app"]["items"][0]
    assert "%.2f" in parsed["app"]["items"][0]
    assert "%(user)s" in parsed["app"]["items"][1]
    assert "${provider}" in parsed["app"]["items"][1]
    assert res.protected_placeholders >= 5


SAMPLE_PO = """# Sample translation catalog
msgid ""
msgstr ""
"Project-Id-Version: demo 1.0\\n"
"Content-Type: text/plain; charset=UTF-8\\n"

#: src/app.py:12
#, python-format
msgid "Hello, %(name)s!"
msgstr ""

#: src/app.py:24
msgid "1 file"
msgid_plural "%d files"
msgstr[0] ""
msgstr[1] ""
"""


def test_po_headers_comments_msgid_and_placeholders_preserved():
    res = translate_structured(SAMPLE_PO, _mock_ja_translator, filename="ja.po")
    assert res.format == "po"
    out = res.output
    # Header untouched
    assert '"Project-Id-Version: demo 1.0\\n"' in out
    assert '"Content-Type: text/plain; charset=UTF-8\\n"' in out
    # Comments and msgid untouched
    assert "#: src/app.py:12" in out
    assert 'msgid "Hello, %(name)s!"' in out
    assert 'msgid "1 file"' in out
    assert 'msgid_plural "%d files"' in out
    # Translations populated with placeholders preserved
    assert 'msgstr "【訳】Hello, %(name)s!"' in out
    assert 'msgstr[0] "【訳】1 file"' in out
    assert 'msgstr[1] "【訳】%d files"' in out


# ---------------------------------------------------------------------------
# T955.3.3: Glossary parsing, pre-replacement, and prompt injection
# ---------------------------------------------------------------------------


def test_parse_glossary_csv_tsv_and_equals():
    csv_text = 'source,target\n"Machine Learning",機械学習\nAI,人工知能\n'
    assert parse_glossary(csv_text) == [("Machine Learning", "機械学習"), ("AI", "人工知能")]

    tsv_text = "term\ttranslation\n# comment\nPyodide\tパイオダイド\nKV Cache\tKVキャッシュ\n"
    assert parse_glossary(tsv_text) == [("Pyodide", "パイオダイド"), ("KV Cache", "KVキャッシュ")]

    eq_text = "PLaMo = プラモ\nWebGPU => ウェブGPU\nWASM → ワズム\n"
    assert parse_glossary(eq_text) == [
        ("PLaMo", "プラモ"),
        ("WebGPU", "ウェブGPU"),
        ("WASM", "ワズム"),
    ]


def test_glossary_word_boundary_and_longest_match():
    pairs = [("AI", "人工知能"), ("AI Agent", "AIエージェント")]
    masked, mapping, hits = pre_replace_glossary("WAIT for the AI Agent and AI.", pairs)
    assert hits == 2
    assert "WAIT" in masked
    restored = restore_placeholders(masked, mapping)
    assert restored == "WAIT for the AIエージェント and 人工知能."


def test_glossary_prompt_injection_and_enforcement_in_structured_translation():
    received_prompts: list[str] = []

    def two_arg_translator(text: str, glossary_prompt: str) -> str:
        received_prompts.append(glossary_prompt)
        # Simulate LLM adding whitespace inside a sentinel token
        return text.replace("⟪GL0⟫", "⟪ GL0 ⟫")

    md = "# Title\n\nDeploy Pyodide LLM on WebGPU with `Pyodide` code.\n"
    glossary_csv = "source,target\nPyodide LLM,PyodideローカルLLM\nWebGPU,WebGPUバックエンド\n"

    res = translate_structured(
        md,
        two_arg_translator,
        fmt="markdown",
        glossary=glossary_csv,
        glossary_mode="both",
    )
    assert res.glossary_applied >= 2
    assert any("Pyodide LLM => PyodideローカルLLM" in p for p in received_prompts)
    assert "PyodideローカルLLM" in res.output
    assert "WebGPUバックエンド" in res.output
    # Inline code must remain untouched even if it contains glossary-like text
    assert "`Pyodide`" in res.output


def test_format_glossary_prompt_empty():
    assert format_glossary_prompt([]) == ""
    prompt = format_glossary_prompt([("Token", "トークン")])
    assert "Token => トークン" in prompt


def test_reconstruct_length_mismatch_raises():
    doc = parse_structured_document("# One\n\nTwo\n", fmt="markdown")
    with pytest.raises(ValueError, match="expected 2 translations"):
        reconstruct_document(doc, ["only one"])


def test_structured_doc_modular_split_t1196() -> None:
    """T1196: structured_doc is split across types, glossary, parsers, and facade modules."""
    from pathlib import Path

    from engine import structured_doc, structured_doc_glossary, structured_doc_parsers, structured_doc_types

    assert structured_doc.Segment is structured_doc_types.Segment
    assert structured_doc.parse_glossary is structured_doc_glossary.parse_glossary
    assert structured_doc.extract_markdown is structured_doc_parsers.extract_markdown
    engine_dir = Path(__file__).resolve().parents[2] / "src" / "python" / "engine"
    for name in (
        "structured_doc.py",
        "structured_doc_types.py",
        "structured_doc_glossary.py",
        "structured_doc_parsers.py",
    ):
        line_count = len((engine_dir / name).read_text().splitlines())
        assert line_count <= 600, f"{name} exceeds 600 lines ({line_count})"
