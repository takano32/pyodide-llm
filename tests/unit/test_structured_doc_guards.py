# T1673: Unit regression tests for engine/structured_doc.py guards, edge cases, and roundtrips.
from __future__ import annotations

import pytest
from engine.structured_doc import (
    StructuredDocument,
    parse_structured_document,
    reconstruct_document,
    translate_structured,
)


class TestStructuredDocGuards:
    def test_parse_rejects_non_str_and_unknown_format(self):
        with pytest.raises(TypeError, match="text must be a str"):
            parse_structured_document(123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="fmt must be a str"):
            parse_structured_document("hello", fmt=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="unsupported document format"):
            parse_structured_document("hello", fmt="xml")

    def test_reconstruct_rejects_invalid_doc_and_missing_json_root(self):
        with pytest.raises(TypeError, match="StructuredDocument"):
            reconstruct_document("not-a-doc", [])  # type: ignore[arg-type]
        broken_json = StructuredDocument(format="json", segments=[], meta={})
        with pytest.raises(ValueError, match="missing meta"):
            reconstruct_document(broken_json, [])

    def test_reconstruct_rejects_length_mismatch(self):
        doc = parse_structured_document("Hello world.\n\nSecond paragraph.", fmt="text")
        with pytest.raises(ValueError, match="expected"):
            reconstruct_document(doc, ["only one"])

    def test_translate_structured_rejects_bad_callable_and_glossary_mode(self):
        with pytest.raises(TypeError, match="callable"):
            translate_structured("hello", None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="glossary_mode"):
            translate_structured("hello", lambda s: s, glossary_mode="typo")

    def test_translate_structured_glossary_modes_and_arity(self):
        prompts_seen: list[str] = []

        def two_arg(s: str, gp: str) -> str:
            prompts_seen.append(gp)
            return s.replace("World", "世界")

        def varargs(*args: str) -> str:
            return args[0]

        res_pre = translate_structured(
            "Hello WebGPU World",
            lambda s: s,
            fmt="text",
            glossary=[("WebGPU", "ウェブGPU")],
            glossary_mode="pre",
        )
        assert "ウェブGPU" in res_pre.output
        assert res_pre.glossary_applied >= 1

        res_prompt = translate_structured(
            "Hello World",
            two_arg,
            fmt="text",
            glossary=[("World", "世界")],
            glossary_mode="prompt",
        )
        assert "世界" in res_prompt.output
        assert any("World" in p for p in prompts_seen)

        res_none = translate_structured(
            "Hello WebGPU",
            varargs,
            fmt="text",
            glossary=[("WebGPU", "ウェブGPU")],
            glossary_mode="none",
        )
        assert res_none.output == "Hello WebGPU"
        assert res_none.glossary_applied == 0

    def test_empty_inputs_across_formats(self):
        for fmt in ("text", "markdown", "srt", "vtt", "po"):
            res = translate_structured("", lambda s: s, fmt=fmt)
            assert res.output == ""
            assert res.translated_segments == []
