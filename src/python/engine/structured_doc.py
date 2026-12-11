"""engine/structured_doc.py (T955, T1196): structured document translation with format preservation.

Facade module combining format detection & placeholder types (`structured_doc_types`),
glossary parsing & term protection (`structured_doc_glossary`), format-specific parsers
(`structured_doc_parsers`), and document reconstruction / translation orchestration.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any

from engine.structured_doc_glossary import (
    apply_glossary_post,
    format_glossary_prompt,
    parse_glossary,
    pre_replace_glossary,
)
from engine.structured_doc_parsers import (
    _format_po_msgstr,
    _set_json_path,
    extract_json,
    extract_markdown,
    extract_plain_text,
    extract_po,
    extract_srt,
    extract_vtt,
)
from engine.structured_doc_types import (
    SUPPORTED_FORMATS,
    Segment,
    StructuredDocument,
    TranslationResult,
    detect_format,
    protect_pattern,
    restore_placeholders,
)

__all__ = [
    "SUPPORTED_FORMATS",
    "Segment",
    "StructuredDocument",
    "TranslationResult",
    "apply_glossary_post",
    "detect_format",
    "extract_json",
    "extract_markdown",
    "extract_plain_text",
    "extract_po",
    "extract_srt",
    "extract_vtt",
    "format_glossary_prompt",
    "parse_glossary",
    "parse_structured_document",
    "pre_replace_glossary",
    "protect_pattern",
    "reconstruct_document",
    "restore_placeholders",
    "translate_structured",
    "translate_structured_document",
]


VALID_GLOSSARY_MODES: tuple[str, ...] = ("pre", "prompt", "both", "none")


def parse_structured_document(
    text: str,
    fmt: str | None = None,
    filename: str | None = None,
) -> StructuredDocument:
    """Parse any supported structured document into a StructuredDocument."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if fmt is not None:
        if not isinstance(fmt, str):
            raise TypeError("fmt must be a str or None")
        resolved = fmt.strip().lower()
        if resolved and resolved not in SUPPORTED_FORMATS:
            raise ValueError(f"unsupported document format: {fmt!r}")
    else:
        resolved = ""
    if not resolved:
        resolved = detect_format(text, filename).lower()
    if resolved == "markdown":
        return extract_markdown(text)
    if resolved == "srt":
        return extract_srt(text)
    if resolved == "vtt":
        return extract_vtt(text)
    if resolved == "json":
        return extract_json(text)
    if resolved == "po":
        return extract_po(text)
    return extract_plain_text(text)


def reconstruct_document(
    doc: StructuredDocument,
    translations: Sequence[str],
) -> str:
    """Reconstruct the document from translated segments while restoring protected syntax."""
    if not isinstance(doc, StructuredDocument):
        raise TypeError("doc must be a StructuredDocument")
    trans_segments = doc.translatable_segments
    if len(translations) != len(trans_segments):
        raise ValueError(
            f"expected {len(trans_segments)} translations, got {len(translations)}"
        )

    if doc.format == "json":
        if "root" not in doc.meta:
            raise ValueError("JSON structured document is missing meta['root']")
        root = json.loads(json.dumps(doc.meta["root"]))
        for seg, translated in zip(trans_segments, translations, strict=True):
            restored = restore_placeholders(translated, seg.placeholders)
            root = _set_json_path(root, seg.meta["path"], restored)
        dumped = json.dumps(root, ensure_ascii=False, indent=doc.meta.get("indent", 2))
        if doc.meta.get("trailing_newline"):
            dumped += "\n"
        return dumped

    if doc.format == "po":
        out_parts: list[str] = []
        t_iter = iter(translations)
        for seg in doc.segments:
            if seg.kind == "raw":
                out_parts.append(seg.text)
            else:
                translated = next(t_iter)
                restored = restore_placeholders(translated, seg.placeholders)
                kw = str(seg.meta["po_keyword"])
                eol = str(seg.meta.get("po_eol", "\n"))
                out_parts.append(_format_po_msgstr(kw, restored, eol))
        return "".join(out_parts)

    # Markdown, SRT, VTT, plain text
    out_parts = []
    t_iter = iter(translations)
    for seg in doc.segments:
        if seg.kind == "raw":
            out_parts.append(seg.text)
        else:
            translated = next(t_iter)
            restored = restore_placeholders(translated, seg.placeholders)
            out_parts.append(f"{seg.prefix}{restored}{seg.suffix}")
    return "".join(out_parts)


def _call_translator(
    translate_fn: Callable[..., str],
    text: str,
    glossary_prompt: str,
) -> str:
    """Call translate_fn with (text, glossary_prompt) if it accepts 2 args, else (text)."""
    try:
        sig = inspect.signature(translate_fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(params) >= 2:
            return translate_fn(text, glossary_prompt)
    except (TypeError, ValueError):
        pass
    return translate_fn(text)


def translate_structured(
    text: str,
    translate_fn: Callable[..., str],
    *,
    fmt: str | None = None,
    filename: str | None = None,
    glossary: Sequence[tuple[str, str]] | str | None = None,
    glossary_mode: str = "both",
    case_sensitive_glossary: bool = False,
) -> TranslationResult:
    """Translate a structured document while preserving format syntax and glossary terms.

    glossary_mode:
    - "pre": pre-replace glossary terms with protected tokens before calling translate_fn
    - "prompt": inject glossary instructions into translate_fn (when 2-arg) + post-enforce
    - "both": pre-replace + prompt injection + post-enforce (default, strongest consistency)
    - "none": disable glossary substitution
    """
    if not callable(translate_fn):
        raise TypeError("translate_fn must be callable")
    if glossary_mode not in VALID_GLOSSARY_MODES:
        raise ValueError(f"invalid glossary_mode: {glossary_mode!r}; expected one of {VALID_GLOSSARY_MODES}")
    doc = parse_structured_document(text, fmt=fmt, filename=filename)
    pairs: list[tuple[str, str]] = (
        parse_glossary(glossary)
        if isinstance(glossary, str)
        else list(glossary or ())
    )
    glossary_prompt = (
        format_glossary_prompt(pairs)
        if pairs and glossary_mode in ("prompt", "both")
        else ""
    )

    source_segments: list[str] = []
    translated_segments: list[str] = []
    glossary_hits = 0
    protected_count = 0

    for seg in doc.translatable_segments:
        protected_count += len(seg.placeholders)
        source_segments.append(restore_placeholders(seg.text, seg.placeholders))

        working = seg.text
        gl_map: dict[str, str] = {}
        if pairs and glossary_mode in ("pre", "both"):
            working, gl_map, hits = pre_replace_glossary(
                working, pairs, case_sensitive=case_sensitive_glossary
            )
            glossary_hits += hits

        translated = _call_translator(translate_fn, working, glossary_prompt)

        if gl_map:
            translated = restore_placeholders(translated, gl_map)
        if pairs and glossary_mode in ("prompt", "both"):
            translated, post_hits = apply_glossary_post(
                translated, pairs, case_sensitive=case_sensitive_glossary
            )
            glossary_hits += post_hits

        translated_segments.append(translated)

    output = reconstruct_document(doc, translated_segments)
    restored_translated = [
        restore_placeholders(t, seg.placeholders)
        for seg, t in zip(doc.translatable_segments, translated_segments, strict=True)
    ]

    return TranslationResult(
        format=doc.format,
        output=output,
        source_segments=source_segments,
        translated_segments=restored_translated,
        glossary_applied=glossary_hits,
        protected_placeholders=protected_count,
    )


def translate_structured_document(
    model: Any,
    text: str,
    target: str,
    *,
    fmt: str | None = None,
    filename: str | None = None,
    form: str | None = None,
    context: str | None = None,
    glossary: Sequence[tuple[str, str]] | str = (),
    glossary_mode: str = "both",
    **settings: Any,
) -> TranslationResult:
    """Translate a structured document using a pyodide-llm translation model (page_translation)."""
    from engine.document import applied, page_translation

    pairs = parse_glossary(glossary) if isinstance(glossary, str) else list(glossary)

    def _translate_segment(segment_text: str, glossary_prompt: str = "") -> str:
        combined_context = "\n".join(
            part for part in (context or "", glossary_prompt) if part.strip()
        ) or None
        pieces = list(
            page_translation(
                model,
                segment_text,
                target=target,
                form=form,
                context=combined_context,
                glossary=pairs,
                **settings,
            )
        )
        return applied(pieces)

    return translate_structured(
        text,
        _translate_segment,
        fmt=fmt,
        filename=filename,
        glossary=pairs,
        glossary_mode=glossary_mode,
    )
