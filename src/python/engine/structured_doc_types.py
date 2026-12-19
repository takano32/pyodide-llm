"""engine/structured_doc_types.py (T1196): core types, format detection, and placeholder protection."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_FORMATS = ("markdown", "srt", "vtt", "json", "po", "text")

_EXT_TO_FORMAT: dict[str, str] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".mdx": "markdown",
    ".srt": "srt",
    ".vtt": "vtt",
    ".json": "json",
    ".po": "po",
    ".pot": "po",
    ".txt": "text",
}

_SRT_DETECT_RE = re.compile(
    r"^\s*\d+\r?\n\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}",
    re.MULTILINE,
)
_PO_DETECT_RE = re.compile(r'(?m)^msgid\s+"')
_MD_DETECT_RE = re.compile(
    r"(?m)(^---\r?\n|^```|^~~~|^#{1,6}\s+|\[[^\]]+\]\([^)]+\)|`[^`\n]+`)"
)

# Placeholder patterns for i18n (.json / .po) and subtitle inline tags
_I18N_PLACEHOLDER_RE = re.compile(
    r"(\{\{[^{}]+\}\}"  # {{name}}
    r"|\$\{[^{}]+\}"  # ${name}
    r"|\{[a-zA-Z0-9_.,:\-\s]+\}"  # {name}, {0}, {count:d}
    r"|%\([a-zA-Z0-9_]+\)[#0\- +]?(?:\d+|\*)?(?:\.(?:\d+|\*))?[diouxXeEfFgGcrsa%]"  # %(name)s
    r"|%(?:\d+\$)?[#0\- +]?(?:\d+|\*)?(?:\.(?:\d+|\*))?[diouxXeEfFgGcrsa%]"  # %s, %1$s, %.2f, %%
    r")"
)

_SUBTITLE_TAG_RE = re.compile(
    r"(\{\\[^}]+\}"  # ASS/SSA override tags like {\an8}
    r"|</?[a-zA-Z][^>]*>"  # HTML / VTT tags like <i>, <v Speaker>, <c.yellow>
    r"|<\d{2}:\d{2}(?::\d{2})?\.\d{3}>)"  # VTT inline timestamps
)

_GLOSSARY_HEADERS = frozenset(
    {
        ("source", "target"),
        ("term", "translation"),
        ("src", "tgt"),
        ("en", "ja"),
        ("ja", "en"),
        ("original", "translated"),
        ("原文", "訳文"),
        ("用語", "訳語"),
    }
)


@dataclass
class Segment:
    """A single piece of a structured document (either raw untouched text or translatable text)."""

    kind: str  # "raw" | "translatable"
    text: str
    prefix: str = ""
    suffix: str = ""
    placeholders: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    meta: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())


@dataclass
class StructuredDocument:
    """Parsed structured document ready for segment-wise translation and exact reconstruction."""

    format: str
    segments: list[Segment]
    meta: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())

    @property
    def translatable_segments(self) -> list[Segment]:
        return [seg for seg in self.segments if seg.kind == "translatable"]


@dataclass
class TranslationResult:
    """Result of translating a structured document."""

    format: str
    output: str
    source_segments: list[str]
    translated_segments: list[str]
    glossary_applied: int
    protected_placeholders: int


def detect_format(text: str, filename: str | None = None) -> str:
    """Detect structured document format from filename extension or content heuristics."""
    if filename:
        lower = filename.strip().lower()
        for ext, fmt in _EXT_TO_FORMAT.items():
            if lower.endswith(ext):
                return fmt

    stripped = text.lstrip("\ufeff").lstrip()
    if stripped.startswith("WEBVTT"):
        return "vtt"
    if _SRT_DETECT_RE.search(stripped):
        return "srt"
    if _PO_DETECT_RE.search(stripped) and 'msgstr "' in stripped:
        return "po"
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            json.loads(stripped)
            return "json"
        except (json.JSONDecodeError, ValueError):
            pass
    if _MD_DETECT_RE.search(stripped):
        return "markdown"
    return "text"


def _make_token(prefix: str, index: int) -> str:
    return f"⟪{prefix}{index}⟫"


def protect_pattern(
    text: str,
    pattern: re.Pattern[str],
    prefix: str = "PH",
    start_index: int = 0,
) -> tuple[str, dict[str, str]]:
    """Replace regex matches with sentinel tokens and return (masked_text, token_to_original)."""
    mapping: dict[str, str] = {}
    counter = start_index

    def _repl(match: re.Match[str]) -> str:
        nonlocal counter
        token = _make_token(prefix, counter)
        counter += 1
        mapping[token] = match.group(0)
        return token

    masked = pattern.sub(_repl, text)
    return masked, mapping


def restore_placeholders(text: str, mapping: Mapping[str, str]) -> str:
    """Restore sentinel tokens back to their original protected strings.

    Tolerates optional whitespace inserted inside sentinel brackets by LLMs.
    """
    if not mapping:
        return text
    result = text
    for token, original in mapping.items():
        if token in result:
            result = result.replace(token, original)
            continue
        inner = token[1:-1] if token.startswith("⟪") and token.endswith("⟫") else token
        flexible = re.compile(r"⟪\s*" + re.escape(inner) + r"\s*⟫")
        result = flexible.sub(lambda _m, orig=original: orig, result)
    return result

GLOSSARY_HEADERS = _GLOSSARY_HEADERS
I18N_PLACEHOLDER_RE = _I18N_PLACEHOLDER_RE
SUBTITLE_TAG_RE = _SUBTITLE_TAG_RE
make_token = _make_token
