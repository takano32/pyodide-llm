"""engine/structured_doc.py (T955): structured document translation with format preservation.

Extracts translatable text segments while protecting structural syntax across:
- Markdown (YAML/TOML frontmatter, fenced code blocks, inline code, HTML comments,
  link/image URLs, autolinks, heading/list/blockquote markers)
- Subtitles (.srt and .vtt timecodes, cue numbers/IDs, headers/notes/styles, inline tags)
- i18n resources (.json keys/structure and .po gettext comments/msgid/headers, with
  placeholder protection for {name}, {{name}}, %s, %(key)s, %1$s, ${var})
- Glossary (CSV/TSV/key=val) pre-replacement and prompt injection for consistent terminology.
"""

from __future__ import annotations

import csv
import inspect
import io
import json
import re
from collections.abc import Callable, Mapping, Sequence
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
    placeholders: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuredDocument:
    """Parsed structured document ready for segment-wise translation and exact reconstruction."""

    format: str
    segments: list[Segment]
    meta: dict[str, Any] = field(default_factory=dict)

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


# ---------------------------------------------------------------------------
# Glossary parsing, pre-replacement, and prompt injection (T955.1.4)
# ---------------------------------------------------------------------------


def parse_glossary(text: str, delimiter: str | None = None) -> list[tuple[str, str]]:
    """Parse glossary entries from CSV, TSV, or 'term = translation' text."""
    raw = text.lstrip("\ufeff")
    if not raw.strip():
        return []

    lines = [
        line
        for line in raw.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return []

    pairs: list[tuple[str, str]] = []

    if delimiter is None:
        # Detect TSV / CSV vs arrow/equals format
        sample = lines[0]
        if "\t" in sample:
            delimiter = "\t"
        elif "," in sample and "=" not in sample and "→" not in sample:
            delimiter = ","

    if delimiter in (",", "\t"):
        reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
        for idx, row in enumerate(reader):
            if len(row) < 2:
                continue
            src = row[0].strip()
            tgt = row[1].strip()
            if not src or not tgt:
                continue
            if idx == 0 and (src.lower(), tgt.lower()) in _GLOSSARY_HEADERS:
                continue
            pairs.append((src, tgt))
        return pairs

    # Fallback: tanakh / PLaMo glossary separators ('\t', '=>', '→', '=')
    separators = ("\t", "=>", "→", "=")
    for line in lines:
        best_pos = -1
        best_width = 0
        for sep in separators:
            pos = line.find(sep)
            if pos >= 0 and (best_pos < 0 or pos < best_pos):
                best_pos = pos
                best_width = len(sep)
        if best_pos < 0:
            continue
        src = line[:best_pos].strip()
        tgt = line[best_pos + best_width :].strip()
        if src and tgt:
            pairs.append((src, tgt))
    return pairs


def format_glossary_prompt(pairs: Sequence[tuple[str, str]]) -> str:
    """Format glossary pairs as a concise instruction block for prompt injection."""
    if not pairs:
        return ""
    lines = ["Use the following glossary translations consistently:"]
    for src, tgt in pairs:
        lines.append(f"- {src} => {tgt}")
    return "\n".join(lines)


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def pre_replace_glossary(
    text: str,
    pairs: Sequence[tuple[str, str]],
    *,
    case_sensitive: bool = False,
    start_index: int = 0,
) -> tuple[str, dict[str, str], int]:
    """Replace source glossary terms with sentinel tokens mapped to target terms.

    Matches longest terms first and respects ASCII word boundaries so short terms
    (e.g. 'AI') do not corrupt longer words (e.g. 'WAIT').
    Returns (masked_text, token_to_target, replacement_count).
    """
    if not pairs or not text:
        return text, {}, 0

    ordered = sorted(
        [(src, tgt) for src, tgt in pairs if src and tgt],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    mapping: dict[str, str] = {}
    counter = start_index
    total_hits = 0
    result = text

    for src, tgt in ordered:
        flags = 0 if case_sensitive else re.IGNORECASE
        escaped = re.escape(src)
        left_bound = r"(?<![A-Za-z0-9_])" if _is_ascii_word_char(src[0]) else ""
        right_bound = r"(?![A-Za-z0-9_])" if _is_ascii_word_char(src[-1]) else ""
        # Avoid matching inside existing ⟪...⟫ sentinel tokens
        pat = re.compile(f"{left_bound}{escaped}{right_bound}", flags)

        # Split around existing sentinel tokens so we never replace inside them
        parts = re.split(r"(⟪[^⟫]+⟫)", result)
        rebuilt: list[str] = []
        for part in parts:
            if part.startswith("⟪") and part.endswith("⟫"):
                rebuilt.append(part)
                continue

            def _repl(_m: re.Match[str], target_term: str = tgt) -> str:
                nonlocal counter, total_hits
                token = _make_token("GL", counter)
                counter += 1
                total_hits += 1
                mapping[token] = target_term
                return token

            rebuilt.append(pat.sub(_repl, part))
        result = "".join(rebuilt)

    return result, mapping, total_hits


def apply_glossary_post(
    text: str,
    pairs: Sequence[tuple[str, str]],
    *,
    case_sensitive: bool = False,
) -> tuple[str, int]:
    """Replace any remaining raw source glossary terms directly with target terms."""
    if not pairs or not text:
        return text, 0
    ordered = sorted(
        [(src, tgt) for src, tgt in pairs if src and tgt],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    result = text
    hits = 0
    for src, tgt in ordered:
        flags = 0 if case_sensitive else re.IGNORECASE
        escaped = re.escape(src)
        left_bound = r"(?<![A-Za-z0-9_])" if _is_ascii_word_char(src[0]) else ""
        right_bound = r"(?![A-Za-z0-9_])" if _is_ascii_word_char(src[-1]) else ""
        pat = re.compile(f"{left_bound}{escaped}{right_bound}", flags)
        result, n = pat.subn(lambda _m, target_term=tgt: target_term, result)
        hits += n
    return result, hits


# ---------------------------------------------------------------------------
# Markdown parser & reconstructor (T955.1.1)
# ---------------------------------------------------------------------------

_MD_FENCE_OPEN_RE = re.compile(r"^([ \t]{0,3})(`{3,}|~{3,})(.*)$")
_MD_HEADING_PREFIX_RE = re.compile(r"^([ \t]{0,3}#{1,6}[ \t]+)(.*)$")
_MD_LIST_PREFIX_RE = re.compile(r"^([ \t]*(?:[-*+]|\d+[.)])[ \t]+(?:\[[ xX]\][ \t]+)?)(.*)$")
_MD_QUOTE_PREFIX_RE = re.compile(r"^([ \t]*(?:>[ \t]?)+)(.*)$")
_MD_HR_RE = re.compile(r"^[ \t]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$")
_MD_REF_DEF_RE = re.compile(r"^[ \t]{0,3}\[[^\]]+\]:[ \t]*\S+.*$")
_MD_TABLE_SEP_RE = re.compile(r"^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-{3,}:?[ \t]*\|?[ \t]*$")

# Inline Markdown elements to protect while keeping link/image labels translatable:
# 1. Inline code spans (``...`` or `...`)
# 2. Autolinks (<https://...> or <user@example.com>)
# 3. Bare URLs (https://... or http://...)
_MD_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)+?\1")
_MD_AUTOLINK_RE = re.compile(r"<(?:https?://[^>\s]+|[^>\s@]+@[^>\s@]+\.[^>\s@]+)>")
_MD_LINK_DEST_RE = re.compile(r"(\]\()([^)\n]+)(\))")
_MD_BARE_URL_RE = re.compile(r"https?://[^\s<>\)\"']+")


def _protect_markdown_inline(text: str) -> tuple[str, dict[str, str]]:
    """Protect inline code, link/image destinations, autolinks, and bare URLs."""
    mapping: dict[str, str] = {}
    counter = 0

    def _stash(value: str) -> str:
        nonlocal counter
        token = _make_token("MD", counter)
        counter += 1
        mapping[token] = value
        return token

    # 1. Inline code spans first (so URLs or brackets inside code are protected whole)
    out = _MD_INLINE_CODE_RE.sub(lambda m: _stash(m.group(0)), text)

    # 2. Markdown link/image destinations: [label](url "title") -> [label]⟪MDn⟫
    # Protect the entire `](url)` suffix so translators keep the label natural and URL intact.
    out = _MD_LINK_DEST_RE.sub(lambda m: m.group(1) + _stash(m.group(2)) + m.group(3), out)

    # 3. Autolinks <https://...>
    out = _MD_AUTOLINK_RE.sub(lambda m: _stash(m.group(0)), out)

    # 4. Bare URLs outside existing tokens
    parts = re.split(r"(⟪[^⟫]+⟫)", out)
    rebuilt: list[str] = []
    for part in parts:
        if part.startswith("⟪") and part.endswith("⟫"):
            rebuilt.append(part)
        else:
            rebuilt.append(_MD_BARE_URL_RE.sub(lambda m: _stash(m.group(0)), part))
    return "".join(rebuilt), mapping


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    if line.endswith("\r"):
        return line[:-1], "\r"
    return line, ""


def extract_markdown(text: str) -> StructuredDocument:
    """Parse Markdown into raw structural segments and translatable prose segments."""
    lines = text.splitlines(keepends=True)
    segments: list[Segment] = []
    i = 0
    n = len(lines)

    # 1. YAML (---) or TOML (+++) frontmatter at very start
    if n > 0:
        first_body, _ = _split_line_ending(lines[0])
        if first_body in ("---", "+++"):
            delim = first_body
            end_idx = -1
            for j in range(1, n):
                jb, _ = _split_line_ending(lines[j])
                if jb == delim or (delim == "---" and jb == "..."):
                    end_idx = j
                    break
            if end_idx > 0:
                segments.append(
                    Segment(
                        kind="raw",
                        text="".join(lines[: end_idx + 1]),
                        meta={"block": "frontmatter"},
                    )
                )
                i = end_idx + 1

    while i < n:
        line = lines[i]
        body, eol = _split_line_ending(line)

        # Blank line
        if not body.strip():
            segments.append(Segment(kind="raw", text=line, meta={"block": "blank"}))
            i += 1
            continue

        # Fenced code block (``` or ~~~)
        fence_match = _MD_FENCE_OPEN_RE.match(body)
        if fence_match:
            fence_char = fence_match.group(2)[0]
            fence_len = len(fence_match.group(2))
            close_re = re.compile(
                rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$"
            )
            block_lines = [line]
            i += 1
            while i < n:
                block_lines.append(lines[i])
                cb, _ = _split_line_ending(lines[i])
                i += 1
                if close_re.match(cb):
                    break
            segments.append(
                Segment(
                    kind="raw",
                    text="".join(block_lines),
                    meta={"block": "code_fence"},
                )
            )
            continue

        # HTML comment block <!-- ... -->
        if body.lstrip().startswith("<!--"):
            block_lines = [line]
            if "-->" not in body:
                i += 1
                while i < n:
                    block_lines.append(lines[i])
                    if "-->" in lines[i]:
                        i += 1
                        break
                    i += 1
            else:
                i += 1
            segments.append(
                Segment(
                    kind="raw",
                    text="".join(block_lines),
                    meta={"block": "html_comment"},
                )
            )
            continue

        # Thematic break, reference link definition, or table separator row
        if _MD_HR_RE.match(body) or _MD_REF_DEF_RE.match(body) or _MD_TABLE_SEP_RE.match(body):
            segments.append(Segment(kind="raw", text=line, meta={"block": "syntax"}))
            i += 1
            continue

        # Heading, blockquote, or list item: preserve structural prefix
        prefix = ""
        content = body
        for rx in (_MD_HEADING_PREFIX_RE, _MD_QUOTE_PREFIX_RE, _MD_LIST_PREFIX_RE):
            m = rx.match(body)
            if m:
                prefix = m.group(1)
                content = m.group(2)
                break

        if not content.strip():
            segments.append(Segment(kind="raw", text=line, meta={"block": "syntax"}))
            i += 1
            continue

        masked, placeholders = _protect_markdown_inline(content)
        segments.append(
            Segment(
                kind="translatable",
                text=masked,
                prefix=prefix,
                suffix=eol,
                placeholders=placeholders,
                meta={"line": i + 1},
            )
        )
        i += 1

    return StructuredDocument(format="markdown", segments=segments)


# ---------------------------------------------------------------------------
# Subtitle (.srt / .vtt) parser & reconstructor (T955.1.2)
# ---------------------------------------------------------------------------

_SRT_TIMECODE_RE = re.compile(
    r"^\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}(?:\s+.*)?$"
)
_VTT_TIMECODE_RE = re.compile(
    r"^(?:\d{2}:)?\d{2}:\d{2}\.\d{3}\s*-->\s*(?:\d{2}:)?\d{2}:\d{2}\.\d{3}(?:\s+.*)?$"
)


def _extract_subtitles(text: str, fmt: str) -> StructuredDocument:
    """Parse .srt or .vtt preserving cue numbers/IDs, headers, timecodes, and inline tags."""
    lines = text.splitlines(keepends=True)
    segments: list[Segment] = []
    tc_re = _SRT_TIMECODE_RE if fmt == "srt" else _VTT_TIMECODE_RE
    i = 0
    n = len(lines)
    cue_index = 0

    # VTT header / NOTE / STYLE / REGION blocks
    if fmt == "vtt" and n > 0:
        first_body, _ = _split_line_ending(lines[0].lstrip("\ufeff"))
        if first_body.startswith("WEBVTT"):
            header_lines = [lines[0]]
            i = 1
            while i < n:
                b, _ = _split_line_ending(lines[i])
                header_lines.append(lines[i])
                i += 1
                if not b.strip():
                    break
            segments.append(
                Segment(kind="raw", text="".join(header_lines), meta={"block": "vtt_header"})
            )

    while i < n:
        line = lines[i]
        body, _ = _split_line_ending(line)

        if not body.strip():
            segments.append(Segment(kind="raw", text=line, meta={"block": "blank"}))
            i += 1
            continue

        # VTT metadata blocks (NOTE, STYLE, REGION)
        if fmt == "vtt" and (
            body.startswith(("NOTE", "STYLE", "REGION"))
        ):
            block_lines = [line]
            i += 1
            while i < n:
                b, _ = _split_line_ending(lines[i])
                if not b.strip():
                    break
                block_lines.append(lines[i])
                i += 1
            segments.append(
                Segment(kind="raw", text="".join(block_lines), meta={"block": "vtt_meta"})
            )
            continue

        # Cue identifier / number followed by timecode, or direct timecode
        if tc_re.match(body.strip()):
            segments.append(Segment(kind="raw", text=line, meta={"block": "timecode"}))
            i += 1
        elif i + 1 < n and tc_re.match(_split_line_ending(lines[i + 1])[0].strip()):
            segments.append(
                Segment(kind="raw", text=line + lines[i + 1], meta={"block": "cue_header"})
            )
            i += 2
        else:
            segments.append(Segment(kind="raw", text=line, meta={"block": "other"}))
            i += 1
            continue

        # Collect cue payload lines until blank line
        cue_index += 1
        cue_lines: list[str] = []
        while i < n:
            b, _ = _split_line_ending(lines[i])
            if not b.strip():
                break
            cue_lines.append(lines[i])
            i += 1

        if cue_lines:
            # Preserve trailing line ending of the last cue line outside translatable text
            joined = "".join(cue_lines)
            payload, suffix = _split_line_ending(joined)
            masked, placeholders = protect_pattern(payload, _SUBTITLE_TAG_RE, prefix="TAG")
            segments.append(
                Segment(
                    kind="translatable",
                    text=masked,
                    suffix=suffix,
                    placeholders=placeholders,
                    meta={"cue": cue_index},
                )
            )

    return StructuredDocument(format=fmt, segments=segments)


def extract_srt(text: str) -> StructuredDocument:
    return _extract_subtitles(text, "srt")


def extract_vtt(text: str) -> StructuredDocument:
    return _extract_subtitles(text, "vtt")


# ---------------------------------------------------------------------------
# i18n .json parser & reconstructor (T955.1.3)
# ---------------------------------------------------------------------------


def _detect_json_indent(text: str) -> int | str | None:
    for line in text.splitlines()[1:]:
        stripped = line.lstrip(" \t")
        if stripped and stripped != line:
            ws = line[: len(line) - len(stripped)]
            if "\t" in ws:
                return "\t"
            return len(ws)
    return 2


def extract_json(text: str) -> StructuredDocument:
    """Parse an i18n JSON file, extracting string leaf values with placeholder protection."""
    data = json.loads(text)
    indent = _detect_json_indent(text)
    trailing_newline = text.endswith("\n")
    segments: list[Segment] = []

    def _walk(node: Any, path: tuple[str | int, ...]) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, (*path, str(k)))
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, (*path, idx))
        elif isinstance(node, str) and node.strip():
            masked, placeholders = protect_pattern(node, _I18N_PLACEHOLDER_RE, prefix="PH")
            path_label = ".".join(str(p) for p in path)
            segments.append(
                Segment(
                    kind="translatable",
                    text=masked,
                    placeholders=placeholders,
                    meta={"path": path, "path_label": path_label},
                )
            )

    _walk(data, ())
    return StructuredDocument(
        format="json",
        segments=segments,
        meta={
            "root": data,
            "indent": indent,
            "trailing_newline": trailing_newline,
        },
    )


def _set_json_path(root: Any, path: tuple[str | int, ...], value: str) -> Any:
    if not path:
        return value
    curr = root
    for key in path[:-1]:
        curr = curr[key]
    curr[path[-1]] = value
    return root


# ---------------------------------------------------------------------------
# i18n .po (GNU gettext) parser & reconstructor (T955.1.3)
# ---------------------------------------------------------------------------

_PO_QUOTED_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"$')


def _po_unescape(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "t":
                out.append("\t")
            elif nxt == "r":
                out.append("\r")
            elif nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append("\\" + nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _po_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def _format_po_msgstr(keyword: str, value: str, eol: str) -> str:
    if "\n" not in value:
        return f'{keyword} "{_po_escape(value)}"{eol}'
    lines = value.split("\n")
    out = [f'{keyword} ""{eol}']
    for idx, part in enumerate(lines):
        is_last = idx == len(lines) - 1
        if is_last and part == "":
            continue
        suffix = "\\n" if not is_last else ""
        out.append(f'"{_po_escape(part)}{suffix}"{eol}')
    return "".join(out)


def extract_po(text: str) -> StructuredDocument:
    """Parse a GNU gettext .po file, keeping comments/msgid/headers intact and translating msgstr."""
    lines = text.splitlines(keepends=True)
    segments: list[Segment] = []
    i = 0
    n = len(lines)

    current_msgid: str | None = None
    current_msgid_plural: str | None = None

    def _consume_string_block(start_idx: int, first_value: str) -> tuple[str, int, str]:
        raw_chunk = lines[start_idx]
        _, eol = _split_line_ending(lines[start_idx])
        parts = [_po_unescape(first_value)]
        idx = start_idx + 1
        while idx < n:
            b, line_eol = _split_line_ending(lines[idx])
            m = _PO_QUOTED_RE.match(b.strip())
            if not m:
                break
            raw_chunk += lines[idx]
            if line_eol:
                eol = line_eol
            parts.append(_po_unescape(m.group(1)))
            idx += 1
        return "".join(parts), idx, eol or "\n"

    while i < n:
        line = lines[i]
        body, _ = _split_line_ending(line)
        stripped = body.strip()

        if not stripped:
            current_msgid = None
            current_msgid_plural = None
            segments.append(Segment(kind="raw", text=line, meta={"block": "blank"}))
            i += 1
            continue

        if stripped.startswith("#"):
            segments.append(Segment(kind="raw", text=line, meta={"block": "comment"}))
            i += 1
            continue

        m_kw = re.match(r'^(msgctxt|msgid_plural|msgid|msgstr(?:\[\d+\])?)\s+"((?:[^"\\]|\\.)*)"$', stripped)
        if not m_kw:
            segments.append(Segment(kind="raw", text=line, meta={"block": "other"}))
            i += 1
            continue

        kw, first_val = m_kw.group(1), m_kw.group(2)
        full_val, next_i, eol = _consume_string_block(i, first_val)
        raw_text = "".join(lines[i:next_i])

        if kw == "msgid":
            current_msgid = full_val
            segments.append(Segment(kind="raw", text=raw_text, meta={"block": "msgid"}))
        elif kw == "msgid_plural":
            current_msgid_plural = full_val
            segments.append(Segment(kind="raw", text=raw_text, meta={"block": "msgid_plural"}))
        elif kw == "msgctxt":
            segments.append(Segment(kind="raw", text=raw_text, meta={"block": "msgctxt"}))
        elif kw.startswith("msgstr"):
            # Header entry (msgid "") must stay untouched
            if current_msgid == "":
                segments.append(Segment(kind="raw", text=raw_text, meta={"block": "po_header"}))
            else:
                source_str = full_val if full_val else (
                    current_msgid_plural
                    if kw != "msgstr" and kw != "msgstr[0]" and current_msgid_plural
                    else (current_msgid or "")
                )
                if not source_str:
                    segments.append(Segment(kind="raw", text=raw_text, meta={"block": "empty_msgstr"}))
                else:
                    masked, placeholders = protect_pattern(
                        source_str, _I18N_PLACEHOLDER_RE, prefix="PH"
                    )
                    segments.append(
                        Segment(
                            kind="translatable",
                            text=masked,
                            placeholders=placeholders,
                            meta={
                                "po_keyword": kw,
                                "po_eol": eol,
                                "msgid": current_msgid,
                            },
                        )
                    )
        i = next_i

    return StructuredDocument(format="po", segments=segments)


# ---------------------------------------------------------------------------
# Plain text fallback & unified parse / reconstruct / translate API
# ---------------------------------------------------------------------------


def extract_plain_text(text: str) -> StructuredDocument:
    """Split plain text on blank lines while preserving exact separators."""
    if not text:
        return StructuredDocument(format="text", segments=[])
    parts = re.split(r"(\r?\n[ \t]*\r?\n)", text)
    segments: list[Segment] = []
    for part in parts:
        if not part:
            continue
        if not part.strip():
            segments.append(Segment(kind="raw", text=part))
        else:
            segments.append(Segment(kind="translatable", text=part))
    return StructuredDocument(format="text", segments=segments)


def parse_structured_document(
    text: str,
    fmt: str | None = None,
    filename: str | None = None,
) -> StructuredDocument:
    """Parse any supported structured document into a StructuredDocument."""
    resolved = (fmt or detect_format(text, filename)).lower()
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
    trans_segments = doc.translatable_segments
    if len(translations) != len(trans_segments):
        raise ValueError(
            f"expected {len(trans_segments)} translations, got {len(translations)}"
        )

    if doc.format == "json":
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
