"""engine/structured_doc_parsers.py (T1196): format-specific extractors for Markdown, SRT/VTT, JSON, PO, and text."""

from __future__ import annotations

import json
import re
from typing import Any, cast

from engine.structured_doc_types import (
    I18N_PLACEHOLDER_RE,
    SUBTITLE_TAG_RE,
    Segment,
    StructuredDocument,
    make_token,
    protect_pattern,
)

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
        token = make_token("MD", counter)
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
            masked, placeholders = protect_pattern(payload, SUBTITLE_TAG_RE, prefix="TAG")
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
            node_dict = cast(dict[Any, Any], node)
            for k, v in node_dict.items():
                _walk(v, (*path, str(k)))
        elif isinstance(node, list):
            node_list = cast(list[Any], node)
            for idx, v in enumerate(node_list):
                _walk(v, (*path, idx))
        elif isinstance(node, str) and node.strip():
            masked, placeholders = protect_pattern(node, I18N_PLACEHOLDER_RE, prefix="PH")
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


def set_json_path(root: Any, path: tuple[str | int, ...], value: str) -> Any:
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


def format_po_msgstr(keyword: str, value: str, eol: str) -> str:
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
                        source_str, I18N_PLACEHOLDER_RE, prefix="PH"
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

from engine.structured_doc_tables import chunk_delimited_table as chunk_delimited_table

_set_json_path = set_json_path
_format_po_msgstr = format_po_msgstr
