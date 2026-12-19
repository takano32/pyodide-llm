"""engine/structured_doc.py (T955, T1196, T2827): structured document translation and config path chunking.

Facade module combining format detection & placeholder types (`structured_doc_types`),
glossary parsing & term protection (`structured_doc_glossary`), format-specific parsers
(`structured_doc_parsers`), document reconstruction / translation orchestration, and
path-hierarchy preserving JSON/YAML config chunking (`chunk_config_paths`).
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any, cast

from engine.structured_doc_glossary import (
    apply_glossary_post,
    format_glossary_prompt,
    parse_glossary,
    pre_replace_glossary,
)
from engine.structured_doc_parsers import (
    extract_json,
    extract_markdown,
    extract_plain_text,
    extract_po,
    extract_srt,
    extract_vtt,
    format_po_msgstr,
    set_json_path,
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
    "chunk_config_paths",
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
_CONFIG_FORMATS: tuple[str, ...] = ("auto", "json", "yaml", "yml")


def _strip_yaml_comment(line: str) -> str:
    in_single, in_double, escaped = False, False, False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("", "null", "~", "Null", "NULL"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        if val[0] == '"':
            try:
                return json.loads(val)
            except json.JSONDecodeError:
                return val[1:-1]
        return val[1:-1].replace("''", "'")
    if (val.startswith("[") and val.endswith("]")) or (val.startswith("{") and val.endswith("}")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                return [_parse_yaml_scalar(item) for item in inner.split(",")] if inner else []
            raise ValueError(f"invalid inline YAML collection: {val!r}") from None
    for parser in (int, float):
        try:
            return parser(val)
        except ValueError:
            pass
    return val


def _split_yaml_key_value(content: str) -> tuple[str, str] | None:
    in_single, in_double, escaped = False, False, False
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            rest = content[idx + 1 :]
            if rest == "" or rest[0].isspace():
                key = content[:idx].strip()
                if len(key) >= 2 and key[0] == key[-1] and key[0] in ('"', "'"):
                    key = key[1:-1]
                return key, rest.strip()
    return None


def _parse_simple_yaml(text: str) -> Any:
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]:
            raise ValueError("tabs are not allowed for YAML indentation")
        cleaned = _strip_yaml_comment(raw_line)
        stripped = cleaned.strip()
        if not stripped or stripped in ("---", "..."):
            continue
        tokens.append((len(cleaned) - len(cleaned.lstrip(" ")), stripped))
    if not tokens:
        return None

    def parse_block(index: int, min_indent: int) -> tuple[Any, int]:
        if index >= len(tokens) or tokens[index][0] < min_indent:
            return None, index
        first_indent, first_content = tokens[index]
        if first_content == "-" or first_content.startswith("- "):
            items: list[Any] = []
            while index < len(tokens):
                indent, content = tokens[index]
                if indent < first_indent or not (content == "-" or content.startswith("- ")):
                    break
                if indent > first_indent:
                    raise ValueError(f"unexpected indentation in YAML list at: {content!r}")
                after_dash = content[1:].strip() if content.startswith("- ") else ""
                index += 1
                if not after_dash:
                    child, index = parse_block(index, first_indent + 1)
                    items.append(child)
                    continue
                kv = _split_yaml_key_value(after_dash)
                if kv is None:
                    items.append(_parse_yaml_scalar(after_dash))
                    continue
                key, val_str = kv
                if not key:
                    raise ValueError(f"empty key in YAML list mapping: {content!r}")
                item_map: dict[str, Any] = {}
                if val_str == "":
                    item_map[key], index = parse_block(index, first_indent + 2)
                else:
                    item_map[key] = _parse_yaml_scalar(val_str)
                while index < len(tokens) and tokens[index][0] > first_indent:
                    sub_indent, sub_content = tokens[index]
                    sub_kv = _split_yaml_key_value(sub_content)
                    if sub_kv is None:
                        raise ValueError(f"expected mapping entry in YAML list item: {sub_content!r}")
                    sub_key, sub_val = sub_kv
                    index += 1
                    if sub_val == "":
                        item_map[sub_key], index = parse_block(index, sub_indent + 1)
                    else:
                        item_map[sub_key] = _parse_yaml_scalar(sub_val)
                items.append(item_map)
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(tokens):
            indent, content = tokens[index]
            if indent < first_indent or content == "-" or content.startswith("- "):
                break
            if indent > first_indent:
                raise ValueError(f"unexpected indentation in YAML mapping at: {content!r}")
            kv = _split_yaml_key_value(content)
            if kv is None:
                raise ValueError(f"invalid YAML mapping line (expected 'key: value'): {content!r}")
            key, val_str = kv
            if not key:
                raise ValueError(f"empty key in YAML mapping: {content!r}")
            index += 1
            if val_str == "":
                if index < len(tokens) and (
                    tokens[index][0] > indent
                    or (
                        tokens[index][0] == indent
                        and (tokens[index][1] == "-" or tokens[index][1].startswith("- "))
                    )
                ):
                    child_min = indent + 1 if tokens[index][0] > indent else indent
                    mapping[key], index = parse_block(index, child_min)
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_yaml_scalar(val_str)
        return mapping, index

    parsed, next_idx = parse_block(0, 0)
    if next_idx < len(tokens):
        raise ValueError(f"unexpected trailing YAML content at: {tokens[next_idx][1]!r}")
    return parsed


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and ("\n" in value or "\r" in value):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _flatten_config_paths(node: Any, prefix: str = "") -> list[tuple[str, str]]:
    if isinstance(node, dict):
        if not node:
            return [(prefix, "{}")] if prefix else []
        pairs: list[tuple[str, str]] = []
        for key, value in cast(dict[Any, Any], node).items():
            child_path = f"{prefix}.{key}" if prefix else str(key)
            pairs.extend(_flatten_config_paths(value, child_path))
        return pairs
    if isinstance(node, list):
        if not node:
            return [(prefix, "[]")] if prefix else []
        pairs = []
        for idx, item in enumerate(cast(list[Any], node)):
            child_path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            pairs.extend(_flatten_config_paths(item, child_path))
        return pairs
    return [(prefix or "$", _format_scalar(node))]


def chunk_config_paths(text: str, *, fmt: str = "auto", max_chars: int = 800) -> list[str]:
    """Flatten and chunk JSON/YAML config documents while preserving `a.b.c` paths."""
    if not isinstance(cast(object, text), str):
        raise TypeError("text must be a str")
    if not isinstance(cast(object, fmt), str):
        raise TypeError("fmt must be a str")
    if isinstance(max_chars, bool) or not isinstance(cast(object, max_chars), int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive int")
    resolved_fmt = fmt.strip().lower()
    if resolved_fmt not in _CONFIG_FORMATS:
        raise ValueError(f"unsupported config format: {fmt!r}; expected one of {_CONFIG_FORMATS}")
    stripped = text.strip()
    if not stripped:
        return []
    if resolved_fmt == "json" or (resolved_fmt == "auto" and stripped.startswith(("{", "["))):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON config: {exc}") from exc
    else:
        parsed = _parse_simple_yaml(text)
    if parsed is None:
        return []
    flat_pairs = _flatten_config_paths(parsed)
    if not flat_pairs:
        return []

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    for key_path, val_str in flat_pairs:
        line = f"{key_path}: {val_str}"
        if len(line) <= max_chars:
            added_len = len(line) if not current_lines else len(line) + 1
            if current_lines and current_len + added_len > max_chars:
                chunks.append("\n".join(current_lines))
                current_lines, current_len = [line], len(line)
            else:
                current_lines.append(line)
                current_len += added_len
            continue
        if current_lines:
            chunks.append("\n".join(current_lines))
            current_lines, current_len = [], 0
        prefix = f"{key_path}: "
        avail = max(1, max_chars - len(prefix))
        chunks.extend(f"{prefix}{val_str[offset : offset + avail]}" for offset in range(0, len(val_str), avail))
    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def parse_structured_document(
    text: str,
    fmt: str | None = None,
    filename: str | None = None,
) -> StructuredDocument:
    """Parse any supported structured document into a StructuredDocument."""
    if not isinstance(cast(object, text), str):
        raise TypeError("text must be a str")
    if fmt is not None:
        if not isinstance(cast(object, fmt), str):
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
    if not isinstance(cast(object, doc), StructuredDocument):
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
            root = set_json_path(root, seg.meta["path"], restored)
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
                out_parts.append(format_po_msgstr(kw, restored, eol))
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
