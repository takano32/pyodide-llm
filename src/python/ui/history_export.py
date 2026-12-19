"""Pure Python SSOT for conversation history search, merge, and export formatting (T3157.1.2).

Matches schema version 1 of ``src/python/engine/history.py`` and the browser local store
in ``src/page/history.ts`` without importing ``engine.*`` (keeps ``ui.zip`` standalone and
free of circular imports).
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Final, cast

__all__ = [
    "DEFAULT_TITLE",
    "HISTORY_SCHEMA_VERSION",
    "MAX_AUTO_TITLE_CHARS",
    "ROLE_LABELS",
    "VALID_ROLES",
    "build_history_highlight_segments",
    "find_history_highlight_ranges",
    "format_history_markdown",
    "format_thread_html_metadata",
    "format_thread_markdown",
    "matches_history_query",
    "merge_history_threads",
    "normalize_history_search_text",
    "parse_history_json",
    "search_threads",
    "search_threads_with_highlights",
    "serialize_history_json",
    "title_from_prompt",
]

HISTORY_SCHEMA_VERSION: Final[int] = 1
DEFAULT_TITLE: Final[str] = "New chat"
MAX_AUTO_TITLE_CHARS: Final[int] = 48
VALID_ROLES: Final[frozenset[str]] = frozenset({"user", "assistant", "system"})
ROLE_LABELS: Final[dict[str, str]] = {
    "user": "User",
    "assistant": "Assistant",
    "system": "System",
}

_SMALL_KANA_TO_LARGE: Final[dict[str, str]] = {
    "ぁ": "あ",
    "ぃ": "い",
    "ぅ": "う",
    "ぇ": "え",
    "ぉ": "お",
    "っ": "つ",
    "ゃ": "や",
    "ゅ": "ゆ",
    "ょ": "よ",
    "ゎ": "わ",
    "ゕ": "か",
    "ゖ": "け",
}

_FENCE_BACKTICK_RE: Final[re.Pattern[str]] = re.compile(r"```([A-Za-z0-9_+-]*)[\s\S]*?```")
_FENCE_TILDE_RE: Final[re.Pattern[str]] = re.compile(r"~~~([A-Za-z0-9_+-]*)[\s\S]*?~~~")
_UNCLOSED_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"^(?:```|~~~)([A-Za-z0-9_+-]*)[\s\S]*$", re.MULTILINE)
_MD_LINK_RE: Final[re.Pattern[str]] = re.compile(r"\[([^\]]+)\]\((?:https?://[^)\s]+)\)", re.IGNORECASE)
_BARE_URL_RE: Final[re.Pattern[str]] = re.compile(r"https?://[^\s<>()]+", re.IGNORECASE)
_INLINE_CODE_RE: Final[re.Pattern[str]] = re.compile(r"`([^`]+)`")
_MD_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^\s{0,3}(?:#{1,6}\s+|>+\s*|[-*+]\s+|\d+\.\s+)", re.MULTILINE)
_MD_EMPH_RE: Final[re.Pattern[str]] = re.compile(r"(\*\*|__|~~)")
_WS_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_TRAIL_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"[\s,;:\-]+$")
_ASCII_WORD_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]")


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _truncate_at_clean_boundary(text: str, max_chars: int) -> str:
    limit = max(8, int(max_chars))
    if len(text) <= limit:
        return text
    cut = limit
    last_char = text[cut - 1]
    next_char = text[cut]
    if _ASCII_WORD_CHAR_RE.match(last_char) and _ASCII_WORD_CHAR_RE.match(next_char):
        last_space = text.rfind(" ", 0, cut)
        if last_space >= limit * 4 // 10:
            cut = last_space
    trimmed = _TRAIL_PUNCT_RE.sub("", text[:cut]).strip()
    return f"{trimmed or text[:cut].strip()}…"


def title_from_prompt(text: str, max_chars: int = MAX_AUTO_TITLE_CHARS) -> str:
    """Generate a concise local conversation title from the first user prompt."""
    if not text.strip():
        return DEFAULT_TITLE

    code_lang = ""
    had_fence = False

    def _strip_fence(match: re.Match[str]) -> str:
        nonlocal code_lang, had_fence
        had_fence = True
        lang = match.group(1)
        if not code_lang and lang:
            code_lang = lang.lower()
        return " "

    without_fences = _FENCE_BACKTICK_RE.sub(_strip_fence, text)
    without_fences = _FENCE_TILDE_RE.sub(_strip_fence, without_fences)
    without_fences = _UNCLOSED_FENCE_RE.sub(_strip_fence, without_fences)

    cleaned = _MD_LINK_RE.sub(r"\1", without_fences)
    cleaned = _BARE_URL_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_EMPH_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()

    if not cleaned:
        if had_fence:
            return f"Code ({code_lang})" if code_lang else "Code snippet"
        return DEFAULT_TITLE
    return _truncate_at_clean_boundary(cleaned, max_chars)


def normalize_history_search_text(text: str) -> str:
    """Normalize text for Japanese/ASCII history search (NFKC, lower, katakana->hiragana, small-kana fold)."""
    if not text:
        return ""
    folded = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    for ch in folded:
        code = ord(ch)
        mapped = chr(code - 0x60) if 0x30A1 <= code <= 0x30F6 else ch
        out.append(_SMALL_KANA_TO_LARGE.get(mapped, mapped))
    return "".join(out)


def _is_combining_or_variation(ch: str) -> bool:
    code = ord(ch)
    return (
        code in {0xFF9E, 0xFF9F, 0x3099, 0x309A}
        or 0x0300 <= code <= 0x036F
        or 0xFE00 <= code <= 0xFE0F
    )


def _build_normalized_index_map(text: str) -> tuple[str, list[int], list[int]]:
    norm_chars: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []
    i = 0
    length = len(text)
    while i < length:
        start = i
        i += 1
        while i < length and _is_combining_or_variation(text[i]):
            i += 1
        end = i
        norm_chunk = normalize_history_search_text(text[start:end])
        for ch in norm_chunk:
            norm_chars.append(ch)
            orig_starts.append(start)
            orig_ends.append(end)
    return "".join(norm_chars), orig_starts, orig_ends


def matches_history_query(text: str, query: str) -> bool:
    """Return True when ``text`` matches ``query`` under NFKC/case/kana normalization."""
    norm_query = normalize_history_search_text(query.strip())
    if not norm_query:
        return False
    return norm_query in normalize_history_search_text(text)


def find_history_highlight_ranges(text: str, query: str) -> list[dict[str, int]]:
    """Find original-string ``{start, end}`` ranges matching ``query`` under normalization."""
    if not text:
        return []
    norm_query = normalize_history_search_text(query.strip())
    if not norm_query:
        return []
    normalized, orig_starts, orig_ends = _build_normalized_index_map(text)
    if not normalized:
        return []
    raw_ranges: list[dict[str, int]] = []
    search_from = 0
    q_len = len(norm_query)
    while search_from <= len(normalized) - q_len:
        idx = normalized.find(norm_query, search_from)
        if idx < 0:
            break
        match_end = idx + q_len
        o_start = orig_starts[idx]
        o_end = orig_ends[match_end - 1]
        if o_end > o_start:
            raw_ranges.append({"start": o_start, "end": o_end})
        search_from = match_end

    if len(raw_ranges) <= 1:
        return raw_ranges
    merged: list[dict[str, int]] = []
    for rng in raw_ranges:
        if merged and rng["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], rng["end"])
        else:
            merged.append(rng)
    return merged


def build_history_highlight_segments(text: str, query: str) -> list[dict[str, object]]:
    """Split ``text`` into safe non-HTML ``{text, matched}`` segments for UI rendering."""
    if not text:
        return []
    ranges = find_history_highlight_ranges(text, query)
    if not ranges:
        return [{"text": text, "matched": False}]
    segments: list[dict[str, object]] = []
    cursor = 0
    for rng in ranges:
        start, end = rng["start"], rng["end"]
        if start > cursor:
            segments.append({"text": text[cursor:start], "matched": False})
        segments.append({"text": text[start:end], "matched": True})
        cursor = end
    if cursor < len(text):
        segments.append({"text": text[cursor:], "matched": False})
    return segments


def _require_non_empty_str(mapping: Mapping[str, object], key: str, label: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return val


def _validate_message(raw: object, thread_idx: int, msg_idx: int) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"threads[{thread_idx}].messages[{msg_idx}] must be an object")
    msg = cast("Mapping[object, object]", raw)
    mapping: dict[str, object] = {str(k): v for k, v in msg.items()}
    role = mapping.get("role")
    if not isinstance(role, str) or role not in VALID_ROLES:
        raise ValueError(f"threads[{thread_idx}].messages[{msg_idx}] has invalid role")
    content = mapping.get("content")
    if not isinstance(content, str):
        raise ValueError(f"threads[{thread_idx}].messages[{msg_idx}].content must be a string")
    timestamp = _require_non_empty_str(mapping, "timestamp", f"threads[{thread_idx}].messages[{msg_idx}].timestamp")
    model_id = mapping.get("model_id")
    if model_id is not None and not isinstance(model_id, str):
        raise ValueError(f"threads[{thread_idx}].messages[{msg_idx}].model_id must be a string")
    meta = mapping.get("meta")
    if meta is not None and not isinstance(meta, Mapping):
        raise ValueError(f"threads[{thread_idx}].messages[{msg_idx}].meta must be an object")
    out: dict[str, object] = {"role": role, "content": content, "timestamp": timestamp}
    if isinstance(model_id, str):
        out["model_id"] = model_id
    if isinstance(meta, Mapping):
        meta_map = cast("Mapping[object, object]", meta)
        out["meta"] = {str(k): v for k, v in meta_map.items()}
    return out


def _validate_thread(raw: object, idx: int) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"threads[{idx}] must be an object")
    thread_map = cast("Mapping[object, object]", raw)
    mapping: dict[str, object] = {str(k): v for k, v in thread_map.items()}
    tid = _require_non_empty_str(mapping, "id", f"threads[{idx}].id")
    title = _require_non_empty_str(mapping, "title", f"threads[{idx}].title")
    created_at = _require_non_empty_str(mapping, "created_at", f"threads[{idx}].created_at")
    updated_at = _require_non_empty_str(mapping, "updated_at", f"threads[{idx}].updated_at")
    model_id = mapping.get("model_id")
    if model_id is not None and not isinstance(model_id, str):
        raise ValueError(f"threads[{idx}].model_id must be a string")
    raw_messages = mapping.get("messages")
    if not isinstance(raw_messages, list):
        raise ValueError(f"threads[{idx}].messages must be an array")
    msg_list = cast("list[object]", raw_messages)
    messages = [_validate_message(msg, idx, j) for j, msg in enumerate(msg_list)]
    out: dict[str, object] = {
        "id": tid,
        "title": title,
        "created_at": created_at,
        "updated_at": updated_at,
        "messages": messages,
    }
    if isinstance(model_id, str):
        out["model_id"] = model_id
    return out


def serialize_history_json(
    threads: Sequence[Mapping[str, object]],
    *,
    active_thread_id: str | None = None,
    exported_at: str | None = None,
) -> str:
    """Serialize threads into the shared v1 conversation history JSON schema."""
    payload: dict[str, object] = {
        "schema_version": HISTORY_SCHEMA_VERSION,
        "exported_at": exported_at or _utc_now_iso(),
        "active_thread_id": active_thread_id,
        "threads": [dict(t) for t in threads],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_history_json(raw: str) -> dict[str, object]:
    """Validate and parse a schema-versioned conversation history JSON string."""
    if not raw.strip():
        raise ValueError("history JSON must be a non-empty string")
    try:
        parsed_raw: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid history JSON: {exc.msg}") from exc
    if not isinstance(parsed_raw, dict):
        raise ValueError("history JSON root must be an object")
    parsed = cast("dict[str, object]", parsed_raw)
    version = parsed.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1 or version > HISTORY_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {version}")
    exported_at = _require_non_empty_str(parsed, "exported_at", "exported_at")
    raw_threads = parsed.get("threads")
    if not isinstance(raw_threads, list):
        raise ValueError("threads must be an array")

    seen_ids: set[str] = set()
    threads: list[dict[str, object]] = []
    for i, item in enumerate(cast("list[object]", raw_threads)):
        thread = _validate_thread(item, i)
        tid = str(thread["id"])
        if tid in seen_ids:
            raise ValueError(f"duplicate thread id: {tid}")
        seen_ids.add(tid)
        threads.append(thread)

    raw_active = parsed.get("active_thread_id")
    active_thread_id: str | None = None
    if raw_active is not None:
        if not isinstance(raw_active, str):
            raise ValueError("active_thread_id must be a string or null")
        if raw_active not in seen_ids:
            raise ValueError(f"active_thread_id '{raw_active}' not found in threads")
        active_thread_id = raw_active

    return {
        "schema_version": version,
        "exported_at": exported_at,
        "active_thread_id": active_thread_id,
        "threads": threads,
    }


def _thread_messages(thread: Mapping[str, object]) -> list[Mapping[str, object]]:
    raw = thread.get("messages")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    out: list[Mapping[str, object]] = []
    for item in cast("Sequence[object]", raw):
        if isinstance(item, Mapping):
            item_map = cast("Mapping[object, object]", item)
            out.append({str(k): v for k, v in item_map.items()})
    return out


def format_thread_markdown(thread: Mapping[str, object]) -> str:
    """Format a single conversation thread as Markdown (parity with ``engine.history``)."""
    messages = _thread_messages(thread)
    lines: list[str] = [
        f"# {thread.get('title', DEFAULT_TITLE)}",
        "",
        f"- Created: `{thread.get('created_at', '')}`",
        f"- Updated: `{thread.get('updated_at', '')}`",
    ]
    model_id = thread.get("model_id")
    if isinstance(model_id, str) and model_id:
        lines.append(f"- Model: `{model_id}`")
    lines.append(f"- Messages: {len(messages)}")
    lines.append("")
    for msg in messages:
        role = str(msg.get("role", "user"))
        label = ROLE_LABELS.get(role, role.capitalize())
        msg_model = msg.get("model_id")
        heading = f"## {label} ({msg_model})" if isinstance(msg_model, str) and msg_model and role == "assistant" else f"## {label}"
        lines.extend([heading, f"*{msg.get('timestamp', '')}*", "", str(msg.get("content", "")), ""])
    return "\n".join(lines).rstrip() + "\n"


def format_history_markdown(threads: Sequence[Mapping[str, object]]) -> str:
    """Format multiple conversation threads as Markdown."""
    if not threads:
        return "# Conversation History\n\n_No conversations recorded._\n"
    return "\n\n".join(format_thread_markdown(t).rstrip() for t in threads) + "\n"


def format_thread_html_metadata(thread: Mapping[str, object]) -> dict[str, object]:
    """Return XSS-escaped metadata fields for rendering a thread summary card."""
    messages = _thread_messages(thread)
    raw_title = str(thread.get("title", DEFAULT_TITLE)).strip() or DEFAULT_TITLE
    raw_model = thread.get("model_id")
    safe_model = html.escape(raw_model, quote=True) if isinstance(raw_model, str) and raw_model else ""
    last_preview = ""
    if messages:
        last_content = _WS_RE.sub(" ", str(messages[-1].get("content", ""))).strip()
        last_preview = html.escape(_truncate_at_clean_boundary(last_content, 80), quote=True) if last_content else ""
    return {
        "id": html.escape(str(thread.get("id", "")), quote=True),
        "title": html.escape(raw_title, quote=True),
        "created_at": html.escape(str(thread.get("created_at", "")), quote=True),
        "updated_at": html.escape(str(thread.get("updated_at", "")), quote=True),
        "model_id": safe_model,
        "message_count": len(messages),
        "preview": last_preview,
    }


def _message_signature(msg: Mapping[str, object]) -> str:
    return f"{msg.get('role', '')}\x00{msg.get('timestamp', '')}\x00{msg.get('content', '')}"


def merge_history_threads(
    existing: Sequence[Mapping[str, object]],
    incoming: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Deduplicate and merge incoming threads into existing history."""
    by_id: dict[str, dict[str, object]] = {
        str(t["id"]): {**dict(t), "messages": [dict(m) for m in _thread_messages(t)]}
        for t in existing
    }
    added_count = 0
    updated_count = 0
    skipped_count = 0

    for inc in incoming:
        tid = str(inc["id"])
        inc_msgs = [dict(m) for m in _thread_messages(inc)]
        prev = by_id.get(tid)
        if prev is None:
            by_id[tid] = {**dict(inc), "messages": inc_msgs}
            added_count += 1
            continue

        prev_msgs = [dict(m) for m in _thread_messages(prev)]
        seen = {_message_signature(m) for m in prev_msgs}
        new_msgs: list[dict[str, object]] = []
        for msg in inc_msgs:
            sig = _message_signature(msg)
            if sig not in seen:
                seen.add(sig)
                new_msgs.append(msg)

        inc_updated = str(inc.get("updated_at", ""))
        prev_updated = str(prev.get("updated_at", ""))
        incoming_is_newer = inc_updated > prev_updated
        if not new_msgs and not incoming_is_newer:
            skipped_count += 1
            continue

        combined = sorted(prev_msgs + new_msgs, key=lambda m: str(m.get("timestamp", "")))
        prev_created = str(prev.get("created_at", ""))
        inc_created = str(inc.get("created_at", ""))
        merged_model = (
            inc.get("model_id") or prev.get("model_id")
            if incoming_is_newer
            else prev.get("model_id") or inc.get("model_id")
        )
        updated_thread: dict[str, object] = {
            "id": prev["id"],
            "title": inc.get("title") if incoming_is_newer else prev.get("title"),
            "created_at": prev_created if prev_created <= inc_created else inc_created,
            "updated_at": inc_updated if incoming_is_newer else prev_updated,
            "messages": combined,
        }
        if isinstance(merged_model, str) and merged_model:
            updated_thread["model_id"] = merged_model
        by_id[tid] = updated_thread
        updated_count += 1

    merged = sorted(by_id.values(), key=lambda t: str(t.get("updated_at", "")), reverse=True)
    return {
        "merged": merged,
        "added_count": added_count,
        "updated_count": updated_count,
        "skipped_count": skipped_count,
    }


def search_threads(
    threads: Sequence[Mapping[str, object]],
    query: str,
) -> list[dict[str, object]]:
    """Filter threads whose title or messages match ``query`` under normalization."""
    norm_q = normalize_history_search_text(query.strip())
    if not norm_q:
        return [dict(t) for t in threads]
    out: list[dict[str, object]] = []
    for thread in threads:
        if norm_q in normalize_history_search_text(str(thread.get("title", ""))):
            out.append(dict(thread))
            continue
        if any(norm_q in normalize_history_search_text(str(m.get("content", ""))) for m in _thread_messages(thread)):
            out.append(dict(thread))
    return out


def search_threads_with_highlights(
    threads: Sequence[Mapping[str, object]],
    query: str,
) -> list[dict[str, object]]:
    """Filter threads and return safe title highlight segments and matched message counts."""
    clean_q = query.strip()
    hits = search_threads(threads, clean_q)
    return [
        {
            "thread": thread,
            "title_segments": build_history_highlight_segments(str(thread.get("title", "")), clean_q),
            "matched_message_count": (
                sum(1 for m in _thread_messages(thread) if matches_history_query(str(m.get("content", "")), clean_q))
                if clean_q
                else 0
            ),
        }
        for thread in hits
    ]
