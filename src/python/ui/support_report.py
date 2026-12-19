"""Support-report redaction, diagnostic ring buffer, rejection classifier, and issue markdown formatter (T3157.1.1)."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final, TypeGuard
from urllib.parse import urlencode

__all__ = [
    "DEFAULT_GITHUB_REPOSITORY",
    "FORBIDDEN_KEYS",
    "MAX_EVENT_MESSAGE_CHARS",
    "MAX_ISSUE_CLIPBOARD_CHARS",
    "MAX_ISSUE_TITLE_CHARS",
    "MAX_ISSUE_URL_CHARS",
    "MAX_RING_BYTES",
    "MAX_RING_EVENTS",
    "SUPPORT_SCHEMA_VERSION",
    "DiagnosticRingBuffer",
    "build_error_issue_payload",
    "build_support_report",
    "clamp_markdown",
    "classify_unhandled_rejection",
    "extract_recent_errors",
    "format_diagnostic_markdown",
    "redact_sensitive_text",
    "sanitize_object",
]

SUPPORT_SCHEMA_VERSION: Final[int] = 1
MAX_RING_EVENTS: Final[int] = 50
MAX_EVENT_MESSAGE_CHARS: Final[int] = 512
MAX_RING_BYTES: Final[int] = 64 * 1024

DEFAULT_GITHUB_REPOSITORY: Final[str] = "takano32/pyodide-llm"
MAX_ISSUE_TITLE_CHARS: Final[int] = 120
MAX_ISSUE_URL_CHARS: Final[int] = 3500
MAX_ISSUE_CLIPBOARD_CHARS: Final[int] = 8000

FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "prompt",
        "prompts",
        "message",
        "messages",
        "conversation",
        "history",
        "user_input",
        "assistant_reply",
        "system_prompt",
        "hf_token",
        "hftoken",
        "auth_token",
        "api_key",
        "apikey",
        "openai_api_key",
        "mcp_token",
        "mcp_secret",
        "access_token",
        "refresh_token",
        "token",
        "credential",
        "credentials",
        "authorization",
        "cookie",
        "password",
        "secret",
    }
)

_VALID_LEVELS: Final[frozenset[str]] = frozenset({"info", "warn", "error", "fatal"})
_HF_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_API_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:Bearer\s+[A-Za-z0-9._-]{8,}|sk-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{10,})\b"
)
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_UNIX_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:file://)?/(?:Users|home|var/folders|tmp|mnt|private)/[^\s\"'`,;)]+"
)
_WIN_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z]:\\(?:Users|Documents|Desktop|Downloads)\\[^\s\"'`,;)]+"
)
_SENSITIVE_QUERY_RE: Final[re.Pattern[str]] = re.compile(
    r"([?&#](?:token|key|secret|prompt|auth|hf_token|hftoken|api_key|apikey|access_token|mcp_token|password)=)[^&#\s]+",
    re.IGNORECASE,
)
_URL_BASIC_AUTH_RE: Final[re.Pattern[str]] = re.compile(
    r"(https?://)([^/@\s:]+:[^/@\s]+)@", re.IGNORECASE
)
_REPO_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def redact_sensitive_text(text: Any, max_chars: int = MAX_EVENT_MESSAGE_CHARS) -> str:
    """Redact tokens, emails, local paths, query secrets, and URL basic auth."""
    out = "" if text is None else str(text)
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", out)
    out = _API_TOKEN_RE.sub("[REDACTED_TOKEN]", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _UNIX_PATH_RE.sub("[REDACTED_PATH]", out)
    out = _WIN_PATH_RE.sub("[REDACTED_PATH]", out)
    out = _SENSITIVE_QUERY_RE.sub(r"\1[REDACTED]", out)
    out = _URL_BASIC_AUTH_RE.sub(r"\1[REDACTED_AUTH]@", out)
    if len(out) > max_chars:
        cut = max(0, max_chars - 3)
        out = f"{out[:cut]}..."
    return out


def _is_any_list(value: Any) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


def _is_any_mapping(value: Any) -> TypeGuard[Mapping[Any, Any]]:
    return isinstance(value, Mapping)


def _is_str_dict(value: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_any_sequence(value: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def sanitize_object(value: Any, depth: int = 0) -> Any:
    """Recursively drop forbidden keys and redact strings up to depth 8."""
    if depth > 8:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if _is_any_list(value):
        return [sanitize_object(item, depth + 1) for item in value[:MAX_RING_EVENTS]]
    if _is_any_mapping(value):
        out: dict[str, Any] = {}
        for key, val in value.items():
            key_str = str(key)
            if key_str.lower() in FORBIDDEN_KEYS:
                continue
            out[key_str] = sanitize_object(val, depth + 1)
        return out
    return redact_sensitive_text(str(value))


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


class DiagnosticRingBuffer:
    """Bounded FIFO diagnostic ring buffer enforcing both event-count and byte limits."""

    def __init__(self, max_events: int = MAX_RING_EVENTS, max_bytes: int = MAX_RING_BYTES) -> None:
        self.max_events = max(1, int(max_events))
        self.max_bytes = max(256, int(max_bytes))
        self._items: deque[tuple[dict[str, str], int]] = deque()
        self._bytes_used = 0

    def push(
        self,
        source: str,
        detail: str,
        level: str = "error",
        code: str | None = None,
        ts: str | None = None,
    ) -> dict[str, str]:
        """Append a redacted diagnostic event, evicting oldest entries to stay bounded."""
        clean_level = level if level in _VALID_LEVELS else "error"
        entry: dict[str, str] = {
            "ts": ts if ts is not None else _utc_now_iso(),
            "source": redact_sensitive_text(source, 64),
            "level": clean_level,
            "detail": redact_sensitive_text(detail),
        }
        if code:
            entry["code"] = redact_sensitive_text(code, 64)
        size = len(json.dumps(entry, separators=(",", ":")).encode("utf-8"))
        while self._items and (len(self._items) >= self.max_events or self._bytes_used + size > self.max_bytes):
            _old, old_bytes = self._items.popleft()
            self._bytes_used -= old_bytes
        self._items.append((entry, size))
        self._bytes_used += size
        return dict(entry)

    def entries(self) -> list[dict[str, str]]:
        """Return shallow copies of all buffered diagnostic events."""
        return [dict(entry) for entry, _size in self._items]

    @property
    def total_bytes(self) -> int:
        return self._bytes_used

    def __len__(self) -> int:
        return len(self._items)


def _safe_record(val: Any) -> dict[str, Any]:
    cleaned = sanitize_object(val if val is not None else {})
    return dict(cleaned) if _is_str_dict(cleaned) else {}


def build_support_report(data: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble a sanitized, versioned diagnostic support report dictionary."""
    timeline_raw = data.get("timeline")
    errors_raw = data.get("recent_errors")
    timeline_seq: list[Any] = list(timeline_raw)[-MAX_RING_EVENTS:] if _is_any_sequence(timeline_raw) else []
    errors_seq: list[Any] = list(errors_raw)[-MAX_RING_EVENTS:] if _is_any_sequence(errors_raw) else []
    generated_at = data.get("generated_at")
    return {
        "schema_version": SUPPORT_SCHEMA_VERSION,
        "generated_at": str(generated_at) if isinstance(generated_at, str) and generated_at else _utc_now_iso(),
        "privacy": {
            "conversation_excluded": True,
            "tokens_redacted": True,
            "paths_redacted": True,
        },
        "environment": _safe_record(data.get("environment")),
        "wasm": _safe_record(data.get("wasm")),
        "webgpu": _safe_record(data.get("webgpu")),
        "opfs": _safe_record(data.get("opfs")),
        "model": _safe_record(data.get("model")),
        "timeline": sanitize_object(timeline_seq),
        "recent_errors": sanitize_object(errors_seq),
    }


_REJECTION_RULES: Final[tuple[tuple[tuple[str, ...], str, str, str, str, str, bool], ...]] = (
    (
        ("quotaexceeded", "storage", "opfs"),
        "storage",
        "Browser storage is full or unavailable. Clear cached models in Storage settings and retry.",
        "ストレージ容量不足またはアクセス制限が発生しました。不要なキャッシュを削除して再試行してください。",
        "Reload",
        "再読み込み",
        False,
    ),
    (
        ("out of memory", "oom", "wasm", "memory"),
        "memory",
        "Memory limit reached. Reload the page or switch to a smaller model.",
        "メモリ上限に達しました。ページを再読み込みするか、より小型のモデルに切り替えてください。",
        "Reload",
        "再読み込み",
        True,
    ),
    (
        ("failed to fetch", "network", "offline"),
        "network",
        "Network error interrupted a background request. Check your connection and retry.",
        "通信エラーにより処理が中断されました。ネットワーク接続を確認して再試行してください。",
        "Dismiss",
        "閉じる",
        False,
    ),
    (
        ("webgpu", "gpudevice", "device lost"),
        "gpu",
        "WebGPU device was lost. Reloading will safely recover or fall back to CPU.",
        "WebGPU デバイスがリセットされました。再読み込みすると安全に復旧（または CPU フォールバック）します。",
        "Reload",
        "再読み込み",
        True,
    ),
)


def classify_unhandled_rejection(reason: Any, locale: str = "ja") -> dict[str, Any]:
    """Classify an unhandled rejection into user-facing recovery guidance (ja/en)."""
    text = "" if reason is None else str(reason)
    lower = text.lower()
    is_en = locale == "en"
    for keywords, category, en_msg, ja_msg, en_label, ja_label, reload_suggested in _REJECTION_RULES:
        if any(kw in lower for kw in keywords):
            return {
                "category": category,
                "message": en_msg if is_en else ja_msg,
                "actionLabel": en_label if is_en else ja_label,
                "reloadSuggested": reload_suggested,
            }
    return {
        "category": "unknown",
        "message": (
            "An unexpected background error occurred. Reload if the page stops responding."
            if is_en
            else "予期しない非同期エラーが発生しました。動作が止まった場合は再読み込みしてください。"
        ),
        "actionLabel": "Reload" if is_en else "再読み込み",
        "reloadSuggested": True,
    }


def extract_recent_errors(
    report: Mapping[str, Any] | None = None,
    fallback_entries: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, str]]:
    """Extract up to 5 sanitized recent error events from a report or ring buffer."""
    raw: Any = report.get("recent_errors") if report is not None else fallback_entries
    if not _is_any_sequence(raw):
        return []
    out: list[dict[str, str]] = []
    for item in list(raw)[-5:]:
        if not _is_any_mapping(item):
            continue
        ts = item["ts"] if isinstance(item.get("ts"), str) else ""
        source = redact_sensitive_text(item["source"], 64) if isinstance(item.get("source"), str) else "unknown"
        level_raw = item.get("level")
        level = level_raw if isinstance(level_raw, str) and level_raw in _VALID_LEVELS else "error"
        detail = redact_sensitive_text(item["detail"], 240) if isinstance(item.get("detail"), str) else ""
        entry: dict[str, str] = {"ts": ts, "source": source, "level": level, "detail": detail}
        if isinstance(item.get("code"), str) and item["code"]:
            entry["code"] = redact_sensitive_text(item["code"], 64)
        out.append(entry)
    return out


def clamp_markdown(text: str, max_chars: int) -> dict[str, Any]:
    """Clamp markdown text to max_chars with a deterministic truncation suffix."""
    limit = max(64, int(max_chars))
    if len(text) <= limit:
        return {"text": text, "truncated": False}
    suffix = "\n... [truncated]"
    cut = max(0, limit - len(suffix))
    return {"text": f"{text[:cut].rstrip()}{suffix}", "truncated": True}


def format_diagnostic_markdown(
    ctx: Mapping[str, Any],
    max_chars: int = MAX_ISSUE_CLIPBOARD_CHARS,
) -> str:
    """Format an anonymized GitHub Issue diagnostic markdown body."""
    category = redact_sensitive_text(ctx.get("category") or "unknown", 32) or "unknown"
    source = redact_sensitive_text(ctx.get("source") or "ui", 64) or "ui"
    code = redact_sensitive_text(ctx["code"], 64) if ctx.get("code") else ""
    message = redact_sensitive_text(ctx.get("errorMessage") or "Unknown error", 512)
    report_raw = ctx.get("report")
    report: Mapping[str, Any] | None = report_raw if _is_any_mapping(report_raw) else None
    model_obj = report.get("model") if report is not None else None
    model_dict: Mapping[str, Any] = model_obj if _is_any_mapping(model_obj) else {}
    model_id_src = ctx.get("modelId") if ctx.get("modelId") is not None else (
        model_dict.get("active_model_id") if isinstance(model_dict.get("active_model_id"), str) else ""
    )
    backend_src = ctx.get("backend") if ctx.get("backend") is not None else (
        model_dict.get("backend") if isinstance(model_dict.get("backend"), str) else ""
    )
    model_id = redact_sensitive_text(model_id_src, 128)
    backend = redact_sensitive_text(backend_src, 64)

    lines: list[str] = [
        "## Error Summary",
        f"- Category: {category}",
        f"- Source: {source}",
    ]
    if code:
        lines.append(f"- Code: {code}")
    lines.extend(
        [
            f"- Message: {message}",
            "",
            "## Environment",
            f"- Model: {model_id or '(none)'}",
            f"- Backend: {backend or '(unknown)'}",
        ]
    )

    if report is not None:
        env_obj = sanitize_object(report.get("environment"))
        if _is_str_dict(env_obj):
            ua = env_obj.get("user_agent")
            if isinstance(ua, str) and ua:
                lines.append(f"- User-Agent: {redact_sensitive_text(ua, 160)}")
            coi = env_obj.get("cross_origin_isolated")
            if isinstance(coi, bool):
                lines.append(f"- Cross-Origin Isolated: {'true' if coi else 'false'}")

    recent = extract_recent_errors(report)
    if recent:
        lines.extend(["", "## Recent Errors"])
        for ev in recent:
            code_tag = f" ({ev['code']})" if ev.get("code") else ""
            lines.append(f"- [{ev['level']}] {ev['source']}{code_tag}: {ev['detail']}")

    if report is not None:
        sanitized_report = sanitize_object(report)
        json_block = json.dumps(sanitized_report, indent=2)
        lines.extend(["", "## Diagnostic JSON", "```json", json_block, "```"])

    return str(clamp_markdown("\n".join(lines), max_chars)["text"])


def build_error_issue_payload(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Build a bounded GitHub issue title, markdown body, and prefilled URL."""
    raw_repo = str(ctx.get("repository") or "").strip()
    repo = raw_repo if _REPO_SLUG_RE.match(raw_repo) else DEFAULT_GITHUB_REPOSITORY
    category = redact_sensitive_text(ctx.get("category") or "unknown", 24) or "unknown"
    summary = re.sub(
        r"[\r\n]+", " ", redact_sensitive_text(ctx.get("errorMessage") or "Unexpected error", 80)
    ).strip()
    raw_title = f"[{category}] {summary}"
    title = (
        f"{raw_title[: MAX_ISSUE_TITLE_CHARS - 3]}..."
        if len(raw_title) > MAX_ISSUE_TITLE_CHARS
        else raw_title
    )

    full_markdown = format_diagnostic_markdown(ctx, MAX_ISSUE_CLIPBOARD_CHARS)
    truncated = full_markdown.endswith("... [truncated]")

    def make_url(body_text: str) -> str:
        return f"https://github.com/{repo}/issues/new?{urlencode({'title': title, 'body': body_text})}"

    url_body = full_markdown
    url = make_url(url_body)
    while len(url) > MAX_ISSUE_URL_CHARS and len(url_body) > 120:
        next_max = max(80, int(len(url_body) * 0.7))
        url_body = str(clamp_markdown(full_markdown, next_max)["text"])
        truncated = True
        url = make_url(url_body)
    if len(url) > MAX_ISSUE_URL_CHARS:
        url = make_url(str(clamp_markdown(url_body, 80)["text"]))
        truncated = True

    return {
        "title": title,
        "markdownBody": full_markdown,
        "url": url,
        "truncated": truncated,
    }
