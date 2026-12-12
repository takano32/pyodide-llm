"""T965.1: Privacy-preserving 1-click diagnostic report schema, anonymization filter,
and bounded FIFO ring buffer for device / WebGPU / OPFS / error telemetry."""
from __future__ import annotations

import json
import re
from collections import deque
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "DiagnosticRingBuffer",
    "FORBIDDEN_CONTENT_KEYS",
    "MAX_EVENT_MESSAGE_CHARS",
    "MAX_RING_BYTES",
    "MAX_RING_EVENTS",
    "RECENT_TIMELINE_LIMIT",
    "SCHEMA_VERSION",
    "build_support_report",
    "format_support_report_markdown",
    "parse_browser_ua",
    "recent_events_timeline",
    "redact_sensitive_text",
    "sanitize_value",
    "summarize_gpu_adapter",
]

SCHEMA_VERSION = 1
MAX_RING_EVENTS = 50
RECENT_TIMELINE_LIMIT = 10
MAX_EVENT_MESSAGE_CHARS = 512
MAX_RING_BYTES = 64 * 1024

FORBIDDEN_CONTENT_KEYS = frozenset(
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
        "api_key",
        "apikey",
        "openai_api_key",
        "mcp_token",
        "mcp_secret",
        "access_token",
        "refresh_token",
        "auth_token",
        "token",
        "credential",
        "credentials",
        "authorization",
        "cookie",
        "password",
        "secret",
    }
)

_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_API_TOKEN_RE = re.compile(r"\b(?:Bearer\s+[A-Za-z0-9._\-]{8,}|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_UNIX_PATH_RE = re.compile(r"(?:file://)?/(?:Users|home|var/folders|tmp|mnt|private)/[^\s\"'`,;)]+")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:Users|Documents|Desktop|Downloads)\\[^\s\"'`,;)]+")
_SENSITIVE_QUERY_RE = re.compile(
    r"([?&#](?:token|key|secret|prompt|auth|hf_token|hftoken|api_key|apikey|access_token|mcp_token|password)=)[^&#\s]+",
    re.IGNORECASE,
)
_URL_BASIC_AUTH_RE = re.compile(r"(https?://)([^/@\s:]+:[^/@\s]+)@", re.IGNORECASE)


def redact_sensitive_text(text: str, *, max_chars: int = MAX_EVENT_MESSAGE_CHARS) -> str:
    """T965.1.2: Strip HF tokens, API keys, emails, local paths, and sensitive query params."""
    out = str(text or "")
    out = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", out)
    out = _API_TOKEN_RE.sub("[REDACTED_TOKEN]", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _UNIX_PATH_RE.sub("[REDACTED_PATH]", out)
    out = _WIN_PATH_RE.sub("[REDACTED_PATH]", out)
    out = _SENSITIVE_QUERY_RE.sub(r"\1[REDACTED]", out)
    out = _URL_BASIC_AUTH_RE.sub(r"\1[REDACTED_AUTH]@", out)
    if len(out) > max_chars:
        out = out[: max_chars - 3] + "..."
    return out


def sanitize_value(value: Any, *, depth: int = 0) -> Any:
    """Recursively strip forbidden conversation/secret keys and redact strings."""
    if depth > 8:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if key.lower() in FORBIDDEN_CONTENT_KEYS:
                continue
            cleaned[key] = sanitize_value(v, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_value(item, depth=depth + 1) for item in value[:MAX_RING_EVENTS]]
    return redact_sensitive_text(str(value))


class DiagnosticRingBuffer:
    """T965.1.3: Bounded FIFO ring buffer enforcing both max event count (50) and byte budget (64 KiB)."""

    def __init__(self, *, max_events: int = MAX_RING_EVENTS, max_bytes: int = MAX_RING_BYTES) -> None:
        if max_events <= 0 or max_bytes <= 0:
            raise ValueError("max_events and max_bytes must be positive.")
        self.max_events = max_events
        self.max_bytes = max_bytes
        self._items: deque[tuple[dict[str, Any], int]] = deque()
        self._total_bytes = 0

    def push(self, source: str, detail: str, *, level: str = "error", code: str | None = None, ts: str | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ts": ts or datetime.now(UTC).isoformat(timespec="milliseconds"),
            "source": redact_sensitive_text(source, max_chars=64),
            "level": level if level in ("info", "warn", "error", "fatal") else "error",
            "detail": redact_sensitive_text(detail),
        }
        if code:
            entry["code"] = redact_sensitive_text(code, max_chars=64)
        size = len(json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        while self._items and (len(self._items) >= self.max_events or self._total_bytes + size > self.max_bytes):
            _, old_size = self._items.popleft()
            self._total_bytes -= old_size
        self._items.append((entry, size))
        self._total_bytes += size
        return entry

    def entries(self) -> list[dict[str, Any]]:
        return [dict(item) for item, _ in self._items]

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._items)



def parse_browser_ua(user_agent: str) -> dict[str, str]:
    """T1453: Extract normalized browser name/version and OS family from a sanitized UA string."""
    ua = redact_sensitive_text(str(user_agent or "").strip(), max_chars=256)
    browser = "unknown"
    for name, pattern in (
        ("Edge", r"Edg(?:A|iOS)?/([0-9.]+)"),
        ("Chrome", r"(?:Chrome|CriOS)/([0-9.]+)"),
        ("Firefox", r"(?:Firefox|FxiOS)/([0-9.]+)"),
        ("Safari", r"Version/([0-9.]+).*Safari/"),
    ):
        m = re.search(pattern, ua)
        if m:
            browser = f"{name} {m.group(1)}"
            break

    os_name = "unknown"
    if re.search(r"iPhone|iPad|iPod", ua, re.IGNORECASE):
        os_name = "iOS"
    elif re.search(r"Android", ua, re.IGNORECASE):
        os_name = "Android"
    elif re.search(r"CrOS", ua):
        os_name = "ChromeOS"
    elif re.search(r"Mac OS X|Macintosh", ua, re.IGNORECASE):
        os_name = "macOS"
    elif re.search(r"Windows", ua, re.IGNORECASE):
        os_name = "Windows"
    elif re.search(r"Linux", ua, re.IGNORECASE):
        os_name = "Linux"

    return {"browser": browser, "os": os_name, "raw": ua}


def summarize_gpu_adapter(webgpu: dict[str, Any] | None) -> dict[str, Any]:
    """T1453: Normalize WebGPU adapter metadata into a compact, bug-report-ready summary."""
    gpu = sanitize_value(webgpu or {}) if isinstance(webgpu, dict) else {}
    available = bool(gpu.get("available", False))
    info = gpu.get("adapter_info")
    info_dict = info if isinstance(info, dict) else {}
    vendor = str(info_dict.get("vendor") or "").strip()
    architecture = str(info_dict.get("architecture") or "").strip()
    device = str(info_dict.get("device") or "").strip()
    description = str(info_dict.get("description") or gpu.get("adapter") or "").strip()
    is_fallback = bool(info_dict.get("isFallbackAdapter") or gpu.get("fallback") or False)

    parts = [p for p in (vendor, architecture, device or description) if p]
    if not parts and description:
        parts = [description]
    label = " / ".join(dict.fromkeys(parts)) if parts else ("unavailable" if not available else "unknown")
    if is_fallback and label != "unavailable":
        label = f"{label} (fallback)"

    return {
        "available": available,
        "vendor": vendor,
        "architecture": architecture,
        "device": device,
        "description": description,
        "is_fallback": is_fallback,
        "label": label,
    }


def recent_events_timeline(
    timeline: list[dict[str, Any]] | None,
    *,
    limit: int = RECENT_TIMELINE_LIMIT,
) -> list[dict[str, Any]]:
    """T1453: Return the most recent N (default 10) sanitized internal events in chronological order."""
    if limit <= 0 or not timeline:
        return []
    raw_slice = list(timeline)[-limit:]
    out: list[dict[str, Any]] = []
    for item in raw_slice:
        clean = sanitize_value(item)
        if not isinstance(clean, dict):
            out.append({"ts": "", "source": "internal", "level": "info", "detail": redact_sensitive_text(str(clean))})
            continue
        level = str(clean.get("level") or "info").lower()
        if level not in ("info", "warn", "error", "fatal"):
            level = "info"
        entry: dict[str, Any] = {
            "ts": str(clean.get("ts") or ""),
            "source": redact_sensitive_text(str(clean.get("source") or "internal"), max_chars=64),
            "level": level,
            "detail": redact_sensitive_text(str(clean.get("detail") or clean.get("event") or "")),
        }
        if clean.get("code"):
            entry["code"] = redact_sensitive_text(str(clean["code"]), max_chars=64)
        out.append(entry)
    return out


def format_support_report_markdown(report: dict[str, Any]) -> str:
    """T1453: Render a concise Markdown bug-report block with browser UA, GPU adapter, and last 10 events."""
    env = report.get("environment") if isinstance(report.get("environment"), dict) else {}
    gpu = report.get("webgpu") if isinstance(report.get("webgpu"), dict) else {}
    adapter_summary = gpu.get("adapter_summary") if isinstance(gpu.get("adapter_summary"), dict) else summarize_gpu_adapter(gpu)
    browser = env.get("browser") or parse_browser_ua(str(env.get("user_agent") or "")).get("browser", "unknown")
    os_name = env.get("os") or parse_browser_ua(str(env.get("user_agent") or "")).get("os", "unknown")
    raw_ua = env.get("user_agent") or "unknown"

    events = report.get("recent_timeline")
    if not isinstance(events, list):
        events = recent_events_timeline(report.get("timeline") if isinstance(report.get("timeline"), list) else [])

    lines = [
        "### Diagnostic Summary",
        f"- **Browser / OS**: {browser} ({os_name})",
        f"- **User-Agent**: `{raw_ua}`",
        f"- **GPU Adapter**: {adapter_summary.get('label', 'unknown')}",
        f"- **Recent Internal Events ({len(events)} / max {RECENT_TIMELINE_LIMIT})**:",
    ]
    if not events:
        lines.append("  - (none)")
    else:
        for ev in events:
            ts = ev.get("ts") or "-"
            lvl = str(ev.get("level") or "info").upper()
            src = ev.get("source") or "internal"
            code = f" [{ev['code']}]" if ev.get("code") else ""
            detail = ev.get("detail") or ""
            lines.append(f"  - `{ts}` [{lvl}] `{src}`{code}: {detail}")
    return "\n".join(lines)


def build_support_report(
    *,
    environment: dict[str, Any] | None = None,
    wasm: dict[str, Any] | None = None,
    webgpu: dict[str, Any] | None = None,
    opfs: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
    timeline: list[dict[str, Any]] | None = None,
    recent_errors: list[dict[str, Any]] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """T965.1.1: Build a schema-valid, fully anonymized support diagnostic report."""
    env = sanitize_value(environment or {})
    wasm_clean = sanitize_value(wasm or {})
    gpu_clean = sanitize_value(webgpu or {})
    opfs_clean = sanitize_value(opfs or {})
    model_clean = sanitize_value(model or {})
    timeline_clean = sanitize_value((timeline or [])[-MAX_RING_EVENTS:])
    recent_timeline = recent_events_timeline(timeline_clean, limit=RECENT_TIMELINE_LIMIT)
    errors_clean = sanitize_value((recent_errors or [])[-MAX_RING_EVENTS:])
    ua_info = parse_browser_ua(str(env.get("user_agent", "")))
    adapter_summary = summarize_gpu_adapter(gpu_clean)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "privacy": {
            "conversation_excluded": True,
            "tokens_redacted": True,
            "paths_redacted": True,
        },
        "environment": {
            "user_agent": ua_info["raw"],
            "browser": ua_info["browser"],
            "os": ua_info["os"],
            "platform": env.get("platform", ""),
            "cross_origin_isolated": bool(env.get("cross_origin_isolated", False)),
            "hardware_concurrency": env.get("hardware_concurrency"),
            "device_memory_gb": env.get("device_memory_gb"),
        },
        "wasm": {
            "simd": bool(wasm_clean.get("simd", False)),
            "threads": bool(wasm_clean.get("threads", False)),
            "memory64": bool(wasm_clean.get("memory64", False)),
        },
        "webgpu": {
            "available": bool(gpu_clean.get("available", False)),
            "adapter_info": gpu_clean.get("adapter_info", {}),
            "adapter_summary": adapter_summary,
            "limits": gpu_clean.get("limits", {}),
        },
        "opfs": {
            "supported": bool(opfs_clean.get("supported", False)),
            "usage_bytes": opfs_clean.get("usage_bytes"),
            "quota_bytes": opfs_clean.get("quota_bytes"),
            "kept_model_count": opfs_clean.get("kept_model_count"),
        },
        "model": {
            "active_model_id": model_clean.get("active_model_id", ""),
            "backend": model_clean.get("backend", ""),
        },
        "timeline": timeline_clean,
        "recent_timeline": recent_timeline,
        "recent_errors": errors_clean,
    }
