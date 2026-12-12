"""T965.1: Privacy-preserving 1-click diagnostic report schema, anonymization filter,
and bounded FIFO ring buffer for device / WebGPU / OPFS / error telemetry."""
from __future__ import annotations

import json
import re
from collections import deque
from datetime import UTC, datetime
from typing import Any

SCHEMA_VERSION = 1
MAX_RING_EVENTS = 50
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
    errors_clean = sanitize_value((recent_errors or [])[-MAX_RING_EVENTS:])

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "privacy": {
            "conversation_excluded": True,
            "tokens_redacted": True,
            "paths_redacted": True,
        },
        "environment": {
            "user_agent": env.get("user_agent", ""),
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
        "recent_errors": errors_clean,
    }
