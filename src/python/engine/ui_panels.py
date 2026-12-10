"""T974.2: Canonical Python async panel logic & XSS-safe I/O formatters.

Unifies business logic for async UI panels: support-report, checkpoint-transfer
manifests, OpenAI-compatible request/response shaping, presets/history/branches
serialization, and strict HTML/XSS escaping boundaries.
"""
from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

_DANGEROUS_URI_RE = re.compile(r"^\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)", re.IGNORECASE)


def sanitize_display_text(text: str) -> str:
    """Escape HTML special characters to prevent XSS in DOM handoff."""
    return html.escape(str(text), quote=True)


def sanitize_href(url: str) -> str:
    """Reject javascript:/vbscript:/data:text/html URIs; return safe URL or '#'."""
    s = str(url).strip()
    if not s or _DANGEROUS_URI_RE.match(s):
        return "#"
    return s


def build_support_report(
    *,
    model_id: str,
    backend: str,
    pyodide_version: str,
    user_agent: str = "",
    error: str = "",
    timings_ms: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Generate a redacted, structured support report payload."""
    return {
        "schema": "pyodide-llm.support-report.v1",
        "model_id": sanitize_display_text(model_id),
        "backend": sanitize_display_text(backend),
        "pyodide_version": sanitize_display_text(pyodide_version),
        "user_agent": sanitize_display_text(user_agent)[:256],
        "error": sanitize_display_text(error)[:1024],
        "timings_ms": {str(k): round(float(v), 2) for k, v in (timings_ms or {}).items()},
    }


def build_openai_chat_request(
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    temperature: float = 0.7,
    max_tokens: int = 512,
    stream: bool = True,
) -> dict[str, Any]:
    """Build a normalized OpenAI-compatible /v1/chat/completions request body."""
    cleaned = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    return {
        "model": str(model),
        "messages": cleaned,
        "temperature": max(0.0, min(2.0, float(temperature))),
        "max_tokens": max(1, int(max_tokens)),
        "stream": bool(stream),
    }


def export_history_json(
    conversations: Sequence[Mapping[str, Any]],
    *,
    presets: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Serialize conversation history, branches, and presets deterministically."""
    payload = {
        "version": 1,
        "conversations": [dict(c) for c in conversations],
        "presets": [dict(p) for p in presets],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def validate_checkpoint_transfer_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an exported/imported checkpoint transfer manifest."""
    required = ("model_id", "dtype", "total_bytes")
    missing = [k for k in required if k not in manifest]
    if missing:
        raise ValueError(f"Missing checkpoint transfer fields: {', '.join(missing)}")
    total_bytes = int(manifest["total_bytes"])
    if total_bytes <= 0:
        raise ValueError("total_bytes must be positive")
    return {
        "model_id": str(manifest["model_id"]),
        "dtype": str(manifest["dtype"]),
        "total_bytes": total_bytes,
        "shards": int(manifest.get("shards", 1)),
    }
