"""T950.2.1: Python SSOT for the <pyodide-llm-chat> iframe postMessage bridge protocol
and strict origin whitelist validation."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

EMBED_PROTOCOL = "pyodide-llm-embed"
EMBED_PROTOCOL_VERSION = 1

HOST_TO_FRAME_TYPES = frozenset({"prompt", "abort", "config", "ready-ack"})
FRAME_TO_HOST_TYPES = frozenset({"ready", "token", "done", "aborted", "error"})
ALL_MESSAGE_TYPES = HOST_TO_FRAME_TYPES | FRAME_TO_HOST_TYPES


def normalize_origin(origin: str) -> str:
    """Normalize an origin string to ``scheme://host[:port]``. Returns ``""`` if invalid."""
    raw = (origin or "").strip()
    if not raw or raw.lower() == "null":
        return ""
    if raw == "*":
        return "*"
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def is_origin_allowed(origin: str, allowed_origins: Iterable[str]) -> bool:
    """T950.2.2 / T950.2.3: Strict origin whitelist check.

    Rejects empty origins, ``"null"``, and non-HTTP(S) schemes. Allows ``"*"`` only when
    explicitly present in ``allowed_origins``.
    """
    norm = normalize_origin(origin)
    if not norm or norm == "*":
        return False
    for entry in allowed_origins:
        allowed = normalize_origin(entry)
        if not allowed:
            continue
        if allowed == "*" or allowed == norm:
            return True
    return False


def validate_embed_message(payload: Any) -> dict[str, Any]:
    """Validate a structured postMessage envelope for the embed bridge.

    Returns ``{"ok": True, "message": dict}`` on success or
    ``{"ok": False, "code": str, "error": str}`` on malformed input.
    """
    if not isinstance(payload, dict):
        return {"ok": False, "code": "not_object", "error": "Message payload must be a JSON object."}
    if payload.get("protocol") != EMBED_PROTOCOL:
        return {"ok": False, "code": "wrong_protocol", "error": f"Expected protocol {EMBED_PROTOCOL!r}."}
    if payload.get("version") != EMBED_PROTOCOL_VERSION:
        return {"ok": False, "code": "unsupported_version", "error": f"Unsupported protocol version: {payload.get('version')!r}."}
    msg_type = payload.get("type")
    if not isinstance(msg_type, str) or msg_type not in ALL_MESSAGE_TYPES:
        return {"ok": False, "code": "unknown_type", "error": f"Unknown message type: {msg_type!r}."}

    if msg_type == "prompt":
        req_id = payload.get("id")
        prompt = payload.get("prompt")
        if not isinstance(req_id, str) or not req_id.strip():
            return {"ok": False, "code": "missing_id", "error": "prompt message requires non-empty string id."}
        if not isinstance(prompt, str):
            return {"ok": False, "code": "invalid_prompt", "error": "prompt message requires string prompt."}
        max_tokens = payload.get("max_tokens")
        if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0):
            return {"ok": False, "code": "invalid_max_tokens", "error": "max_tokens must be a positive integer."}
    elif msg_type in ("abort", "aborted"):
        req_id = payload.get("id")
        if not isinstance(req_id, str) or not req_id.strip():
            return {"ok": False, "code": "missing_id", "error": f"{msg_type} message requires non-empty string id."}
    elif msg_type == "token":
        req_id = payload.get("id")
        text = payload.get("text")
        if not isinstance(req_id, str) or not req_id.strip() or not isinstance(text, str):
            return {"ok": False, "code": "invalid_token", "error": "token message requires string id and text."}
    elif msg_type == "done":
        req_id = payload.get("id")
        text = payload.get("text")
        if not isinstance(req_id, str) or not req_id.strip() or not isinstance(text, str):
            return {"ok": False, "code": "invalid_done", "error": "done message requires string id and text."}
    elif msg_type == "error":
        code = payload.get("code")
        message = payload.get("message")
        if not isinstance(code, str) or not isinstance(message, str):
            return {"ok": False, "code": "invalid_error", "error": "error message requires string code and message."}
    elif msg_type == "config":
        theme = payload.get("theme")
        if theme is not None and theme not in ("light", "dark", "auto"):
            return {"ok": False, "code": "invalid_theme", "error": "theme must be light, dark, or auto."}
        max_tokens = payload.get("max_tokens")
        if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0):
            return {"ok": False, "code": "invalid_max_tokens", "error": "max_tokens must be a positive integer."}

    return {"ok": True, "message": dict(payload)}
