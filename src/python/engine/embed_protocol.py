"""T950.2.1 / T1226: Python SSOT for the <pyodide-llm-chat> iframe postMessage bridge protocol
and strict origin whitelist + message schema validation."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Literal
from urllib.parse import urlsplit

EMBED_PROTOCOL = "pyodide-llm-embed"
EMBED_PROTOCOL_VERSION = 1

EMBED_MAX_PROMPT_CHARS = 32_768
EMBED_MAX_SYSTEM_PROMPT_CHARS = 8_192
EMBED_MAX_TEXT_CHARS = 65_536
EMBED_MAX_ID_CHARS = 128
EMBED_MAX_MODEL_CHARS = 128
EMBED_MAX_ERROR_CHARS = 2_048
EMBED_MAX_TOKENS_CAP = 32_768

VALID_THEMES = frozenset({"light", "dark", "auto"})
HOST_TO_FRAME_TYPES = frozenset({"prompt", "abort", "config", "ready-ack"})
FRAME_TO_HOST_TYPES = frozenset({"ready", "token", "done", "aborted", "error"})
ALL_MESSAGE_TYPES = HOST_TO_FRAME_TYPES | FRAME_TO_HOST_TYPES

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def normalize_origin(origin: str) -> str:
    """Normalize an origin string to ``scheme://host[:port]``. Returns ``""`` if invalid."""
    if not isinstance(origin, str):
        return ""
    raw = origin.strip()
    if not raw or raw.lower() == "null":
        return ""
    if raw == "*":
        return "*"
    if _CONTROL_CHAR_RE.search(raw):
        return ""
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    if parts.username is not None or parts.password is not None:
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


def _is_positive_int_within_cap(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= EMBED_MAX_TOKENS_CAP
    )


def validate_embed_message(
    payload: Any,
    *,
    direction: Literal["host_to_frame", "frame_to_host"] | None = None,
) -> dict[str, Any]:
    """Validate a structured postMessage envelope for the embed bridge.

    Returns ``{"ok": True, "message": dict}`` (canonical sanitized envelope) on success or
    ``{"ok": False, "code": str, "error": str}`` on malformed input.
    """
    if not isinstance(payload, dict):
        return {"ok": False, "code": "not_object", "error": "Message payload must be a JSON object."}
    if payload.get("protocol") != EMBED_PROTOCOL:
        return {"ok": False, "code": "wrong_protocol", "error": f"Expected protocol {EMBED_PROTOCOL!r}."}
    version = payload.get("version")
    if isinstance(version, bool) or version != EMBED_PROTOCOL_VERSION:
        return {
            "ok": False,
            "code": "unsupported_version",
            "error": f"Unsupported protocol version: {version!r}.",
        }
    msg_type = payload.get("type")
    if not isinstance(msg_type, str) or msg_type not in ALL_MESSAGE_TYPES:
        return {"ok": False, "code": "unknown_type", "error": f"Unknown message type: {msg_type!r}."}

    if direction == "host_to_frame" and msg_type not in HOST_TO_FRAME_TYPES:
        return {
            "ok": False,
            "code": "unexpected_direction",
            "error": f"Message type {msg_type!r} is not allowed from host to frame.",
        }
    if direction == "frame_to_host" and msg_type not in FRAME_TO_HOST_TYPES:
        return {
            "ok": False,
            "code": "unexpected_direction",
            "error": f"Message type {msg_type!r} is not allowed from frame to host.",
        }

    base: dict[str, Any] = {
        "protocol": EMBED_PROTOCOL,
        "version": EMBED_PROTOCOL_VERSION,
        "type": msg_type,
    }

    if msg_type in ("ready", "ready-ack"):
        return {"ok": True, "message": base}

    if msg_type == "prompt":
        req_id = payload.get("id")
        if not isinstance(req_id, str) or not req_id.strip():
            return {"ok": False, "code": "missing_id", "error": "prompt message requires non-empty string id."}
        if len(req_id) > EMBED_MAX_ID_CHARS:
            return {"ok": False, "code": "id_too_long", "error": f"id exceeds {EMBED_MAX_ID_CHARS} characters."}
        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            return {"ok": False, "code": "invalid_prompt", "error": "prompt message requires string prompt."}
        if len(prompt) > EMBED_MAX_PROMPT_CHARS:
            return {
                "ok": False,
                "code": "prompt_too_long",
                "error": f"prompt exceeds {EMBED_MAX_PROMPT_CHARS} characters.",
            }
        model = payload.get("model")
        if model is not None and (not isinstance(model, str) or len(model) > EMBED_MAX_MODEL_CHARS):
            return {
                "ok": False,
                "code": "invalid_model",
                "error": f"model must be a string up to {EMBED_MAX_MODEL_CHARS} characters.",
            }
        system_prompt = payload.get("system_prompt")
        if system_prompt is not None and (
            not isinstance(system_prompt, str) or len(system_prompt) > EMBED_MAX_SYSTEM_PROMPT_CHARS
        ):
            return {
                "ok": False,
                "code": "invalid_system_prompt",
                "error": f"system_prompt must be a string up to {EMBED_MAX_SYSTEM_PROMPT_CHARS} characters.",
            }
        max_tokens = payload.get("max_tokens")
        if max_tokens is not None and not _is_positive_int_within_cap(max_tokens):
            return {
                "ok": False,
                "code": "invalid_max_tokens",
                "error": f"max_tokens must be a positive integer <= {EMBED_MAX_TOKENS_CAP}.",
            }
        out = {**base, "id": req_id, "prompt": prompt}
        if model is not None:
            out["model"] = model
        if system_prompt is not None:
            out["system_prompt"] = system_prompt
        if max_tokens is not None:
            out["max_tokens"] = max_tokens
        return {"ok": True, "message": out}

    if msg_type in ("abort", "aborted"):
        req_id = payload.get("id")
        if not isinstance(req_id, str) or not req_id.strip():
            return {"ok": False, "code": "missing_id", "error": f"{msg_type} message requires non-empty string id."}
        if len(req_id) > EMBED_MAX_ID_CHARS:
            return {"ok": False, "code": "id_too_long", "error": f"id exceeds {EMBED_MAX_ID_CHARS} characters."}
        return {"ok": True, "message": {**base, "id": req_id}}

    if msg_type in ("token", "done"):
        req_id = payload.get("id")
        text = payload.get("text")
        if not isinstance(req_id, str) or not req_id.strip() or not isinstance(text, str):
            return {
                "ok": False,
                "code": f"invalid_{msg_type}",
                "error": f"{msg_type} message requires string id and text.",
            }
        if len(req_id) > EMBED_MAX_ID_CHARS:
            return {"ok": False, "code": "id_too_long", "error": f"id exceeds {EMBED_MAX_ID_CHARS} characters."}
        if len(text) > EMBED_MAX_TEXT_CHARS:
            return {
                "ok": False,
                "code": "text_too_long",
                "error": f"{msg_type} text exceeds {EMBED_MAX_TEXT_CHARS} characters.",
            }
        return {"ok": True, "message": {**base, "id": req_id, "text": text}}

    if msg_type == "error":
        code = payload.get("code")
        message = payload.get("message")
        if not isinstance(code, str) or not isinstance(message, str):
            return {"ok": False, "code": "invalid_error", "error": "error message requires string code and message."}
        if len(code) > EMBED_MAX_ID_CHARS or len(message) > EMBED_MAX_ERROR_CHARS:
            return {"ok": False, "code": "error_too_long", "error": "error payload exceeds length limit."}
        req_id = payload.get("id")
        if req_id is not None and (not isinstance(req_id, str) or len(req_id) > EMBED_MAX_ID_CHARS):
            return {"ok": False, "code": "id_too_long", "error": f"id exceeds {EMBED_MAX_ID_CHARS} characters."}
        out = {**base, "code": code, "message": message}
        if req_id is not None:
            out["id"] = req_id
        return {"ok": True, "message": out}

    # msg_type == "config"
    theme = payload.get("theme")
    if theme is not None and (not isinstance(theme, str) or theme not in VALID_THEMES):
        return {"ok": False, "code": "invalid_theme", "error": "theme must be light, dark, or auto."}
    model = payload.get("model")
    if model is not None and (not isinstance(model, str) or len(model) > EMBED_MAX_MODEL_CHARS):
        return {
            "ok": False,
            "code": "invalid_model",
            "error": f"model must be a string up to {EMBED_MAX_MODEL_CHARS} characters.",
        }
    system_prompt = payload.get("system_prompt")
    if system_prompt is not None and (
        not isinstance(system_prompt, str) or len(system_prompt) > EMBED_MAX_SYSTEM_PROMPT_CHARS
    ):
        return {
            "ok": False,
            "code": "invalid_system_prompt",
            "error": f"system_prompt must be a string up to {EMBED_MAX_SYSTEM_PROMPT_CHARS} characters.",
        }
    max_tokens = payload.get("max_tokens")
    if max_tokens is not None and not _is_positive_int_within_cap(max_tokens):
        return {
            "ok": False,
            "code": "invalid_max_tokens",
            "error": f"max_tokens must be a positive integer <= {EMBED_MAX_TOKENS_CAP}.",
        }
    out = dict(base)
    if model is not None:
        out["model"] = model
    if system_prompt is not None:
        out["system_prompt"] = system_prompt
    if theme is not None:
        out["theme"] = theme
    if max_tokens is not None:
        out["max_tokens"] = max_tokens
    return {"ok": True, "message": out}
