"""T950.2.1 / T950.3 / T1226: Unit and cross-language schema contract tests for embed_protocol."""

from __future__ import annotations

import re
from pathlib import Path

from engine.embed_protocol import (
    EMBED_MAX_ERROR_CHARS,
    EMBED_MAX_ID_CHARS,
    EMBED_MAX_MODEL_CHARS,
    EMBED_MAX_PROMPT_CHARS,
    EMBED_MAX_SYSTEM_PROMPT_CHARS,
    EMBED_MAX_TEXT_CHARS,
    EMBED_MAX_TOKENS_CAP,
    EMBED_PROTOCOL,
    EMBED_PROTOCOL_VERSION,
    is_origin_allowed,
    normalize_origin,
    validate_embed_message,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_origin_normalization_and_strict_whitelist() -> None:
    assert normalize_origin("https://Example.COM:443/path?x=1") == "https://example.com:443"
    assert normalize_origin("http://localhost:8080/") == "http://localhost:8080"
    assert normalize_origin("null") == ""
    assert normalize_origin("javascript:alert(1)") == ""
    assert normalize_origin("") == ""
    # Control characters and embedded credentials must be rejected
    assert normalize_origin("https://user:pass@example.com") == ""
    assert normalize_origin("https://example.com\r\nX-Injected: 1") == ""
    assert normalize_origin("https://example.com\x00") == ""

    allowed = ["https://docs.example.com", "http://localhost:8080"]
    assert is_origin_allowed("https://docs.example.com", allowed) is True
    assert is_origin_allowed("HTTPS://DOCS.EXAMPLE.COM/", allowed) is True
    assert is_origin_allowed("http://localhost:8080", allowed) is True
    # Strict mismatches rejected
    assert is_origin_allowed("https://evil.example.com", allowed) is False
    assert is_origin_allowed("http://docs.example.com", allowed) is False
    assert is_origin_allowed("http://localhost:8081", allowed) is False
    assert is_origin_allowed("null", allowed) is False
    assert is_origin_allowed("", allowed) is False
    assert is_origin_allowed("*", allowed) is False


def test_validate_embed_messages_all_valid_types() -> None:
    base = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}
    cases = [
        {**base, "type": "ready"},
        {**base, "type": "ready-ack"},
        {
            **base,
            "type": "prompt",
            "id": "req-1",
            "prompt": "Hello",
            "model": "tiny-lm",
            "system_prompt": "Be brief.",
            "max_tokens": 128,
        },
        {**base, "type": "token", "id": "req-1", "text": "Hi"},
        {**base, "type": "done", "id": "req-1", "text": "Hi there"},
        {**base, "type": "abort", "id": "req-1"},
        {**base, "type": "aborted", "id": "req-1"},
        {**base, "type": "error", "id": "req-1", "code": "oom", "message": "Out of memory"},
        {
            **base,
            "type": "config",
            "model": "tiny-lm",
            "system_prompt": "Helpful.",
            "theme": "dark",
            "max_tokens": 256,
        },
    ]
    for msg in cases:
        res = validate_embed_message(msg)
        assert res["ok"] is True, f"expected ok for {msg}, got {res}"
        assert res["message"] == msg


def test_validate_embed_messages_rejects_malformed_payloads() -> None:
    base = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}
    assert validate_embed_message("raw string")["code"] == "not_object"
    assert validate_embed_message({"protocol": "other", "version": 1, "type": "ready"})["code"] == "wrong_protocol"
    assert validate_embed_message({"protocol": EMBED_PROTOCOL, "version": 99, "type": "ready"})["code"] == "unsupported_version"
    # Python bool True == 1 must not bypass version check
    assert validate_embed_message({"protocol": EMBED_PROTOCOL, "version": True, "type": "ready"})["code"] == "unsupported_version"
    assert validate_embed_message({**base, "type": "unknown"})["code"] == "unknown_type"
    assert validate_embed_message({**base, "type": "prompt", "id": "", "prompt": "hi"})["code"] == "missing_id"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi", "max_tokens": -5})["code"] == "invalid_max_tokens"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi", "max_tokens": True})["code"] == "invalid_max_tokens"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi", "max_tokens": EMBED_MAX_TOKENS_CAP + 1})["code"] == "invalid_max_tokens"
    assert validate_embed_message({**base, "type": "config", "theme": "neon"})["code"] == "invalid_theme"
    assert validate_embed_message({**base, "type": "token", "id": "1", "text": 42})["code"] == "invalid_token"
    assert validate_embed_message({**base, "type": "error", "code": "x"})["code"] == "invalid_error"


def test_validate_embed_messages_enforces_length_caps_and_strips_extras() -> None:
    base = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}
    assert validate_embed_message({**base, "type": "prompt", "id": "x" * (EMBED_MAX_ID_CHARS + 1), "prompt": "hi"})["code"] == "id_too_long"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "a" * (EMBED_MAX_PROMPT_CHARS + 1)})["code"] == "prompt_too_long"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi", "model": "m" * (EMBED_MAX_MODEL_CHARS + 1)})["code"] == "invalid_model"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi", "system_prompt": "s" * (EMBED_MAX_SYSTEM_PROMPT_CHARS + 1)})["code"] == "invalid_system_prompt"
    assert validate_embed_message({**base, "type": "token", "id": "1", "text": "t" * (EMBED_MAX_TEXT_CHARS + 1)})["code"] == "text_too_long"
    assert validate_embed_message({**base, "type": "error", "code": "c", "message": "e" * (EMBED_MAX_ERROR_CHARS + 1)})["code"] == "error_too_long"

    # Extra unknown keys are stripped from the canonical sanitized envelope
    res = validate_embed_message({**base, "type": "ready", "__proto__": {"polluted": True}, "extra": 123})
    assert res["ok"] is True
    assert res["message"] == {**base, "type": "ready"}


def test_validate_embed_messages_direction_contract() -> None:
    base = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi"}, direction="host_to_frame")["ok"] is True
    assert validate_embed_message({**base, "type": "ready"}, direction="host_to_frame")["code"] == "unexpected_direction"
    assert validate_embed_message({**base, "type": "ready"}, direction="frame_to_host")["ok"] is True
    assert validate_embed_message({**base, "type": "abort", "id": "1"}, direction="frame_to_host")["code"] == "unexpected_direction"


def test_python_ts_embed_bridge_constants_match() -> None:
    ts_src = (REPO_ROOT / "src" / "page" / "embed-bridge.ts").read_text(encoding="utf-8")
    expected_ints = {
        "EMBED_PROTOCOL_VERSION": EMBED_PROTOCOL_VERSION,
        "EMBED_MAX_PROMPT_CHARS": EMBED_MAX_PROMPT_CHARS,
        "EMBED_MAX_SYSTEM_PROMPT_CHARS": EMBED_MAX_SYSTEM_PROMPT_CHARS,
        "EMBED_MAX_TEXT_CHARS": EMBED_MAX_TEXT_CHARS,
        "EMBED_MAX_ID_CHARS": EMBED_MAX_ID_CHARS,
        "EMBED_MAX_MODEL_CHARS": EMBED_MAX_MODEL_CHARS,
        "EMBED_MAX_ERROR_CHARS": EMBED_MAX_ERROR_CHARS,
        "EMBED_MAX_TOKENS_CAP": EMBED_MAX_TOKENS_CAP,
    }
    assert f'EMBED_PROTOCOL = "{EMBED_PROTOCOL}"' in ts_src
    for name, py_val in expected_ints.items():
        m = re.search(rf"export const {name}\s*=\s*([0-9_]+)", ts_src)
        assert m is not None, f"missing {name} in embed-bridge.ts"
        ts_val = int(m.group(1).replace("_", ""))
        assert ts_val == py_val, f"mismatch for {name}: ts={ts_val} vs py={py_val}"
