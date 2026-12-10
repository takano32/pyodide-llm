"""T950.2.1 / T950.3: Unit tests for Python SSOT embed postMessage protocol and origin whitelist."""
from __future__ import annotations

from engine.embed_protocol import (
    EMBED_PROTOCOL,
    EMBED_PROTOCOL_VERSION,
    is_origin_allowed,
    normalize_origin,
    validate_embed_message,
)


def test_origin_normalization_and_strict_whitelist():
    assert normalize_origin("https://Example.COM:443/path?x=1") == "https://example.com:443"
    assert normalize_origin("http://localhost:8080/") == "http://localhost:8080"
    assert normalize_origin("null") == ""
    assert normalize_origin("javascript:alert(1)") == ""
    assert normalize_origin("") == ""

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


def test_validate_embed_messages_all_valid_types():
    base = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}
    cases = [
        {**base, "type": "ready"},
        {**base, "type": "ready-ack"},
        {**base, "type": "prompt", "id": "req-1", "prompt": "Hello", "model": "tiny-lm", "max_tokens": 128},
        {**base, "type": "token", "id": "req-1", "text": "Hi"},
        {**base, "type": "done", "id": "req-1", "text": "Hi there"},
        {**base, "type": "abort", "id": "req-1"},
        {**base, "type": "aborted", "id": "req-1"},
        {**base, "type": "error", "id": "req-1", "code": "oom", "message": "Out of memory"},
        {**base, "type": "config", "model": "tiny-lm", "theme": "dark", "max_tokens": 256},
    ]
    for msg in cases:
        res = validate_embed_message(msg)
        assert res["ok"] is True, f"expected ok for {msg}, got {res}"


def test_validate_embed_messages_rejects_malformed_payloads():
    base = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}
    assert validate_embed_message("raw string")["code"] == "not_object"
    assert validate_embed_message({"protocol": "other", "version": 1, "type": "ready"})["code"] == "wrong_protocol"
    assert validate_embed_message({"protocol": EMBED_PROTOCOL, "version": 99, "type": "ready"})["code"] == "unsupported_version"
    assert validate_embed_message({**base, "type": "unknown"})["code"] == "unknown_type"
    assert validate_embed_message({**base, "type": "prompt", "id": "", "prompt": "hi"})["code"] == "missing_id"
    assert validate_embed_message({**base, "type": "prompt", "id": "1", "prompt": "hi", "max_tokens": -5})["code"] == "invalid_max_tokens"
    assert validate_embed_message({**base, "type": "config", "theme": "neon"})["code"] == "invalid_theme"
    assert validate_embed_message({**base, "type": "token", "id": "1", "text": 42})["code"] == "invalid_token"
    assert validate_embed_message({**base, "type": "error", "code": "x"})["code"] == "invalid_error"
