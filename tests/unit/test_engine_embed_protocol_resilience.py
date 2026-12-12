"""Unit tests for T1617: engine.embed_protocol malformed inputs, token IDs, and memory/length boundary guards."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import pytest
from engine.embed_protocol import (
    EMBED_MAX_ERROR_CHARS,
    EMBED_MAX_ID_CHARS,
    EMBED_MAX_MODEL_CHARS,
    EMBED_MAX_ORIGIN_CHARS,
    EMBED_MAX_PAYLOAD_KEYS,
    EMBED_MAX_PROMPT_CHARS,
    EMBED_MAX_SYSTEM_PROMPT_CHARS,
    EMBED_MAX_TEXT_CHARS,
    EMBED_MAX_TOKEN_ID,
    EMBED_MAX_TOKENS_CAP,
    EMBED_PROTOCOL,
    EMBED_PROTOCOL_VERSION,
    is_origin_allowed,
    normalize_origin,
    validate_embed_message,
    validate_token_id,
)

BASE: dict[str, Any] = {"protocol": EMBED_PROTOCOL, "version": EMBED_PROTOCOL_VERSION}


def test_normalize_origin_guards_malformed_ports_ipv6_hosts_and_length() -> None:
    assert normalize_origin("https://[::1]:8443/app") == "https://[::1]:8443"
    assert normalize_origin("*") == "*"

    for bad in (
        None,
        123,
        "",
        "   ",
        "null",
        "NULL",
        "https://:8080",
        "https://[::1",
        "https://example.com:99999",
        "https://example.com:notaport",
        "https://user:pass@example.com",
        "https://example.com/\x00bad",
        "https://" + "a" * EMBED_MAX_ORIGIN_CHARS + ".example.com",
    ):
        assert normalize_origin(bad) == ""  # type: ignore[arg-type]


def test_is_origin_allowed_rejects_non_iterable_and_bare_string_whitelists() -> None:
    # A bare string "*" must NOT be iterated as wildcard character!
    assert is_origin_allowed("https://evil.example.com", "*") is False
    assert is_origin_allowed("https://example.com", "https://example.com") is False
    assert is_origin_allowed("https://example.com", b"*") is False  # type: ignore[arg-type]
    assert is_origin_allowed("https://example.com", None) is False  # type: ignore[arg-type]
    assert is_origin_allowed("https://example.com", 123) is False  # type: ignore[arg-type]

    # Explicit wildcard inside a sequence is allowed
    assert is_origin_allowed("https://example.com", ["*"]) is True
    assert is_origin_allowed("*", ["*"]) is False
    assert is_origin_allowed("https://example.com", ("", "null", "https://example.com")) is True


def test_validate_token_id_boundaries_and_vocab_checks() -> None:
    assert validate_token_id(0) == 0
    assert validate_token_id(42, vocab_size=256) == 42
    assert validate_token_id(EMBED_MAX_TOKEN_ID) == EMBED_MAX_TOKEN_ID

    for bad_tid in (-1, EMBED_MAX_TOKEN_ID + 1, True, False, 1.5, "42", None):
        with pytest.raises(ValueError, match="Invalid token_id"):
            validate_token_id(bad_tid)

    with pytest.raises(ValueError, match="out of range"):
        validate_token_id(256, vocab_size=256)
    with pytest.raises(ValueError, match="Invalid vocab_size"):
        validate_token_id(0, vocab_size=0)
    with pytest.raises(ValueError, match="Invalid vocab_size"):
        validate_token_id(0, vocab_size=True)  # type: ignore[arg-type]


def test_validate_embed_message_token_id_and_control_char_guards() -> None:
    ok_tok = validate_embed_message({**BASE, "type": "token", "id": "r1", "text": "hi", "token_id": 7})
    assert ok_tok["ok"] is True
    assert ok_tok["message"]["token_id"] == 7

    for bad_tid in (-1, True, "7", EMBED_MAX_TOKEN_ID + 1):
        res = validate_embed_message({**BASE, "type": "token", "id": "r1", "text": "hi", "token_id": bad_tid})
        assert res["ok"] is False
        assert res["code"] == "invalid_token_id"

    # Control characters in id, model, and error.code are rejected
    assert validate_embed_message({**BASE, "type": "prompt", "id": "r1\n", "prompt": "hi"})["code"] == "invalid_id"
    assert validate_embed_message({**BASE, "type": "abort", "id": "r1\x00"})["code"] == "invalid_id"
    assert validate_embed_message({**BASE, "type": "token", "id": "r1\r", "text": "hi"})["code"] == "invalid_id"
    assert validate_embed_message({**BASE, "type": "prompt", "id": "r1", "prompt": "hi", "model": "m\x00"})["code"] == "invalid_model"
    assert validate_embed_message({**BASE, "type": "config", "model": "m\n"})["code"] == "invalid_model"
    assert validate_embed_message({**BASE, "type": "error", "code": "   ", "message": "oops"})["code"] == "invalid_error"
    assert validate_embed_message({**BASE, "type": "error", "code": "e\x00", "message": "oops"})["code"] == "invalid_error"
    assert validate_embed_message({**BASE, "type": "error", "code": "e", "message": "oops", "id": "   "})["code"] == "invalid_id"


def test_validate_embed_message_memory_and_exact_length_boundaries() -> None:
    # Exact caps pass
    assert validate_embed_message(
        {
            **BASE,
            "type": "prompt",
            "id": "i" * EMBED_MAX_ID_CHARS,
            "prompt": "p" * EMBED_MAX_PROMPT_CHARS,
            "model": "m" * EMBED_MAX_MODEL_CHARS,
            "system_prompt": "s" * EMBED_MAX_SYSTEM_PROMPT_CHARS,
            "max_tokens": EMBED_MAX_TOKENS_CAP,
        }
    )["ok"] is True
    assert validate_embed_message(
        {**BASE, "type": "done", "id": "r1", "text": "t" * EMBED_MAX_TEXT_CHARS}
    )["ok"] is True
    assert validate_embed_message(
        {**BASE, "type": "error", "code": "c" * EMBED_MAX_ID_CHARS, "message": "e" * EMBED_MAX_ERROR_CHARS}
    )["ok"] is True

    # Oversized key count (memory/DoS guard) is rejected
    bloated = {**BASE, "type": "ready", **{f"k{i}": i for i in range(EMBED_MAX_PAYLOAD_KEYS)}}
    res = validate_embed_message(bloated)
    assert res["ok"] is False
    assert res["code"] == "payload_too_large"

    # Read-only MappingProxyType is accepted cleanly
    proxy_res = validate_embed_message(MappingProxyType({**BASE, "type": "ready"}))
    assert proxy_res["ok"] is True
    assert proxy_res["message"] == {**BASE, "type": "ready"}

    # Invalid direction value is rejected rather than silently ignored
    bad_dir = validate_embed_message({**BASE, "type": "ready"}, direction="sideways")  # type: ignore[arg-type]
    assert bad_dir["ok"] is False
    assert bad_dir["code"] == "invalid_direction"
