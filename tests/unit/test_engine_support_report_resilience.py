"""Resilience and boundary unit tests for src/python/engine/support_report.py (T1674)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.support_report import (
    MAX_DICT_KEYS,
    MAX_RING_EVENTS,
    DiagnosticRingBuffer,
    build_support_report,
    format_support_report_markdown,
    parse_browser_ua,
    recent_events_timeline,
    redact_sensitive_text,
    sanitize_value,
    summarize_gpu_adapter,
)


def test_redact_sensitive_text_boundaries_and_patterns() -> None:
    # Tiny max_chars boundaries must never produce negative slices
    assert redact_sensitive_text("abcdef", max_chars=1) == "a"
    assert redact_sensitive_text("abcdef", max_chars=2) == "ab"
    assert redact_sensitive_text("abcdef", max_chars=3) == "abc"
    assert redact_sensitive_text("abcdef", max_chars=4) == "a..."
    assert redact_sensitive_text("abc", max_chars=3) == "abc"

    for bad_max in (0, -1, -100):
        with pytest.raises(ValueError):
            redact_sensitive_text("abc", max_chars=bad_max)
    for bad_type in (True, False, 1.5, "10"):
        with pytest.raises(TypeError):
            redact_sensitive_text("abc", max_chars=bad_type)  # type: ignore[arg-type]

    # NUL byte stripping + basic auth + tokens + huge input cap
    raw = "https://user:pass123@example.com/path\x00 sk-AbCdEfGhIj12345 ghp_1234567890abcdef"
    cleaned = redact_sensitive_text(raw)
    assert "\x00" not in cleaned
    assert "user:pass123" not in cleaned
    assert "sk-AbCdEfGhIj12345" not in cleaned
    assert "ghp_1234567890abcdef" not in cleaned
    assert "[REDACTED_AUTH]" in cleaned

    huge = "x" * 200_000
    capped = redact_sensitive_text(huge, max_chars=32)
    assert len(capped) == 32
    assert capped.endswith("...")


def test_sanitize_value_nan_inf_cycles_and_caps() -> None:
    # Non-finite floats become None for strict JSON compliance
    data = {
        "nan_val": math.nan,
        "inf_val": math.inf,
        "neg_inf": -math.inf,
        "finite": 1.25,
        "PROMPT": "should be stripped",
        "Authorization": "Bearer secret_token_12345",
    }
    clean = sanitize_value(data)
    assert clean == {"nan_val": None, "inf_val": None, "neg_inf": None, "finite": 1.25}
    json.dumps(clean, allow_nan=False)

    # Depth validation
    with pytest.raises(ValueError):
        sanitize_value({}, depth=-1)
    with pytest.raises(TypeError):
        sanitize_value({}, depth=True)

    # Cyclic structures terminate cleanly without RecursionError
    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    sanitized_dict = sanitize_value(cyclic_dict)
    assert json.dumps(sanitized_dict, allow_nan=False)

    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    sanitized_list = sanitize_value(cyclic_list)
    assert json.dumps(sanitized_list, allow_nan=False)

    # Dict key cap and list length cap
    wide_dict = {f"k{i}": i for i in range(MAX_DICT_KEYS + 50)}
    assert len(sanitize_value(wide_dict)) == MAX_DICT_KEYS
    long_list = list(range(MAX_RING_EVENTS + 30))
    assert len(sanitize_value(long_list)) == MAX_RING_EVENTS


def test_ring_buffer_strict_guards_and_byte_ceiling_invariants() -> None:
    for bad_val in (0, -1):
        with pytest.raises(ValueError):
            DiagnosticRingBuffer(max_events=bad_val)
        with pytest.raises(ValueError):
            DiagnosticRingBuffer(max_bytes=bad_val)
    for bad_type in (True, "10", 5.5):
        with pytest.raises(TypeError):
            DiagnosticRingBuffer(max_events=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            DiagnosticRingBuffer(max_bytes=bad_type)  # type: ignore[arg-type]

    # Single oversized entry must still obey total_bytes <= max_bytes
    tight = DiagnosticRingBuffer(max_events=10, max_bytes=160)
    tight.push("worker", "A" * 400, level="WARN", code="ERR_BIG", ts="2026-12-12T00:00:00Z")
    assert tight.total_bytes <= 160
    assert len(tight) == 1
    assert tight.entries()[0]["level"] == "warn"

    # Impossible tiny byte budget does not violate total_bytes <= max_bytes
    impossible = DiagnosticRingBuffer(max_events=5, max_bytes=16)
    impossible.push("worker", "hello")
    assert impossible.total_bytes <= 16
    assert len(impossible) == 0

    # Unknown level defaults to error; returned entry copy is isolated
    ring = DiagnosticRingBuffer()
    pushed = ring.push("src", "detail", level="bogus", ts="hf_SecretToken1234567890")
    assert pushed["level"] == "error"
    assert "hf_SecretToken1234567890" not in pushed["ts"]
    pushed["detail"] = "mutated"
    assert ring.entries()[0]["detail"] == "detail"


def test_parse_browser_ua_and_summarize_gpu_adapter_edge_cases() -> None:
    assert parse_browser_ua("") == {"browser": "unknown", "os": "unknown", "raw": ""}
    edge = parse_browser_ua("Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 Chrome/131.0 Edg/131.0.1")
    assert edge["browser"] == "Edge 131.0.1"
    assert edge["os"] == "Windows"
    ff = parse_browser_ua("Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0")
    assert ff["browser"] == "Firefox 132.0"
    assert ff["os"] == "Linux"
    cros = parse_browser_ua("Mozilla/5.0 (X11; CrOS x86_64) Chrome/130.0.0.0 Safari/537.36")
    assert cros["os"] == "ChromeOS"
    android = parse_browser_ua("Mozilla/5.0 (Linux; Android 15) Chrome/130.0.0.0 Mobile")
    assert android["os"] == "Android"

    assert summarize_gpu_adapter(None)["label"] == "unavailable"
    assert summarize_gpu_adapter("corrupted")["label"] == "unavailable"  # type: ignore[arg-type]
    assert summarize_gpu_adapter({"available": True})["label"] == "unknown"
    assert summarize_gpu_adapter({"available": False, "fallback": True})["label"] == "unavailable"


def test_timeline_and_markdown_resilience() -> None:
    assert recent_events_timeline(None) == []
    assert recent_events_timeline([{"detail": "x"}], limit=0) == []
    assert recent_events_timeline([{"detail": "x"}], limit=-3) == []

    with pytest.raises(TypeError):
        recent_events_timeline([], limit=True)
    with pytest.raises(TypeError):
        recent_events_timeline("not-a-list")  # type: ignore[arg-type]

    # Non-dict items in timeline and malformed report entries
    mixed = ["raw hf_SecretToken1234567890", {"level": "INVALID", "event": "fallback_ev", "code": "C1"}]
    cleaned = recent_events_timeline(mixed)  # type: ignore[arg-type]
    assert len(cleaned) == 2
    assert "hf_SecretToken1234567890" not in cleaned[0]["detail"]
    assert cleaned[1]["level"] == "info"
    assert cleaned[1]["detail"] == "fallback_ev"

    with pytest.raises(TypeError):
        format_support_report_markdown("not-a-dict")  # type: ignore[arg-type]

    md = format_support_report_markdown(
        {
            "environment": {"user_agent": "UA hf_SecretToken1234567890"},
            "recent_timeline": ["raw-item", {"ts": "t1", "level": "weird", "detail": "alice@example.com"}],
        }
    )
    assert "hf_SecretToken1234567890" not in md
    assert "alice@example.com" not in md
    assert "[REDACTED_EMAIL]" in md


def test_build_support_report_abnormal_inputs_and_numeric_bounds() -> None:
    with pytest.raises(TypeError):
        build_support_report(environment="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(wasm=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(webgpu=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(opfs="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(model=42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(timeline="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(recent_errors=99)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_support_report(generated_at=12345)  # type: ignore[arg-type]

    report = build_support_report(
        environment={
            "hardware_concurrency": -4,
            "device_memory_gb": math.nan,
            "platform": "Linux",
        },
        webgpu={
            "available": True,
            "adapter_info": "corrupted-non-dict",
            "limits": ["corrupted"],
        },
        opfs={
            "supported": True,
            "usage_bytes": -100,
            "quota_bytes": True,
            "kept_model_count": -1,
        },
        generated_at="2026-12-12T00:00:00Z",
    )
    assert report["environment"]["hardware_concurrency"] is None
    assert report["environment"]["device_memory_gb"] is None
    assert report["webgpu"]["adapter_info"] == {}
    assert report["webgpu"]["limits"] == {}
    assert report["opfs"]["usage_bytes"] is None
    assert report["opfs"]["quota_bytes"] is None
    assert report["opfs"]["kept_model_count"] is None
    # Strictly JSON-serializable without NaN/Inf
    assert json.dumps(report, allow_nan=False)
