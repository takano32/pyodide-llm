"""T965.3: Unit tests for anonymized diagnostic report schema, sensitive-data redaction,
FIFO ring buffer bounds, and end-to-end error capture -> JSON export."""
from __future__ import annotations

import json

from engine.support_report import (
    MAX_RING_BYTES,
    MAX_RING_EVENTS,
    SCHEMA_VERSION,
    DiagnosticRingBuffer,
    build_support_report,
    redact_sensitive_text,
)


def test_redact_sensitive_text_removes_tokens_emails_and_paths():
    """T965.3.1: Verify hf_ tokens, Bearer/API keys, emails, and local paths are redacted."""
    raw = (
        "Auth failed with hf_AbCdEfGhIjKlMnOpQrSt1234 and Bearer eyJhbGciOi.payload.sig "
        "for user alice@example.com at /Users/alice/Documents/secret.gguf "
        "and C:\\Users\\alice\\Downloads\\model.bin?token=xyz123&prompt=private"
    )
    cleaned = redact_sensitive_text(raw)
    assert "hf_AbCdEfGhIjKlMnOpQrSt1234" not in cleaned
    assert "eyJhbGciOi" not in cleaned
    assert "alice@example.com" not in cleaned
    assert "/Users/alice" not in cleaned
    assert "C:\\Users\\alice" not in cleaned
    assert "xyz123" not in cleaned
    assert "private" not in cleaned
    assert "[REDACTED_HF_TOKEN]" in cleaned
    assert "[REDACTED_TOKEN]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PATH]" in cleaned


def test_ring_buffer_fifo_eviction_and_memory_ceiling():
    """T965.3.2: FIFO eviction past 50 events and strict byte budget enforcement."""
    ring = DiagnosticRingBuffer(max_events=MAX_RING_EVENTS, max_bytes=MAX_RING_BYTES)
    for i in range(75):
        ring.push("worker", f"error #{i} hf_SecretToken1234567890")
    entries = ring.entries()
    assert len(entries) == MAX_RING_EVENTS
    assert ring.total_bytes <= MAX_RING_BYTES
    # Oldest 25 evicted: first remaining is #25, last is #74
    assert "error #25" in entries[0]["detail"]
    assert "error #74" in entries[-1]["detail"]
    assert all("hf_SecretToken1234567890" not in e["detail"] for e in entries)

    # Small byte budget enforces memory ceiling even below max_events
    tiny = DiagnosticRingBuffer(max_events=50, max_bytes=512)
    for i in range(20):
        tiny.push("gpu", f"msg-{i}-" + "x" * 120)
    assert tiny.total_bytes <= 512
    assert len(tiny) < 20


def test_end_to_end_error_capture_anonymization_and_json_report():
    """T965.3.3: Error -> ring buffer -> anonymization -> JSON export excludes conversation content."""
    ring = DiagnosticRingBuffer()
    ring.push("worker", "Failed loading /home/bob/models/qwen.gguf with hf_SuperSecretToken999", level="fatal", code="LOAD_FAIL")

    report = build_support_report(
        environment={
            "user_agent": "Mozilla/5.0",
            "platform": "MacIntel",
            "cross_origin_isolated": True,
            "hardware_concurrency": 8,
            "device_memory_gb": 8,
            "prompt": "My secret diary entry that must never appear",
            "messages": [{"role": "user", "content": "Private chat"}],
        },
        wasm={"simd": True, "threads": True, "memory64": False},
        webgpu={"available": True, "limits": {"maxBufferSize": 1073741824}},
        opfs={"supported": True, "usage_bytes": 1024, "quota_bytes": 1048576, "kept_model_count": 2},
        model={"active_model_id": "tiny-lm", "backend": "webgpu", "hf_token": "hf_AnotherSecret123456"},
        recent_errors=ring.entries(),
    )

    serialized = json.dumps(report, ensure_ascii=False)
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["privacy"]["conversation_excluded"] is True
    assert "My secret diary entry" not in serialized
    assert "Private chat" not in serialized
    assert "hf_SuperSecretToken999" not in serialized
    assert "hf_AnotherSecret123456" not in serialized
    assert "/home/bob" not in serialized
    assert "LOAD_FAIL" in serialized
    assert report["model"]["active_model_id"] == "tiny-lm"
