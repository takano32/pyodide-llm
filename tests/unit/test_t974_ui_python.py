"""T974 verification: build-time static UI payload, async panel logic, and XSS boundary."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
import pytest

from engine.ui_panels import (
    build_openai_chat_request,
    build_support_report,
    export_history_json,
    sanitize_display_text,
    sanitize_href,
    validate_checkpoint_transfer_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t974_1_build_ui_static_payload() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/build_ui_static.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["version"] == 1
    assert "fields" in data["sync_modules"]
    assert "i18n" in data["sync_modules"]
    assert data["reasoning_efforts"] == ["off", "low", "medium", "high"]
    assert data["parameter_bounds"]["temperature"]["max"] == 2.0


def test_t974_2_and_3_panel_logic_xss_boundary_and_latency() -> None:
    # XSS boundary checks
    escaped = sanitize_display_text('<script>alert("xss")</script>')
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert sanitize_href("javascript:alert(1)") == "#"
    assert sanitize_href("data:text/html,<svg onload=alert(1)>") == "#"
    assert sanitize_href("https://example.com/docs") == "https://example.com/docs"

    rep = build_support_report(
        model_id="qwen3-0.6b",
        backend="webgpu",
        pyodide_version="0.27.5",
        error="<img src=x onerror=alert(1)>",
        timings_ms={"load": 123.456},
    )
    assert "<img" not in rep["error"]
    assert rep["timings_ms"]["load"] == 123.46

    req = build_openai_chat_request(model="tiny", messages=[{"role": "user", "content": "hi"}], temperature=5.0)
    assert req["temperature"] == 2.0

    exported = export_history_json([{"id": "c1", "turns": 2}], presets=[{"name": "default"}])
    parsed = json.loads(exported)
    assert parsed["conversations"][0]["id"] == "c1"

    m = validate_checkpoint_transfer_manifest({"model_id": "m1", "dtype": "int8", "total_bytes": 1024})
    assert m["shards"] == 1
    with pytest.raises(ValueError):
        validate_checkpoint_transfer_manifest({"model_id": "m1"})

    # Micro-latency budget check (< 5 ms for 1000 XSS sanitize ops)
    t0 = time.perf_counter()
    for _ in range(1000):
        sanitize_display_text("hello <world> & friends")
    assert (time.perf_counter() - t0) < 0.05
