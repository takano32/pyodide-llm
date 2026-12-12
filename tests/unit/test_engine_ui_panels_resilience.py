"""Resilience, boundary, XSS, and malformed-input tests for src/python/engine/ui_panels.py (T1683)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.python.engine import ui_panels
from src.python.engine.ui_panels import (
    MAX_CHAT_MESSAGES,
    MAX_CHECKPOINT_BYTES,
    MAX_CHECKPOINT_SHARDS,
    MAX_EXPORT_ITEMS,
    MAX_OPENAI_MAX_TOKENS,
    MAX_PANEL_ID_CHARS,
    MAX_PANELS,
    MAX_TIMING_ENTRIES,
    MAX_URL_CHARS,
    PANEL_DOM_IDS,
    VALID_PANEL_ACTIONS,
    VALID_PANEL_STATUSES,
    PanelRegistry,
    PanelState,
    build_openai_chat_request,
    build_support_report,
    export_history_json,
    sanitize_display_text,
    sanitize_href,
    transition_panel_state,
    validate_checkpoint_transfer_manifest,
)


def test_public_api_exports_and_constants() -> None:
    for name in ui_panels.__all__:
        assert hasattr(ui_panels, name)
    assert len(ui_panels.__all__) == len(set(ui_panels.__all__))
    assert VALID_PANEL_STATUSES == frozenset({"closed", "open", "busy", "error"})
    assert len(VALID_PANEL_ACTIONS) == 7
    assert "compare" in PANEL_DOM_IDS
    assert MAX_PANEL_ID_CHARS > 0
    assert MAX_PANELS > 0
    assert MAX_URL_CHARS > 0
    assert MAX_TIMING_ENTRIES > 0
    assert MAX_CHAT_MESSAGES > 0
    assert MAX_OPENAI_MAX_TOKENS > 0
    assert MAX_EXPORT_ITEMS > 0
    assert MAX_CHECKPOINT_BYTES == (1 << 50)
    assert MAX_CHECKPOINT_SHARDS > 0


def test_panel_state_validation_and_custom_dom_binding() -> None:
    st = PanelState(panel_id="custom-panel", status="busy", busy_label="Loading <1>")
    binding = st.to_dom_binding()
    assert binding["dom_id"] == "custom-panel-panel"
    assert binding["toggle_id"] == ""
    assert binding["aria_busy"] == "true"
    assert binding["busy_label"] == "Loading &lt;1&gt;"
    assert binding["error_html"] == ""

    for bad_id in ("", "   ", "has space", "bad\nid", "bad\x00id", "a" * (MAX_PANEL_ID_CHARS + 1), None, 123):
        with pytest.raises(ValueError, match="panel_id"):
            PanelState(panel_id=bad_id)  # type: ignore[arg-type]

    for bad_status in ("", "unknown", 123, None, ["open"]):
        with pytest.raises(ValueError, match="Unsupported panel status"):
            PanelState(panel_id="compare", status=bad_status)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="error_message"):
        PanelState(panel_id="compare", error_message=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="busy_label"):
        PanelState(panel_id="compare", busy_label=None)  # type: ignore[arg-type]


def test_transition_panel_state_edge_and_abnormal_inputs() -> None:
    s0 = PanelState(panel_id="compare")
    assert transition_panel_state(s0, "clear_error") is s0
    assert transition_panel_state(s0, "finish_busy") is s0

    s_busy = transition_panel_state(s0, "start_busy", busy_label=None)  # type: ignore[arg-type]
    assert s_busy.status == "busy" and s_busy.busy_label == ""
    assert transition_panel_state(s_busy, "finish_busy").status == "open"

    s_err = transition_panel_state(s0, "fail", error_message="")
    assert s_err.status == "error" and s_err.error_message == "Unknown panel error"

    with pytest.raises(ValueError, match="PanelState"):
        transition_panel_state("not-a-state", "open")  # type: ignore[arg-type]
    for bad_action in ("", "explode", None, 123, ["open"]):
        with pytest.raises(ValueError, match="Unsupported panel action"):
            transition_panel_state(s0, bad_action)  # type: ignore[arg-type]


def test_panel_registry_resilience_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = PanelRegistry(["a", "b"])
    assert reg.get("a").status == "closed"
    reg.dispatch("a", "open", exclusive_group=("a", "b"))
    assert reg.get("a").status == "open"
    reg.dispatch("b", "start_busy", busy_label="work", exclusive_group=("a", "b", "missing"))
    assert reg.get("a").status == "closed"
    assert reg.get("b").status == "busy"

    # Unhashable or non-string panel_id raises KeyError cleanly.
    for bad_id in (["a"], {"a": 1}, None, 123, "unknown"):
        with pytest.raises(KeyError):
            reg.get(bad_id)  # type: ignore[arg-type]

    # Non-sequence panel_ids or exclusive_group raises ValueError.
    for bad_seq in ("ab", b"ab", 123, {"a": 1}):
        with pytest.raises(ValueError, match="must be a sequence"):
            PanelRegistry(bad_seq)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must be a sequence"):
            reg.dispatch("a", "open", exclusive_group=bad_seq)  # type: ignore[arg-type]

    monkeypatch.setattr(ui_panels, "MAX_PANELS", 2)
    with pytest.raises(ValueError, match="exceeds maximum of 2 items"):
        PanelRegistry(["a", "b", "c"])


def test_sanitize_display_text_and_href_xss_edge_cases() -> None:
    assert sanitize_display_text(None) == ""
    assert sanitize_display_text("a\x00<b>&\"'</b>") == "a&lt;b&gt;&amp;&quot;&#x27;&lt;/b&gt;"
    assert sanitize_display_text(42) == "42"

    # Safe URLs preserved.
    assert sanitize_href("https://example.com/path?a=1&b=2") == "https://example.com/path?a=1&b=2"
    assert sanitize_href("/relative/path") == "/relative/path"
    assert sanitize_href("#section") == "#section"

    # Dangerous / malformed / control-char / oversized URLs rejected.
    bad_urls: list[Any] = [
        None,
        123,
        "",
        "   ",
        "javascript:alert(1)",
        "  JaVaScRiPt :alert(1)",
        "java\tscript:alert(1)",
        "java\nscript:alert(1)",
        "\x00javascript:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html,<script>alert(1)</script>",
        "data:image/svg+xml,<svg onload=alert(1)>",
        "data:application/xhtml+xml,<html/>",
        "https://example.com/\r\nSet-Cookie: a=1",
        "https://example.com/" + "a" * MAX_URL_CHARS,
    ]
    for bad in bad_urls:
        assert sanitize_href(bad) == "#", f"Expected '#' for {bad!r}"


def test_build_support_report_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    rep = build_support_report(
        model_id="m",
        backend="webgpu",
        pyodide_version="0.27",
        user_agent="U" * 500,
        error="E" * 2000,
        timings_ms={"<b>load</b>": 0, "decode": 12.345},
    )
    assert len(rep["user_agent"]) == 256
    assert len(rep["error"]) == 1024
    assert rep["timings_ms"] == {"&lt;b&gt;load&lt;/b&gt;": 0.0, "decode": 12.35}

    with pytest.raises(ValueError, match="timings_ms must be a mapping"):
        build_support_report(model_id="m", backend="cpu", pyodide_version="0.27", timings_ms=[("a", 1.0)])  # type: ignore[arg-type]

    for bad_timing in (float("nan"), float("inf"), float("-inf"), -0.01, True, False, "12.3", None):
        with pytest.raises(ValueError, match="Invalid timing value"):
            build_support_report(
                model_id="m",
                backend="cpu",
                pyodide_version="0.27",
                timings_ms={"t": bad_timing},  # type: ignore[dict-item]
            )

    monkeypatch.setattr(ui_panels, "MAX_TIMING_ENTRIES", 2)
    with pytest.raises(ValueError, match="exceeds maximum of 2 entries"):
        build_support_report(
            model_id="m",
            backend="cpu",
            pyodide_version="0.27",
            timings_ms={"a": 1.0, "b": 2.0, "c": 3.0},
        )


def test_build_openai_chat_request_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    req = build_openai_chat_request(
        model="qwen3",
        messages=[{"role": None, "content": None}, {}],
        temperature=-5.0,
        max_tokens=MAX_OPENAI_MAX_TOKENS + 500,
        stream=False,
    )
    assert req["temperature"] == 0.0
    assert req["max_tokens"] == MAX_OPENAI_MAX_TOKENS
    assert req["stream"] is False
    assert req["messages"] == [{"role": "user", "content": ""}, {"role": "user", "content": ""}]

    for bad_model in ("", "   ", None, 123):
        with pytest.raises(ValueError, match="model must be a non-empty string"):
            build_openai_chat_request(model=bad_model, messages=[])  # type: ignore[arg-type]

    for bad_temp in (float("nan"), float("inf"), float("-inf"), True, False, "0.7", None):
        with pytest.raises(ValueError, match="temperature must be a finite number"):
            build_openai_chat_request(model="m", messages=[], temperature=bad_temp)  # type: ignore[arg-type]

    for bad_max_tokens in (float("nan"), float("inf"), float("-inf"), True, False, "512", None):
        with pytest.raises(ValueError, match="max_tokens must be a finite number"):
            build_openai_chat_request(model="m", messages=[], max_tokens=bad_max_tokens)  # type: ignore[arg-type]

    for bad_messages in ("hello", b"hello", 123, {"role": "user"}):
        with pytest.raises(ValueError, match="messages must be a sequence"):
            build_openai_chat_request(model="m", messages=bad_messages)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="messages\\[0\\] must be a mapping"):
        build_openai_chat_request(model="m", messages=["not-a-dict"])  # type: ignore[list-item]

    monkeypatch.setattr(ui_panels, "MAX_CHAT_MESSAGES", 2)
    with pytest.raises(ValueError, match="exceeds maximum of 2 items"):
        build_openai_chat_request(model="m", messages=[{}, {}, {}])


def test_export_history_json_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    out = export_history_json([{"b": 2, "a": 1}], presets=[{"name": "p1"}])
    parsed = json.loads(out)
    assert parsed == {"conversations": [{"a": 1, "b": 2}], "presets": [{"name": "p1"}], "version": 1}

    # NaN / Inf values must fail strict JSON serialization (allow_nan=False).
    with pytest.raises(ValueError):
        export_history_json([{"score": float("nan")}])
    with pytest.raises(ValueError):
        export_history_json([], presets=[{"temp": float("inf")}])

    for bad_seq in ("str", b"bytes", 123, {"id": 1}):
        with pytest.raises(ValueError, match="must be a sequence"):
            export_history_json(bad_seq)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must be a sequence"):
            export_history_json([], presets=bad_seq)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="conversations\\[0\\] must be a mapping"):
        export_history_json(["bad"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="presets\\[0\\] must be a mapping"):
        export_history_json([], presets=["bad"])  # type: ignore[list-item]

    monkeypatch.setattr(ui_panels, "MAX_EXPORT_ITEMS", 2)
    with pytest.raises(ValueError, match="exceeds maximum of 2 items"):
        export_history_json([{}, {}, {}])


def test_validate_checkpoint_transfer_manifest_resilience() -> None:
    valid = validate_checkpoint_transfer_manifest(
        {"model_id": "m1", "dtype": "q4", "total_bytes": MAX_CHECKPOINT_BYTES, "shards": MAX_CHECKPOINT_SHARDS}
    )
    assert valid == {
        "model_id": "m1",
        "dtype": "q4",
        "total_bytes": MAX_CHECKPOINT_BYTES,
        "shards": MAX_CHECKPOINT_SHARDS,
    }

    with pytest.raises(ValueError, match="manifest must be a mapping"):
        validate_checkpoint_transfer_manifest(["not-a-mapping"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Missing checkpoint transfer fields"):
        validate_checkpoint_transfer_manifest({"model_id": "m1"})

    for bad_str in ("", "   ", None, 123, True):
        with pytest.raises(ValueError, match="model_id must be a non-empty string"):
            validate_checkpoint_transfer_manifest({"model_id": bad_str, "dtype": "q4", "total_bytes": 10})
        with pytest.raises(ValueError, match="dtype must be a non-empty string"):
            validate_checkpoint_transfer_manifest({"model_id": "m1", "dtype": bad_str, "total_bytes": 10})

    for bad_total in (True, False, 10.5, float("nan"), float("inf"), "1024", None):
        with pytest.raises(ValueError, match="total_bytes must be an integer"):
            validate_checkpoint_transfer_manifest({"model_id": "m1", "dtype": "q4", "total_bytes": bad_total})
    for non_pos in (0, -1, -1024):
        with pytest.raises(ValueError, match="total_bytes must be positive"):
            validate_checkpoint_transfer_manifest({"model_id": "m1", "dtype": "q4", "total_bytes": non_pos})
    with pytest.raises(ValueError, match="total_bytes exceeds maximum"):
        validate_checkpoint_transfer_manifest(
            {"model_id": "m1", "dtype": "q4", "total_bytes": MAX_CHECKPOINT_BYTES + 1}
        )

    for bad_shards in (True, False, 1.5, float("nan"), "1", None):
        with pytest.raises(ValueError, match="shards must be an integer"):
            validate_checkpoint_transfer_manifest(
                {"model_id": "m1", "dtype": "q4", "total_bytes": 10, "shards": bad_shards}
            )
    for non_pos_shards in (0, -3):
        with pytest.raises(ValueError, match="shards must be positive"):
            validate_checkpoint_transfer_manifest(
                {"model_id": "m1", "dtype": "q4", "total_bytes": 10, "shards": non_pos_shards}
            )
    with pytest.raises(ValueError, match="shards exceeds maximum"):
        validate_checkpoint_transfer_manifest(
            {"model_id": "m1", "dtype": "q4", "total_bytes": 10, "shards": MAX_CHECKPOINT_SHARDS + 1}
        )
