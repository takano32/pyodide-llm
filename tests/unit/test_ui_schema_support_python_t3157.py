"""Unit and contract tests for T3157.1.1 Python UI schema & support-report SSOT modules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ui.json_schema_ui import (
    JSON_SCHEMA_PRESETS,
    escape_csv_cell,
    format_json_schema_preset,
    format_live_validation_badge,
    format_structured_json_export,
    infer_json_schema_from_sample,
    line_column_from_offset,
    structured_result_to_csv,
    structured_result_to_table_rows,
    validate_json_schema_text,
    validate_streaming_json,
)
from ui.support_report import (
    DEFAULT_GITHUB_REPOSITORY,
    MAX_ISSUE_CLIPBOARD_CHARS,
    MAX_ISSUE_TITLE_CHARS,
    MAX_ISSUE_URL_CHARS,
    DiagnosticRingBuffer,
    build_error_issue_payload,
    build_support_report,
    clamp_markdown,
    classify_unhandled_rejection,
    extract_recent_errors,
    format_diagnostic_markdown,
    redact_sensitive_text,
    sanitize_object,
)

ROOT = Path(__file__).resolve().parents[2]


def test_json_schema_presets_and_validation() -> None:
    for preset_id in ("table_extraction", "classification", "summary"):
        assert JSON_SCHEMA_PRESETS[preset_id]["schema"] is not None
        text = format_json_schema_preset(preset_id)
        res = validate_json_schema_text(text)
        assert res["ok"] is True
        assert res["schema"]["type"] == "object"

    assert format_json_schema_preset("none") == ""
    assert validate_json_schema_text("   ") == {"ok": True, "schema": None}

    broken = '{\n  "type": "object",\n  "required": ["a",]\n}'
    err = validate_json_schema_text(broken)
    assert err["ok"] is False
    assert "JSON syntax error" in err["error"]
    assert err["line"] >= 1

    assert validate_json_schema_text("[1, 2, 3]")["ok"] is False
    assert validate_json_schema_text('{"type": "bogus"}')["ok"] is False
    assert validate_json_schema_text('{"type": "object", "properties": []}')["ok"] is False
    assert validate_json_schema_text('{"type": "object", "required": [123]}')["ok"] is False
    assert line_column_from_offset("ab\ncd", 4) == {"line": 2, "column": 2}


def test_json_schema_inference_json_and_typescript() -> None:
    sample_obj = json.dumps(
        [
            {"id": 1, "name": "Alpha", "note": "first"},
            {"id": 2, "name": "Beta", "count": 3.5},
        ]
    )
    res = infer_json_schema_from_sample(sample_obj)
    assert res["ok"] is True
    assert res["source"] == "json"
    assert res["schema"]["type"] == "array"
    assert res["schema"]["items"]["required"] == ["id", "name"]

    mixed = infer_json_schema_from_sample('[1, "two", true]')
    assert mixed == {
        "ok": True,
        "source": "json",
        "schema": {"type": "array", "items": {"type": ["integer", "string", "boolean"]}},
    }

    ts_input = """
    // Profile model
    interface Address { city: string; zip?: string; }
    export type Profile = {
      id: number;
      role: "admin" | "member";
      email?: string | null;
      tags: string[];
      createdAt: Date;
      address: Address;
      scores: Record<string, number>;
    };
    """
    ts_res = infer_json_schema_from_sample(ts_input)
    assert ts_res["ok"] is True
    assert ts_res["source"] == "typescript"
    schema = ts_res["schema"]
    assert schema["properties"]["role"] == {"type": "string", "enum": ["admin", "member"]}
    assert schema["properties"]["email"] == {"type": ["string", "null"]}
    assert schema["properties"]["createdAt"] == {"type": "string", "format": "date-time"}
    assert schema["properties"]["scores"] == {"type": "object", "additionalProperties": {"type": "number"}}
    assert "email" not in schema["required"]
    assert "id" in schema["required"]

    assert infer_json_schema_from_sample("   ")["ok"] is False
    assert infer_json_schema_from_sample("interface Broken { a: string")["ok"] is False


def test_structured_table_csv_and_json_export() -> None:
    payload = {
        "title": "Quarterly",
        "columns": ["Q", "Rev"],
        "rows": [["Q1", 100], ["Q2"]],
    }
    assert structured_result_to_table_rows(payload) == {
        "title": "Quarterly",
        "columns": ["Q", "Rev"],
        "rows": [["Q1", "100"], ["Q2", ""]],
    }
    assert escape_csv_cell('a, "b"\nc') == '"a, ""b""\nc"'
    csv_out = structured_result_to_csv([{"k": 'v "1"', "n": "1,000"}, {"k": "v2", "n": "2"}])
    assert csv_out == 'k,n\r\n"v ""1""","1,000"\r\nv2,2'
    assert structured_result_to_csv([]) == ""
    assert format_structured_json_export({"a": 1}) == '{\n  "a": 1\n}\n'
    assert format_structured_json_export(None) == ""


def test_streaming_json_validation_and_badge() -> None:
    empty = validate_streaming_json("  ")
    assert empty["state"] == "streaming"
    assert format_live_validation_badge(empty)["tone"] == "neutral"

    partial = validate_streaming_json('{"label": "ok"', JSON_SCHEMA_PRESETS["classification"]["schema"])
    assert partial["state"] == "streaming"
    assert partial["bracketDepth"] == 1

    valid = validate_streaming_json(
        '{"label": "ok", "confidence": 0.9}',
        JSON_SCHEMA_PRESETS["classification"]["schema"],
        is_complete=True,
    )
    assert valid["state"] == "valid"
    assert valid["badgeLabel"] == "100% Schema Valid"
    assert format_live_validation_badge(valid) == {"text": "100% Schema Valid", "tone": "success"}

    bad_range = validate_streaming_json(
        '{"label": "ok", "confidence": 1.5}',
        JSON_SCHEMA_PRESETS["classification"]["schema"],
        is_complete=True,
    )
    assert bad_range["state"] == "invalid"
    assert "<= 1" in bad_range["error"]

    mismatch = validate_streaming_json('{"a": [1, 2}')
    assert mismatch["state"] == "invalid"
    assert format_live_validation_badge(mismatch)["tone"] == "error"


def test_support_report_redaction_ring_and_issue_payload() -> None:
    ring = DiagnosticRingBuffer(max_events=2, max_bytes=4096)
    ring.push("worker", "first /Users/alice/secret.gguf hf_SecretToken123456789", "error", "E1", ts="t1")
    ring.push("worker", "second alice@example.com", "warn", "E2", ts="t2")
    ring.push("worker", "third Bearer secret_bearer_token_abc", "info", "E3", ts="t3")
    assert len(ring) == 2
    assert ring.entries()[0]["code"] == "E2"
    assert ring.total_bytes > 0

    redacted = redact_sensitive_text("https://alice:pw@example.com/a?api_key=xyz")
    assert "pw@" not in redacted
    assert "xyz" not in redacted
    assert sanitize_object({"password": "p", "prompt": "secret", "ok": 1}) == {"ok": 1}

    report = build_support_report(
        {
            "environment": {"user_agent": "Mozilla/5.0", "cross_origin_isolated": True, "prompt": "HIDDEN"},
            "model": {"active_model_id": "qwen3-4b", "backend": "webgpu"},
            "recent_errors": ring.entries(),
        }
    )
    assert report["privacy"] == {
        "conversation_excluded": True,
        "tokens_redacted": True,
        "paths_redacted": True,
    }
    assert "HIDDEN" not in json.dumps(report)
    assert len(extract_recent_errors(report)) == 2

    md = format_diagnostic_markdown({"category": "memory", "errorMessage": "OOM", "report": report})
    assert "## Error Summary" in md
    assert "qwen3-4b" in md
    assert clamp_markdown("x" * 200, 100)["truncated"] is True

    payload = build_error_issue_payload(
        {
            "category": "gpu",
            "errorMessage": "WebGPU device lost " + "X" * 500,
            "report": report,
            "repository": "https://evil.example/phish",
        }
    )
    assert len(payload["title"]) <= MAX_ISSUE_TITLE_CHARS
    assert len(payload["markdownBody"]) <= MAX_ISSUE_CLIPBOARD_CHARS
    assert len(payload["url"]) <= MAX_ISSUE_URL_CHARS
    assert payload["url"].startswith(f"https://github.com/{DEFAULT_GITHUB_REPOSITORY}/issues/new?")
    parsed = parse_qs(urlparse(payload["url"]).query)
    assert "title" in parsed and "body" in parsed

    assert classify_unhandled_rejection("QuotaExceededError", "en")["category"] == "storage"
    assert classify_unhandled_rejection("Out of memory", "ja")["category"] == "memory"
    assert classify_unhandled_rejection("Failed to fetch", "en")["reloadSuggested"] is False
    assert classify_unhandled_rejection("GPUDevice lost", "en")["category"] == "gpu"
    assert classify_unhandled_rejection("mystery", "ja")["category"] == "unknown"


def test_python_and_ts_module_hygiene() -> None:
    for rel in ("src/python/ui/json_schema_ui.py", "src/python/ui/support_report.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "# noqa" not in src
        assert "# type: ignore" not in src
        assert "# pyright: ignore" not in src
        assert re.search(r"^\s*assert\b", src, re.MULTILINE) is None

    for rel in ("src/page/json-schema-ui.ts", "src/page/support-report.ts"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert ".innerHTML =" not in src
        assert ".getElementById(" not in src
