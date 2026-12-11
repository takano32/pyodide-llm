"""T1385: Python coverage ratchet (+5% to 75.0%) and low-coverage module unit tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from engine.gpu_shaders import (
    dequantize_kv_q8_0_cpu,
    load_static_wgsl_catalog,
    quantize_kv_q8_0_cpu,
    wgsl_catalog_digest,
)
from engine.support_report import redact_sensitive_text, sanitize_value


def test_t1385_coverage_report_ratchet_enforces_75_percent(tmp_path: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import coverage_report

    def _write_cov(pct: float) -> Path:
        p = tmp_path / f"cov_{pct}.json"
        p.write_text(json.dumps({
            "totals": {"num_statements": 100, "num_branches": 20, "percent_covered": pct},
            "files": {
                "src/python/convert/a.py": {
                    "summary": {"num_statements": 50, "covered_lines": 40, "num_branches": 10, "covered_branches": 8, "percent_covered": pct},
                },
                "src/python/engine/b.py": {
                    "summary": {"num_statements": 50, "covered_lines": 40, "num_branches": 10, "covered_branches": 8, "percent_covered": pct},
                },
            },
        }), encoding="utf-8")
        return p

    summary_file = tmp_path / "summary.md"
    # Below 75.0% default ratchet must fail (exit code 1)
    assert coverage_report.main([str(_write_cov(74.9))]) == 1
    # At or above 75.0% default ratchet must pass (exit code 0) and append summary
    assert coverage_report.main([str(_write_cov(75.0)), "--summary-out", str(summary_file)]) == 0
    assert "Python Coverage Summary" in summary_file.read_text(encoding="utf-8")


def test_t1385_gpu_shaders_catalog_and_kv_q8_0_roundtrip(tmp_path: Path):
    (tmp_path / "b.wgsl").write_text("// b\n", encoding="utf-8")
    (tmp_path / "a.wgsl").write_text("// a\n", encoding="utf-8")
    catalog = load_static_wgsl_catalog(tmp_path)
    assert [name for name, _ in catalog] == ["a", "b"]
    d1 = wgsl_catalog_digest(catalog)
    d2 = wgsl_catalog_digest(list(reversed(catalog)))
    assert d1 != d2 and len(d1) == 64

    rng = np.random.default_rng(1385)
    vals = rng.normal(0.0, 1.5, size=64).astype(np.float32)
    q, scales = quantize_kv_q8_0_cpu(vals)
    restored = dequantize_kv_q8_0_cpu(q, scales)
    assert np.max(np.abs(restored - vals)) < 0.05

    with pytest.raises(ValueError, match="multiple of 32"):
        quantize_kv_q8_0_cpu(np.zeros(10, dtype=np.float32))


def test_t1385_support_report_redacts_secrets_and_strips_forbidden_keys():
    raw = "Error for user@example.com with hf_abcdefghijk12345 at /home/alice/secret.txt?token=xyz999"
    redacted = redact_sensitive_text(raw)
    assert "user@example.com" not in redacted
    assert "hf_abcdefghijk12345" not in redacted
    assert "/home/alice/secret.txt" not in redacted
    assert "xyz999" not in redacted

    payload = {
        "prompt": "do not leak",
        "hf_token": "hf_secretsecret123",
        "device": "Pixel 9",
        "nested": {"messages": ["secret"], "ok": "safe"},
    }
    clean = sanitize_value(payload)
    assert "prompt" not in clean and "hf_token" not in clean
    assert clean["device"] == "Pixel 9"
    assert "messages" not in clean["nested"] and clean["nested"]["ok"] == "safe"
