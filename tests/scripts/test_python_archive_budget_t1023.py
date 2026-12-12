import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import python_archive as pa


def test_python_archive_budgets_and_purity():
    report = pa.audit_archives("src/python")
    assert report["ok"] is True, f"Archive audit violations: {report['violations']}"
    for row in [*report["main"], *report["features"]]:
        assert row["within_budget"] is True
        assert row["forbidden_files"] == []
        assert row["compression_ratio"] < 0.55


def test_python_archive_budget_gate_catches_overflow():
    tight = pa.audit_archives("src/python", archive_budgets={"engine.zip": 100, "converter.zip": 100})
    assert tight["ok"] is False
    assert any("engine.zip exceeds budget" in v for v in tight["violations"])
