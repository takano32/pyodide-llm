"""tests/unit/test_gen_schema.py (T2617): Unit tests for scripts/gen_schema.py CLI, determinism, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import gen_schema


def test_generate_targets_is_deterministic() -> None:
    packings_doc, families_doc = gen_schema.load_schemas()
    first = gen_schema.generate_targets(packings_doc, families_doc)
    second = gen_schema.generate_targets(packings_doc, families_doc)
    assert first == second
    assert len(first) == 3


def test_cli_check_passes_with_zero_drift() -> None:
    assert gen_schema.main(["--check"]) == 0


def test_cli_rejects_unknown_arguments() -> None:
    with pytest.raises(SystemExit) as exc_info:
        gen_schema.main(["--unknown-flag"])
    assert exc_info.value.code == 2


def test_drift_detection_reports_modified_and_missing_targets(tmp_path: Path) -> None:
    missing = tmp_path / "missing.py"
    changed = tmp_path / "changed.py"
    changed.write_text("stale content\n", encoding="utf-8")
    errors = gen_schema.check_generated_drift({missing: "expected\n", changed: "expected\n"})
    assert len(errors) == 2


def test_load_schemas_rejects_missing_or_malformed_files(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError):
        gen_schema.load_schemas(packings_path=missing)

    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid packings schema"):
        gen_schema.load_schemas(packings_path=bad)
