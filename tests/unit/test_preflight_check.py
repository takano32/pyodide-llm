"""Unit tests for T1408 one-command local preflight script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.preflight_check import DEFAULT_STEPS, StepResult, format_results_table, select_steps
from scripts.preflight_check import main as preflight_main

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_steps_cover_all_required_gates() -> None:
    names = [s.name for s in DEFAULT_STEPS]
    assert names == [
        "types",
        "silent-check",
        "workflows-check",
        "ledger",
        "task-ledger-check",
        "python-ts-boundary",
        "validate_wgsl",
        "build",
        "dist-check",
    ]


def test_select_steps_filtering_and_unknown_rejection() -> None:
    assert [s.name for s in select_steps(only=["types", "ledger"])] == ["types", "ledger"]
    assert "build" not in [s.name for s in select_steps(skip=["build", "dist-check"])]
    with pytest.raises(ValueError, match="Unknown preflight step"):
        select_steps(only=["nonexistent"])


def test_format_results_table_and_dry_run_json(capsys: pytest.CaptureFixture[str]) -> None:
    table = format_results_table([StepResult("types", True, 1.25, 0), StepResult("build", False, 3.5, 1)])
    assert "| types | PASS | 1.25s |" in table
    assert "| build | FAIL (exit 1) | 3.50s |" in table
    assert "| **Total** | **FAIL** | **4.75s** |" in table

    rc = preflight_main(["--dry-run", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert len(payload["steps"]) == 9


def test_package_json_exposes_preflight_script() -> None:
    pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    assert pkg["scripts"]["preflight"] == "python3 scripts/preflight_check.py"
