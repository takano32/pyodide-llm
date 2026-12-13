"""T2699: Unit tests for scripts/ci/workflow_health_summary.py covering real repo
`.github/workflows/` Markdown/JSON reporting and synthetic `--strict` hygiene checks.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "workflow_health_summary.py"

if str(ROOT / "scripts" / "ci") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import workflow_health_summary


def test_real_workflows_produce_valid_json_and_markdown_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_json = workflow_health_summary.main(["--format", "json", "--strict"])
    captured_json = capsys.readouterr()
    assert rc_json == 0
    assert captured_json.err == ""

    payload = json.loads(captured_json.out)
    assert payload["totalWorkflows"] >= 15
    assert payload["healthyWorkflows"] == payload["totalWorkflows"]
    assert payload["unhealthyWorkflows"] == 0
    assert payload["totalJobs"] == payload["jobsWithTimeout"]

    filenames = {wf["filename"] for wf in payload["workflows"]}
    assert {"tests.yml", "coi.yml", "deploy.yml", "catalog-links.yml"}.issubset(filenames)
    for wf in payload["workflows"]:
        assert wf["has_permissions"] is True
        assert wf["timeout_coverage"] == 100.0
        assert wf["status"] == "healthy"
        assert isinstance(wf["triggers"], list) and len(wf["triggers"]) >= 1

    rc_md = workflow_health_summary.main(["--format", "markdown"])
    captured_md = capsys.readouterr()
    assert rc_md == 0
    assert "# CI Workflow Health Summary (T2699)" in captured_md.out
    assert "| `tests.yml` |" in captured_md.out
    assert "| `coi.yml` |" in captured_md.out


def test_strict_detects_missing_permissions_and_timeout_minutes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "good.yml").write_text(
        """name: Good
on:
  push:
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/upload-artifact@v4
        with:
          retention-days: 7
""",
        encoding="utf-8",
    )
    (tmp_path / "bad.yml").write_text(
        """name: Bad
on:
  pull_request:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: echo hi
""",
        encoding="utf-8",
    )

    rc = workflow_health_summary.main(
        ["--workflows-dir", str(tmp_path), "--format", "json", "--strict"]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "FAIL" in captured.err

    payload = json.loads(captured.out)
    assert payload["totalWorkflows"] == 2
    assert payload["healthyWorkflows"] == 1
    assert payload["unhealthyWorkflows"] == 1

    by_file = {wf["filename"]: wf for wf in payload["workflows"]}
    assert by_file["good.yml"]["status"] == "healthy"
    assert by_file["good.yml"]["uses_retention_days"] is True
    assert by_file["good.yml"]["retention_days_values"] == [7]

    assert by_file["bad.yml"]["status"] == "needs_attention"
    assert by_file["bad.yml"]["has_permissions"] is False
    assert by_file["bad.yml"]["timeout_coverage"] == 0.0
    assert any("timeout-minutes" in issue for issue in by_file["bad.yml"]["issues"])
    assert any("permissions" in issue for issue in by_file["bad.yml"]["issues"])


def test_missing_or_empty_directory_returns_error_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_missing = workflow_health_summary.main(["--workflows-dir", str(tmp_path / "nope")])
    assert rc_missing == 2
    assert "ERROR" in capsys.readouterr().err

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    rc_empty = workflow_health_summary.main(["--workflows-dir", str(empty_dir)])
    assert rc_empty == 2
    assert "ERROR" in capsys.readouterr().err


def test_subprocess_cli_deterministic_json_output() -> None:
    run1 = subprocess.run(
        [sys.executable, str(SCRIPT), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    run2 = subprocess.run(
        [sys.executable, str(SCRIPT), "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run1.returncode == 0
    assert run2.returncode == 0
    assert run1.stdout == run2.stdout
