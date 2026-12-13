"""Unit tests for T2611: CLI argument validation, error handling, structural validation,
deterministic output, and idempotency of scripts/ci/check_workflows.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "ci" / "check_workflows.py"
if str(ROOT / "scripts" / "ci") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import check_workflows

VALID_WORKFLOW = """\
name: CI
on: [push]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: echo hello
      - name: Check
        run: |
          echo world
"""


def test_audit_valid_workflows_is_deterministic_and_sorted(tmp_path: Path) -> None:
    (tmp_path / "z-deploy.yaml").write_text(VALID_WORKFLOW, encoding="utf-8")
    (tmp_path / "a-ci.yml").write_text(VALID_WORKFLOW, encoding="utf-8")
    (tmp_path / "README.md").write_text("ignored", encoding="utf-8")

    first = check_workflows.audit_workflows(tmp_path, strict=True)
    second = check_workflows.audit_workflows(tmp_path, strict=True)

    assert first == second
    assert list(first.keys()) == ["a-ci.yml", "z-deploy.yaml"]
    assert first == {"a-ci.yml": 2, "z-deploy.yaml": 2}


def test_cli_json_output_is_deterministic_and_idempotent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "ci.yml").write_text(VALID_WORKFLOW, encoding="utf-8")

    rc1 = check_workflows.main(["--workflows-dir", str(tmp_path), "--strict", "--json"])
    out1 = capsys.readouterr()
    rc2 = check_workflows.main(["--workflows-dir", str(tmp_path), "--strict", "--json"])
    out2 = capsys.readouterr()

    assert rc1 == 0
    assert rc2 == 0
    assert out1.err == ""
    assert out1.out == out2.out
    assert json.loads(out1.out) == {
        "counts": {"ci.yml": 2},
        "totalRuns": 2,
        "totalWorkflows": 1,
    }


@pytest.mark.parametrize(
    ("content", "expected_error"),
    [
        ("   \n", "workflow file is empty"),
        ("name: Bad\non: [push]\njobs:\n\ttest:\n", "tab indentation"),
        ("name: NoTrigger\njobs:\n  test:\n    runs-on: ubuntu-latest\n", "missing top-level 'on:'"),
        ("name: NoJobs\non: [push]\n", "missing top-level 'jobs:'"),
    ],
)
def test_strict_mode_rejects_broken_workflows(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
    expected_error: str,
) -> None:
    (tmp_path / "broken.yml").write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=expected_error):
        check_workflows.audit_workflows(tmp_path, strict=True)

    rc = check_workflows.main(["--workflows-dir", str(tmp_path), "--strict"])
    assert rc == 1
    assert expected_error in capsys.readouterr().err


def test_corrupt_utf8_empty_dir_missing_dir_and_invalid_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing directory fails cleanly with exit code 1.
    missing = tmp_path / "no-such-dir"
    with pytest.raises(FileNotFoundError):
        check_workflows.list_workflows(missing)
    rc_missing = check_workflows.main(["--workflows-dir", str(missing)])
    assert rc_missing == 1
    assert "Workflows directory not found" in capsys.readouterr().err

    # Empty directory fails in --strict mode.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert check_workflows.audit_workflows(empty_dir, strict=False) == {}
    rc_empty = check_workflows.main(["--workflows-dir", str(empty_dir), "--strict"])
    assert rc_empty == 1
    assert "No workflow files found" in capsys.readouterr().err

    # Non-UTF-8 workflow file fails cleanly.
    bad_utf8_dir = tmp_path / "bad_utf8"
    bad_utf8_dir.mkdir()
    (bad_utf8_dir / "corrupt.yml").write_bytes(b"\xff\xfe\x00\x80")
    rc_utf8 = check_workflows.main(["--workflows-dir", str(bad_utf8_dir)])
    assert rc_utf8 == 1
    assert "invalid UTF-8" in capsys.readouterr().err

    # Unknown CLI argument fails cleanly with argparse exit code 2.
    with pytest.raises(SystemExit) as exc_info:
        check_workflows.main(["--bogus-flag"])
    assert exc_info.value.code == 2


def test_subprocess_cli_strict_passes_on_real_repo_workflows() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert proc.stdout.startswith("check_workflows: ok (")
