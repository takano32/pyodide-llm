"""Unit tests for scripts/ci_failure_triage.py (T2671)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from scripts.ci_failure_triage import (
    classify_log,
    fetch_failed_runs_via_gh,
    main,
    summarize_findings,
    triage_local_files,
)


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory", "oom_memory"),
        ("Error: The operation was canceled. Job timed out after 30m", "timeout"),
        ("HTTPError: 429 Too Many Requests from huggingface.co", "network_rate_limit"),
        ("HttpError: Resource not accessible by integration", "permissions_or_auth"),
        ("Error: GPUDevice lost while running WebGPU shader", "webgpu_or_browser"),
        ("src/foo.ts(10,5): error TS2322: Type 'string' is not assignable to type 'number'.", "type_or_lint"),
        ("AssertionError [ERR_ASSERTION]: expected 1 to equal 2", "assertion_or_test"),
        ("Some completely unrecognized message without keywords", "unknown"),
    ],
)
def test_classify_log_categories(sample: str, expected: str) -> None:
    cat, lines = classify_log(sample)
    assert cat == expected
    assert len(lines) == 1


def test_triage_local_dir_and_json_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a.log").write_text("error TS2304: Cannot find name 'x'\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("ECONNRESET while fetching model\n", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("not a log\n", encoding="utf-8")

    rc = main(["--log-dir", str(tmp_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["by_category"] == {"network_rate_limit": 1, "type_or_lint": 1}


def test_cli_missing_file_returns_2(tmp_path: Path) -> None:
    assert main(["--log-file", str(tmp_path / "missing.log")]) == 2


def test_fetch_failed_runs_via_gh_mocked() -> None:
    runs_json = json.dumps([{"databaseId": 101, "workflowName": "Tests", "url": "https://example/runs/101"}])
    with mock.patch("scripts.ci_failure_triage.subprocess.run") as run_mock:
        run_mock.side_effect = [
            mock.Mock(returncode=0, stdout=runs_json, stderr=""),
            mock.Mock(returncode=0, stdout="AssertionError: boom\n", stderr=""),
        ]
        findings = fetch_failed_runs_via_gh(limit=5, repo="owner/repo")
    summary = summarize_findings(findings)
    assert summary["total"] == 1
    assert summary["by_category"] == {"assertion_or_test": 1}
    assert findings[0].workflow == "Tests"
    assert findings[0].run_id == 101


def test_triage_local_files_empty() -> None:
    assert triage_local_files([]) == []
