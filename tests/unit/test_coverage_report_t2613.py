"""T2613: Unit tests for scripts/coverage_report.py covering CLI argument validation,
missing/malformed input handling, deterministic output, and repeatable execution.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import coverage_report


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = coverage_report.main(list(args))
            rc = 0 if result is None else int(result)
        except SystemExit as exc:
            code = exc.code
            if code is None:
                rc = 0
            elif isinstance(code, int):
                rc = code
            else:
                print(code, file=stderr)
                rc = 1
    return SimpleNamespace(returncode=rc, stdout=stdout.getvalue(), stderr=stderr.getvalue())


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sample_payload(
    *,
    percent_covered: float = 82.4,
    files: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "totals": {
            "num_statements": 120,
            "num_branches": 20,
            "percent_covered": percent_covered,
        },
        "files": files
        if files is not None
        else {
            "src/python/convert/alpha.py": {
                "summary": {
                    "num_statements": 40,
                    "covered_lines": 36,
                    "num_branches": 10,
                    "covered_branches": 8,
                    "percent_covered": 88.0,
                }
            },
            "src/python/engine/beta.py": {
                "summary": {
                    "num_statements": 50,
                    "covered_lines": 40,
                    "num_branches": 10,
                    "covered_branches": 6,
                    "percent_covered": 76.7,
                }
            },
            "src/python/engine/empty.py": {
                "summary": {
                    "num_statements": 0,
                    "covered_lines": 0,
                    "num_branches": 0,
                    "covered_branches": 0,
                    "percent_covered": 100.0,
                }
            },
        },
    }


@pytest.mark.parametrize("bad_min", ["-0.1", "100.1", "nan", "inf", "-inf"])
def test_cli_rejects_out_of_range_or_non_finite_min_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_min: str
) -> None:
    cov = _write_json(tmp_path / "cov.json", _sample_payload())
    rc = coverage_report.main([str(cov), f"--min-total={bad_min}"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "ERROR" in captured.err
    assert "--min-total" in captured.err


def test_cli_missing_file_and_directory_input_return_error_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "does_not_exist.json"
    assert coverage_report.main([str(missing)]) == 2
    assert "not found" in capsys.readouterr().err

    assert coverage_report.main([str(tmp_path)]) == 2
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "raw_content",
    [
        "{not valid json",
        "[]",
        json.dumps({"files": [], "totals": {}}),
        json.dumps({"files": {}, "totals": []}),
        json.dumps({"files": {"a.py": "bad"}, "totals": {}}),
        json.dumps({"files": {"a.py": {"summary": "bad"}}, "totals": {}}),
        json.dumps({"files": {}, "totals": {"percent_covered": "not-a-number"}}),
    ],
)
def test_malformed_json_and_invalid_schema_return_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], raw_content: str
) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(raw_content, encoding="utf-8")
    rc = coverage_report.main([str(bad_file)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "ERROR" in captured.err


def test_summary_out_directory_error_returns_code_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cov = _write_json(tmp_path / "cov.json", _sample_payload())
    rc = coverage_report.main([str(cov), "--summary-out", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "ERROR" in captured.err


def test_ratchet_boundary_pass_and_fail_and_summary_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    below = _write_json(tmp_path / "below.json", _sample_payload(percent_covered=74.94))
    assert coverage_report.main([str(below), "--min-total", "75.0"]) == 1
    assert "FAIL" in capsys.readouterr().err

    at_min = _write_json(tmp_path / "at_min.json", _sample_payload(percent_covered=75.0))
    summary_path = tmp_path / "nested" / "summary.md"
    assert coverage_report.main([str(at_min), "--min-total", "75.0", "--summary-out", str(summary_path)]) == 0
    out = capsys.readouterr().out
    assert "coverage_report: OK (75.0% >= ratchet min 75.0%)" in out
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "## Python Coverage Summary (T946)" in summary_text
    assert "`src/python/convert/`" in summary_text
    assert "`src/python/engine/`" in summary_text
    assert "empty.py" not in summary_text


def test_deterministic_output_independent_of_dict_insertion_order_and_top10_cap() -> None:
    files_a: dict[str, Any] = {}
    for idx in range(12):
        # Deliberately create ties on both percent_covered (50.0) and num_statements (10)
        name = f"src/python/engine/mod_{11 - idx:02d}.py"
        files_a[name] = {
            "summary": {
                "num_statements": 10,
                "covered_lines": 5,
                "num_branches": 0,
                "covered_branches": 0,
                "percent_covered": 50.0,
            }
        }
    files_b = dict(reversed(list(files_a.items())))

    md_a, pct_a = coverage_report.build_markdown_summary(_sample_payload(files=files_a), 75.0)
    md_b, pct_b = coverage_report.build_markdown_summary(_sample_payload(files=files_b), 75.0)

    assert pct_a == pct_b
    assert md_a == md_b

    # Must cap at 10 rows and break ties lexicographically (mod_00.py through mod_09.py)
    module_rows = [line for line in md_a.splitlines() if line.startswith("| `src/python/engine/mod_")]
    assert len(module_rows) == 10
    assert module_rows[0].startswith("| `src/python/engine/mod_00.py` |")
    assert module_rows[-1].startswith("| `src/python/engine/mod_09.py` |")


def test_subprocess_cli_idempotent_stdout_across_runs(tmp_path: Path) -> None:
    cov = _write_json(tmp_path / "cov.json", _sample_payload(percent_covered=80.0))
    run1 = _run_cli(str(cov), "--min-total", "75.0")
    run2 = _run_cli(str(cov), "--min-total", "75.0")
    assert run1.returncode == 0
    assert run2.returncode == 0
    assert run1.stdout == run2.stdout
    assert run1.stderr == ""
    assert run2.stderr == ""
