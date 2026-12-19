"""T2700: Unit tests for scripts/ci/test_efficiency_score.py."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ci import test_efficiency_score as tes


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = tes.main(list(args))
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


def test_real_tests_tree_reports_expected_suites_and_deterministic_json() -> None:
    first = _run_cli("--json")
    second = _run_cli("--format", "json")
    assert first.returncode == 0
    assert second.returncode == 0
    assert first.stderr == ""
    assert first.stdout == second.stdout

    report = json.loads(first.stdout)
    suites = {row["suite"]: row for row in report["suites"]}
    for expected_suite in ("unit", "runtime", "contracts", "browser", "make"):
        assert expected_suite in suites
        assert suites[expected_suite]["fileCount"] > 0

    overall = report["overall"]
    assert overall["fileCount"] > 500
    assert overall["testCases"] > 1000
    assert overall["assertions"] > 1000
    assert 0.0 < overall["efficiencyScore"] <= 100.0


def test_empty_tests_dir_returns_zero_metrics(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_tests"
    empty_dir.mkdir()

    proc = _run_cli("--tests-dir", str(empty_dir), "--json")
    assert proc.returncode == 0
    assert proc.stderr == ""
    report = json.loads(proc.stdout)
    assert report["overall"]["fileCount"] == 0
    assert report["overall"]["testCases"] == 0
    assert report["overall"]["assertions"] == 0
    assert report["overall"]["efficiencyScore"] == 0.0
    assert [row["suite"] for row in report["suites"]] == ["unit", "runtime", "contracts", "browser", "make"]


def test_synthetic_py_and_ts_fixture_metrics_and_markdown(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    (tests_dir / "unit").mkdir(parents=True)
    (tests_dir / "contracts").mkdir(parents=True)
    (tests_dir / "unit" / "__pycache__").mkdir()
    (tests_dir / "unit" / "__pycache__" / "ignored.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")

    (tests_dir / "unit" / "test_sample.py").write_text(
        "def test_one():\n    assert 1 + 1 == 2\n    assert True\n\n"
        "async def test_two():\n    assert 'a'.upper() == 'A'\n",
        encoding="utf-8",
    )
    (tests_dir / "unit" / "sample.test.ts").write_text(
        'import { describe, expect, it } from "vitest";\n'
        'describe("s", () => {\n'
        '  it("a", () => { expect(1).toBe(1); });\n'
        '  test("b", () => { expect(2).toBe(2); });\n'
        "});\n",
        encoding="utf-8",
    )
    (tests_dir / "contracts" / "smoke-check.ts").write_text(
        'import assert from "node:assert/strict";\nassert.equal(1, 1);\n',
        encoding="utf-8",
    )

    report = tes.compute_efficiency_report(tests_dir)
    suites = {row["suite"]: row for row in report["suites"]}

    unit = suites["unit"]
    assert unit["fileCount"] == 2
    assert unit["pyFileCount"] == 1
    assert unit["tsFileCount"] == 1
    assert unit["testCases"] == 4
    assert unit["assertions"] == 5
    assert unit["casesPerFile"] == 2.0
    assert unit["assertionsPerCase"] == 1.25
    assert unit["efficiencyScore"] > 0.0

    contracts = suites["contracts"]
    assert contracts["fileCount"] == 1
    assert contracts["tsFileCount"] == 1
    assert contracts["assertions"] == 1

    overall = report["overall"]
    assert overall["fileCount"] == 3
    assert overall["testCases"] == 4
    assert overall["assertions"] == 6

    md_proc = _run_cli("--tests-dir", str(tests_dir), "--format", "markdown")
    assert md_proc.returncode == 0
    assert md_proc.stderr == ""
    assert "## Test Efficiency Balance Report" in md_proc.stdout
    assert "| unit | 2 (1/1) | 4 | 5 |" in md_proc.stdout
    assert "| **total** | 3 (1/2) | 4 | 6 |" in md_proc.stdout


def test_missing_or_invalid_tests_dir_fails_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("x", encoding="utf-8")

    for bad_path in (missing, file_path):
        proc = _run_cli("--tests-dir", str(bad_path))
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr.startswith("test_efficiency_score: error:")
        assert "Traceback" not in proc.stderr

    with pytest.raises(FileNotFoundError):
        tes.compute_efficiency_report(missing)
    with pytest.raises(NotADirectoryError):
        tes.compute_efficiency_report(file_path)


def test_cli_help_and_invalid_format_rejected() -> None:
    help_proc = _run_cli("--help")
    assert help_proc.returncode == 0
    assert "--tests-dir" in help_proc.stdout
    assert "--format" in help_proc.stdout
    assert "--json" in help_proc.stdout

    bad_fmt = _run_cli("--format", "xml")
    assert bad_fmt.returncode == 2
    assert "invalid choice" in bad_fmt.stderr
