#!/usr/bin/env python3
"""T2700: Compute test-efficiency balance metrics across `tests/` (Python stdlib only)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TESTS_DIR = REPO_ROOT / "tests"
SUITES: tuple[str, ...] = ("unit", "runtime", "contracts", "browser", "make")
IGNORED_PARTS = frozenset({"__pycache__", "node_modules", ".pytest_cache"})

_PY_TEST_CASE_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_[A-Za-z0-9_]*\s*\(", re.MULTILINE)
_PY_ASSERT_RE = re.compile(r"^\s*assert\b|\bpytest\.raises\s*\(", re.MULTILINE)

_TS_TEST_CASE_RE = re.compile(r"(?:^|[^\w$.])(?:it|test)(?:\.(?:each|only|skip|todo))?\s*\(", re.MULTILINE)
_TS_ASSERT_RE = re.compile(r"\bexpect\s*\(|\bassert(?:\.[A-Za-z0-9_]+)?\s*\(")


@dataclass(frozen=True)
class SuiteMetrics:
    suite: str
    fileCount: int
    pyFileCount: int
    tsFileCount: int
    testCases: int
    assertions: int
    lines: int
    bytes: int
    casesPerFile: float
    assertionsPerCase: float
    assertionDensityPer100Lines: float
    efficiencyScore: float


def classify_suite(rel_path: Path) -> str:
    """Map a path relative to `tests/` into one of the tracked suite buckets."""
    parts = rel_path.parts
    if parts and parts[0] in SUITES:
        return parts[0]
    return "other"


def _is_test_source_file(path: Path) -> bool:
    if any(part in IGNORED_PARTS for part in path.parts):
        return False
    return path.is_file() and path.suffix in {".py", ".ts"}


def _count_file_metrics(path: Path) -> tuple[int, int, int, int]:
    """Return `(test_cases, assertions, lines, bytes)` for a `.py` or `.ts` file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    line_count = len(text.splitlines())
    byte_count = len(text.encode("utf-8"))
    if path.suffix == ".py":
        cases = len(_PY_TEST_CASE_RE.findall(text))
        assertions = len(_PY_ASSERT_RE.findall(text))
    else:
        cases = len(_TS_TEST_CASE_RE.findall(text))
        assertions = len(_TS_ASSERT_RE.findall(text))
    return cases, assertions, line_count, byte_count


def _compute_efficiency_score(
    *,
    file_count: int,
    test_cases: int,
    assertions: int,
    lines: int,
) -> float:
    """Compute a bounded 0-100 efficiency balance score from modularity, case density, and assertion ratio."""
    if file_count == 0 or lines == 0:
        return 0.0
    avg_lines_per_file = lines / file_count
    # Reward concise, focused test files (~60-250 lines) and balanced assertions per 100 lines
    size_balance = min(1.0, 200.0 / max(avg_lines_per_file, 1.0))
    assertion_density = (assertions / lines) * 100.0
    density_score = min(1.0, assertion_density / 12.0)
    case_coverage = min(1.0, test_cases / max(file_count * 3.0, 1.0)) if test_cases > 0 else min(0.5, assertions / max(file_count * 4.0, 1.0))
    score = (0.35 * size_balance + 0.40 * density_score + 0.25 * case_coverage) * 100.0
    return round(min(100.0, max(0.0, score)), 2)


def _build_suite_metrics(
    suite: str,
    py_files: int,
    ts_files: int,
    cases: int,
    assertions: int,
    lines: int,
    total_bytes: int,
) -> SuiteMetrics:
    file_count = py_files + ts_files
    cases_per_file = round(cases / file_count, 2) if file_count else 0.0
    assertions_per_case = round(assertions / cases, 2) if cases else 0.0
    density = round((assertions / lines) * 100.0, 2) if lines else 0.0
    score = _compute_efficiency_score(
        file_count=file_count,
        test_cases=cases,
        assertions=assertions,
        lines=lines,
    )
    return SuiteMetrics(
        suite=suite,
        fileCount=file_count,
        pyFileCount=py_files,
        tsFileCount=ts_files,
        testCases=cases,
        assertions=assertions,
        lines=lines,
        bytes=total_bytes,
        casesPerFile=cases_per_file,
        assertionsPerCase=assertions_per_case,
        assertionDensityPer100Lines=density,
        efficiencyScore=score,
    )


def compute_efficiency_report(tests_dir: Path = DEFAULT_TESTS_DIR) -> dict[str, object]:
    """Scan `tests_dir` and return deterministic per-suite and overall test-efficiency metrics."""
    directory = Path(tests_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Tests directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Tests path is not a directory: {directory}")

    buckets: dict[str, list[int]] = {
        name: [0, 0, 0, 0, 0, 0] for name in (*SUITES, "other")
    }  # [py_files, ts_files, cases, assertions, lines, bytes]

    for path in sorted(directory.rglob("*")):
        if not _is_test_source_file(path):
            continue
        rel = path.relative_to(directory)
        suite = classify_suite(rel)
        cases, assertions, lines, size_bytes = _count_file_metrics(path)
        acc = buckets[suite]
        if path.suffix == ".py":
            acc[0] += 1
        else:
            acc[1] += 1
        acc[2] += cases
        acc[3] += assertions
        acc[4] += lines
        acc[5] += size_bytes

    suite_rows = [
        _build_suite_metrics(name, *buckets[name])
        for name in (*SUITES, "other")
        if name in SUITES or sum(buckets[name][:2]) > 0
    ]

    totals = [sum(buckets[name][i] for name in buckets) for i in range(6)]
    overall = _build_suite_metrics("total", *totals)

    return {
        "testsDir": str(directory),
        "suites": [asdict(row) for row in suite_rows],
        "overall": asdict(overall),
    }


def format_markdown_report(report: dict[str, object]) -> str:
    """Render a concise Markdown table for CI summaries or terminal inspection."""
    suites = report.get("suites")
    overall = report.get("overall")
    if not isinstance(suites, list) or not isinstance(overall, dict):
        raise ValueError("Invalid efficiency report structure")

    lines = [
        "## Test Efficiency Balance Report",
        "",
        "| Suite | Files (Py/TS) | Cases | Assertions | Lines | Density / 100L | Score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    raw_rows: list[Any] = [*cast(list[Any], suites), overall]
    rows: list[dict[str, Any]] = [
        cast(dict[str, Any], item) for item in raw_rows if isinstance(item, dict)
    ]
    for row in rows:
        label = "**total**" if row.get("suite") == "total" else str(row.get("suite"))
        files_col = f"{row.get('fileCount')} ({row.get('pyFileCount')}/{row.get('tsFileCount')})"
        lines.append(
            f"| {label} | {files_col} | {row.get('testCases')} | {row.get('assertions')} | "
            f"{row.get('lines')} | {row.get('assertionDensityPer100Lines'):.2f} | "
            f"{row.get('efficiencyScore'):.2f} |"
        )
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute test-efficiency balance metrics across tests/."
    )
    parser.add_argument(
        "--tests-dir",
        type=Path,
        default=DEFAULT_TESTS_DIR,
        help="Root directory of tests (default: tests/).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Alias for --format json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_format = "json" if args.json else args.format

    try:
        report = compute_efficiency_report(args.tests_dir)
        if output_format == "json":
            sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        else:
            sys.stdout.write(format_markdown_report(report))
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"test_efficiency_score: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
