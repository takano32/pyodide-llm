"""Unit tests for T1403 unified CI Markdown summary table generator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.ci_summary_table import (
    extract_highlight_metrics,
    extract_markdown_tables,
    format_summary_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_format_summary_markdown_includes_metadata_tables_and_metrics() -> None:
    raw = (
        "Running benchmark...\n"
        "| Threads | Speed |\n"
        "| --- | --- |\n"
        "| 1 | 12.3 tok/s |\n"
        "| 4 | 38.7 tok/s |\n"
        "acceptance rate: 74.5%\n"
        "elapsed: 14.2 s\n"
    )
    md = format_summary_markdown(
        "Threads prototype",
        raw,
        meta=[("Runner OS", "ubuntu-latest"), ("Args", "tiny-lm --threads 1,4")],
        exit_code=0,
        runner="TestCPU 4 threads",
    )
    assert "## Threads prototype — Comparison Summary" in md
    assert "| Workflow | Threads prototype |" in md
    assert "| Status | PASS |" in md
    assert "| Runner | TestCPU 4 threads |" in md
    assert "| Throughput | 38.7 tok/s |" in md
    assert "| Acceptance | 74.5% |" in md
    assert "| Elapsed | 14.2 s |" in md
    assert "### Measured Results" in md
    assert "| 4 | 38.7 tok/s |" in md
    assert "<details>" in md


def test_format_summary_markdown_marks_failure_and_escapes_pipes() -> None:
    md = format_summary_markdown(
        "Slow line",
        "timeout error",
        meta=[("Queue", "lane|fifo")],
        exit_code=1,
    )
    assert "| Status | FAIL (exit 1) |" in md
    assert r"| Queue | lane\|fifo |" in md


def test_extract_helpers_on_plain_text() -> None:
    assert extract_markdown_tables("no tables here") == []
    assert extract_highlight_metrics("nothing numeric") == []


def test_cli_appends_summary_file(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    out = tmp_path / "summary.md"
    log.write_text("| Metric | Val |\n| --- | --- |\n| Speed | 45.0 tok/s |\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/ci_summary_table.py"),
            "--workflow",
            "Draft",
            "--meta",
            "Language=ja",
            "--exit-code",
            "0",
            "--input",
            str(log),
            "--output",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    written = out.read_text(encoding="utf-8")
    assert "## Draft — Comparison Summary" in written
    assert "| Language | ja |" in written


def test_workflows_wire_ci_summary_table() -> None:
    for name in ("slow.yml", "threads.yml", "draft.yml"):
        text = (REPO_ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
        assert "scripts/ci_summary_table.py" in text, f"{name} must invoke scripts/ci_summary_table.py"
        assert "GITHUB_STEP_SUMMARY" in text, f"{name} must write to GITHUB_STEP_SUMMARY"
