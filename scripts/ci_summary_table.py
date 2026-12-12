#!/usr/bin/env python3
"""Unified Markdown summary table generator for CI workflows (T1403).

Formats raw execution logs from `slow.yml`, `threads.yml`, and `draft.yml`
into a consistent GitHub Actions Job Summary Markdown structure so runs
across runners, models, and parameters are directly comparable.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import sys
from pathlib import Path

_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Throughput", re.compile(r"(\d+(?:\.\d+)?\s*tok/s)", re.IGNORECASE)),
    ("Acceptance", re.compile(r"(?:accept(?:ance)?(?:\s+rate)?[:=\s]+)(\d+(?:\.\d+)?%?)", re.IGNORECASE)),
    ("Elapsed", re.compile(r"(?:elapsed|time|duration)[:=\s]+(\d+(?:\.\d+)?\s*(?:ms|s|min))", re.IGNORECASE)),
)


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def extract_markdown_tables(raw_output: str) -> list[str]:
    """Extract contiguous Markdown pipe-table blocks from raw tool output."""
    tables: list[str] = []
    current: list[str] = []
    for line in raw_output.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            current.append(stripped)
        else:
            if len(current) >= 2 and any("---" in row for row in current[:2]):
                tables.append("\n".join(current))
            current = []
    if len(current) >= 2 and any("---" in row for row in current[:2]):
        tables.append("\n".join(current))
    return tables


def extract_highlight_metrics(raw_output: str) -> list[tuple[str, str]]:
    """Extract common benchmark/performance metrics from raw text when present."""
    found: list[tuple[str, str]] = []
    for label, pattern in _METRIC_PATTERNS:
        matches = pattern.findall(raw_output)
        if matches:
            found.append((label, matches[-1].strip()))
    return found


def format_summary_markdown(
    workflow: str,
    raw_output: str,
    *,
    meta: list[tuple[str, str]] | None = None,
    exit_code: int = 0,
    runner: str | None = None,
) -> str:
    """Build a standardized Markdown summary section for GitHub Step Summary."""
    status = "PASS" if exit_code == 0 else f"FAIL (exit {exit_code})"
    runner_label = runner or f"{platform.system()} {platform.machine()}"

    rows: list[tuple[str, str]] = [
        ("Workflow", workflow),
        ("Status", status),
        ("Runner", runner_label),
    ]
    for key, val in meta or []:
        rows.append((key, val))
    for key, val in extract_highlight_metrics(raw_output):
        rows.append((key, val))

    lines: list[str] = [
        f"## {workflow} — Comparison Summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
    ]
    for key, val in rows:
        lines.append(f"| {_escape_cell(key)} | {_escape_cell(val)} |")

    tables = extract_markdown_tables(raw_output)
    if tables:
        lines.extend(["", "### Measured Results", ""])
        for table in tables:
            lines.append(table)
            lines.append("")

    trimmed = raw_output.strip()
    if trimmed:
        lines.extend(
            [
                "<details>",
                "<summary>Raw output</summary>",
                "",
                "```text",
                trimmed,
                "```",
                "",
                "</details>",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _parse_meta(items: list[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            parsed.append((k.strip(), v.strip()))
        else:
            parsed.append((item.strip(), ""))
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Format CI workflow output as a unified Markdown summary table.")
    parser.add_argument("--workflow", required=True, help="Workflow label (e.g. slow, threads, draft)")
    parser.add_argument("--meta", action="append", default=[], help="Metadata key=value pair (repeatable)")
    parser.add_argument("--exit-code", type=int, default=0, help="Command exit code")
    parser.add_argument("--runner", default=None, help="Runner description override")
    parser.add_argument("--input", default=None, help="Input log file path (defaults to stdin)")
    parser.add_argument("--output", default=None, help="Append Markdown summary to this file (defaults to stdout)")
    args = parser.parse_args(argv)

    raw_output = Path(args.input).read_text(encoding="utf-8", errors="replace") if args.input else sys.stdin.read()
    md = format_summary_markdown(
        args.workflow,
        raw_output,
        meta=_parse_meta(args.meta),
        exit_code=args.exit_code,
        runner=args.runner or os.environ.get("RUNNER_OS"),
    )

    if args.output:
        with Path(args.output).open("a", encoding="utf-8") as fh:
            fh.write("\n" + md)
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
