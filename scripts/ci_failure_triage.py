#!/usr/bin/env python3
"""Collect and classify failed GitHub Actions workflow logs in one command (T2671).

Supports both live collection via `gh` CLI and offline analysis of local log files/directories.

Usage:
    python3 scripts/ci_failure_triage.py --limit 10 [--json]
    python3 scripts/ci_failure_triage.py --log-file path/to/failed.log [--json]
    python3 scripts/ci_failure_triage.py --log-dir path/to/logs/ [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "oom_memory",
        re.compile(
            r"out of memory|oomkilled|javascript heap out of memory|memoryerror|exit code 137|cannot allocate memory",
            re.IGNORECASE,
        ),
    ),
    (
        "timeout",
        re.compile(
            r"timed out|etimedout|deadline exceeded|exceeded the maximum execution time|the operation was canceled",
            re.IGNORECASE,
        ),
    ),
    (
        "network_rate_limit",
        re.compile(
            r"\b(429|502|503|504)\b|econnreset|econnrefused|connectionreseterror|rate limit|socket hang up|temporary failure in name resolution",
            re.IGNORECASE,
        ),
    ),
    (
        "permissions_or_auth",
        re.compile(
            r"resource not accessible by integration|permission denied|http 401|http 403|bad credentials|not authorized",
            re.IGNORECASE,
        ),
    ),
    (
        "webgpu_or_browser",
        re.compile(
            r"webgpu|gpudevice|device lost|targetclosederror|browser has been closed|playwright|chromium.*crash|dawn",
            re.IGNORECASE,
        ),
    ),
    (
        "type_or_lint",
        re.compile(
            r"\berror TS\d{4}:|\bbiome\b|\bruff\b|\bpyright\b|\bmypy\b|SyntaxError:",
            re.IGNORECASE,
        ),
    ),
    (
        "assertion_or_test",
        re.compile(
            r"AssertionError|ERR_ASSERTION|\bFAIL\b|\bFAILED\b|No test suite found|AssertionError:",
        ),
    ),
)


@dataclass(frozen=True)
class FailureFinding:
    source: str
    category: str
    matched_lines: tuple[str, ...]
    workflow: str = ""
    run_id: int | None = None
    url: str = ""


def classify_log(text: str, *, max_lines: int = 5) -> tuple[str, tuple[str, ...]]:
    """Classify failure log text and return ``(category, sample_matched_lines)``."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for category, pattern in CATEGORY_PATTERNS:
        hits = [line for line in lines if pattern.search(line)]
        if hits:
            return category, tuple(hits[:max_lines])
    tail = tuple(lines[-max_lines:]) if lines else ()
    return "unknown", tail


def triage_local_files(paths: list[Path]) -> list[FailureFinding]:
    """Classify one or more local log files."""
    findings: list[FailureFinding] = []
    for path in sorted(paths):
        text = path.read_text(encoding="utf-8", errors="replace")
        category, matched = classify_log(text)
        findings.append(FailureFinding(source=str(path), category=category, matched_lines=matched))
    return findings


def fetch_failed_runs_via_gh(limit: int = 10, repo: str | None = None, timeout: int = 30) -> list[FailureFinding]:
    """Fetch recent failed workflow runs using `gh` CLI and classify their failed logs."""
    cmd = [
        "gh",
        "run",
        "list",
        "--status",
        "failure",
        "--limit",
        str(limit),
        "--json",
        "databaseId,workflowName,url,headBranch",
    ]
    if repo:
        cmd.extend(["--repo", repo])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh run list failed (exit {proc.returncode}): {proc.stderr.strip()}")
    runs = json.loads(proc.stdout or "[]")
    findings: list[FailureFinding] = []
    for run in runs:
        run_id = int(run["databaseId"])
        wf = str(run.get("workflowName") or "")
        url = str(run.get("url") or "")
        log_cmd = ["gh", "run", "view", str(run_id), "--log-failed"]
        if repo:
            log_cmd.extend(["--repo", repo])
        log_proc = subprocess.run(log_cmd, capture_output=True, text=True, timeout=timeout, check=False)
        log_text = log_proc.stdout if log_proc.returncode == 0 else log_proc.stderr
        category, matched = classify_log(log_text)
        findings.append(
            FailureFinding(
                source=f"run:{run_id}",
                category=category,
                matched_lines=matched,
                workflow=wf,
                run_id=run_id,
                url=url,
            )
        )
    return findings


def summarize_findings(findings: list[FailureFinding]) -> dict[str, object]:
    """Build a JSON-serializable summary dict with category counts."""
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.category] = counts.get(finding.category, 0) + 1
    return {
        "total": len(findings),
        "by_category": dict(sorted(counts.items())),
        "findings": [asdict(f) for f in findings],
    }


def format_text_report(findings: list[FailureFinding]) -> str:
    if not findings:
        return "ci_failure_triage: no failures found"
    summary = summarize_findings(findings)
    raw_counts = summary["by_category"]
    assert isinstance(raw_counts, dict)
    counts = cast(dict[str, int], raw_counts)
    header = f"ci_failure_triage: {len(findings)} failure(s) — " + ", ".join(
        f"{cat}={cnt}" for cat, cnt in counts.items()
    )
    out = [header]
    for f in findings:
        label = f"{f.workflow} ({f.source})" if f.workflow else f.source
        out.append(f"- [{f.category}] {label}" + (f" {f.url}" if f.url else ""))
        out.extend(f"    {line[:200]}" for line in f.matched_lines[:2])
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect and classify failed GitHub Actions workflow logs.")
    parser.add_argument("--log-file", type=Path, help="Classify a single local log file.")
    parser.add_argument("--log-dir", type=Path, help="Classify all *.log / *.txt files in a directory.")
    parser.add_argument("--limit", type=int, default=10, help="Max failed runs to fetch via gh CLI (default: 10).")
    parser.add_argument("--repo", help="Optional OWNER/REPO passed to gh CLI.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary.")
    args = parser.parse_args(argv)

    try:
        if args.log_file:
            if not args.log_file.is_file():
                print(f"ci_failure_triage: file not found: {args.log_file}", file=sys.stderr)
                return 2
            findings = triage_local_files([args.log_file])
        elif args.log_dir:
            if not args.log_dir.is_dir():
                print(f"ci_failure_triage: directory not found: {args.log_dir}", file=sys.stderr)
                return 2
            files = [p for p in args.log_dir.iterdir() if p.is_file() and p.suffix in {".log", ".txt"}]
            findings = triage_local_files(files)
        else:
            findings = fetch_failed_runs_via_gh(limit=args.limit, repo=args.repo)
    except (OSError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        print(f"ci_failure_triage: error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(summarize_findings(findings), ensure_ascii=False, indent=2))
    else:
        print(format_text_report(findings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
