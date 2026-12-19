#!/usr/bin/env python3
"""scripts/ci/workflow_health_summary.py (T2699):
Inspect `.github/workflows/*.yml` and generate a structured CI health summary
in Markdown or JSON format, with optional `--strict` hygiene enforcement.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKFLOWS_DIR = ROOT / ".github" / "workflows"


@dataclass(frozen=True)
class WorkflowHealth:
    filename: str
    name: str
    triggers: list[str]
    job_count: int
    jobs_with_timeout: int
    timeout_coverage: float
    has_permissions: bool
    uses_retention_days: bool
    retention_days_values: list[int]
    issues: list[str]
    status: str


def _extract_triggers(data: dict[Any, Any]) -> list[str]:
    # PyYAML 1.1 parses bare `on:` as boolean True
    raw_on = data.get("on") if "on" in data else data.get(True)
    if isinstance(raw_on, str):
        return [raw_on]
    if isinstance(raw_on, list):
        return sorted(str(item) for item in cast(list[Any], raw_on))
    if isinstance(raw_on, dict):
        return sorted(str(k) for k in cast(dict[Any, Any], raw_on))
    return []


def _collect_retention_days(jobs: dict[str, Any]) -> list[int]:
    values: list[int] = []
    for raw_job in jobs.values():
        if not isinstance(raw_job, dict):
            continue
        job_dict = cast(dict[str, Any], raw_job)
        raw_steps = job_dict.get("steps")
        if not isinstance(raw_steps, list):
            continue
        for raw_step in cast(list[Any], raw_steps):
            if not isinstance(raw_step, dict):
                continue
            step_dict = cast(dict[str, Any], raw_step)
            raw_with = step_dict.get("with")
            if isinstance(raw_with, dict) and "retention-days" in raw_with:
                raw_val = cast(dict[str, Any], raw_with)["retention-days"]
                if isinstance(raw_val, int) and not isinstance(raw_val, bool):
                    values.append(raw_val)
    return values


def inspect_workflow(path: Path) -> WorkflowHealth:
    text = path.read_text(encoding="utf-8")
    issues: list[str] = []
    if "\t" in text:
        issues.append("contains tab indentation")

    raw_parsed: Any = yaml.safe_load(text)
    if not isinstance(raw_parsed, dict):
        raise ValueError(f"{path.name}: workflow YAML root must be a mapping")
    parsed = cast(dict[Any, Any], raw_parsed)

    wf_name = str(parsed.get("name") or path.stem)
    triggers = _extract_triggers(parsed)
    if not triggers:
        issues.append("missing triggers ('on:')")

    raw_jobs = parsed.get("jobs")
    jobs: dict[str, Any] = cast(dict[str, Any], raw_jobs) if isinstance(raw_jobs, dict) else {}
    if not jobs:
        issues.append("missing or empty 'jobs:'")

    top_perms = parsed.get("permissions")
    if top_perms == "write-all":
        issues.append("uses forbidden 'permissions: write-all'")

    jobs_with_timeout = 0
    jobs_with_perms = 0
    for job_id, raw_job in sorted(jobs.items()):
        if not isinstance(raw_job, dict):
            issues.append(f"job '{job_id}' is not a mapping")
            continue
        job = cast(dict[str, Any], raw_job)
        timeout_val = job.get("timeout-minutes")
        has_int_timeout = isinstance(timeout_val, int) and not isinstance(timeout_val, bool) and timeout_val > 0
        has_expr_timeout = isinstance(timeout_val, str) and "${{" in timeout_val and "}}" in timeout_val
        if has_int_timeout or has_expr_timeout:
            jobs_with_timeout += 1
        else:
            issues.append(f"job '{job_id}' missing positive 'timeout-minutes'")

        job_perms = job.get("permissions")
        if job_perms == "write-all":
            issues.append(f"job '{job_id}' uses forbidden 'permissions: write-all'")
        if job_perms is not None:
            jobs_with_perms += 1

    has_permissions = top_perms is not None or (bool(jobs) and jobs_with_perms == len(jobs))
    if not has_permissions:
        issues.append("missing explicit 'permissions'")

    job_count = len(jobs)
    timeout_coverage = round((jobs_with_timeout / job_count) * 100.0, 1) if job_count > 0 else 0.0
    retention_values = _collect_retention_days(jobs)
    status = "healthy" if not issues else "needs_attention"

    return WorkflowHealth(
        filename=path.name,
        name=wf_name,
        triggers=triggers,
        job_count=job_count,
        jobs_with_timeout=jobs_with_timeout,
        timeout_coverage=timeout_coverage,
        has_permissions=has_permissions,
        uses_retention_days=bool(retention_values),
        retention_days_values=retention_values,
        issues=issues,
        status=status,
    )


def summarize_workflows(workflows_dir: Path = DEFAULT_WORKFLOWS_DIR) -> dict[str, Any]:
    directory = Path(workflows_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Workflows directory not found: {directory}")
    files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix in {".yml", ".yaml"}
    )
    if not files:
        raise ValueError(f"No workflow files found in {directory}")

    records = [inspect_workflow(p) for p in files]
    healthy_count = sum(1 for r in records if r.status == "healthy")
    total_jobs = sum(r.job_count for r in records)
    total_timeouts = sum(r.jobs_with_timeout for r in records)

    return {
        "totalWorkflows": len(records),
        "healthyWorkflows": healthy_count,
        "unhealthyWorkflows": len(records) - healthy_count,
        "totalJobs": total_jobs,
        "jobsWithTimeout": total_timeouts,
        "workflows": [asdict(r) for r in records],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# CI Workflow Health Summary (T2699)",
        "",
        (
            f"- Workflows: **{summary['healthyWorkflows']}/{summary['totalWorkflows']}** healthy"
            f" ({summary['jobsWithTimeout']}/{summary['totalJobs']} jobs with `timeout-minutes`)"
        ),
        "",
        "| Workflow | Name | Triggers | Jobs | Timeouts | Permissions | Retention Days | Status |",
        "|---|---|---|---:|---:|:---:|---|---|",
    ]
    for wf in summary["workflows"]:
        triggers_str = ", ".join(wf["triggers"]) if wf["triggers"] else "-"
        timeout_str = f"{wf['jobs_with_timeout']}/{wf['job_count']} ({wf['timeout_coverage']:.0f}%)"
        perms_str = "yes" if wf["has_permissions"] else "no"
        ret_vals = wf["retention_days_values"]
        ret_str = ", ".join(str(v) for v in ret_vals) if ret_vals else "-"
        lines.append(
            f"| `{wf['filename']}` | {wf['name']} | {triggers_str} | {wf['job_count']} | {timeout_str} | {perms_str} | {ret_str} | {wf['status']} |"
        )
    flagged = [wf for wf in summary["workflows"] if wf["issues"]]
    if flagged:
        lines.extend(["", "## Hygiene Issues", ""])
        lines.extend(f"- `{wf['filename']}`: {'; '.join(wf['issues'])}" for wf in flagged)
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="workflow_health_summary.py",
        description="Inspect GitHub Actions workflows and emit a structured CI health summary.",
    )
    parser.add_argument(
        "--workflows-dir",
        type=Path,
        default=DEFAULT_WORKFLOWS_DIR,
        help="Directory containing .yml/.yaml workflow files (default: .github/workflows).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any workflow has hygiene issues.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        summary = summarize_workflows(args.workflows_dir)
    except (FileNotFoundError, NotADirectoryError, ValueError, yaml.YAMLError, OSError) as exc:
        sys.stderr.write(f"workflow_health_summary: ERROR: {exc}\n")
        return 2

    if args.format == "json":
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(render_markdown(summary))

    if args.strict and summary["unhealthyWorkflows"] > 0:
        sys.stderr.write(
            f"workflow_health_summary: FAIL ({summary['unhealthyWorkflows']} workflow(s) failed hygiene checks)\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
