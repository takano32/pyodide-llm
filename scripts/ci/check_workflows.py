#!/usr/bin/env python3
"""scripts/ci/check_workflows.py (T968.3, T2611): Python CI workflow validator & inline-script inventory."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

_RUN_BLOCK_RE = re.compile(r"^\s*-?\s*run:\s*", re.MULTILINE)
_TOP_ON_RE = re.compile(r"^(?:on|['\"]on['\"])\s*:", re.MULTILINE)
_TOP_JOBS_RE = re.compile(r"^jobs\s*:", re.MULTILINE)
_TAB_INDENT_RE = re.compile(r"^\t+", re.MULTILINE)


def list_workflows(workflows_dir: Path = WORKFLOWS_DIR) -> list[Path]:
    directory = Path(workflows_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Workflows directory not found: {directory}")
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix in {".yml", ".yaml"}
    )


def validate_workflow_text(text: str, filename: str) -> list[str]:
    """Validate minimal GitHub Actions workflow structure without external YAML dependencies."""
    errors: list[str] = []
    if not text.strip():
        errors.append(f"{filename}: workflow file is empty")
        return errors
    if _TAB_INDENT_RE.search(text):
        errors.append(f"{filename}: tab indentation is not allowed in YAML")
    if not _TOP_ON_RE.search(text):
        errors.append(f"{filename}: missing top-level 'on:' trigger")
    if not _TOP_JOBS_RE.search(text):
        errors.append(f"{filename}: missing top-level 'jobs:' section")
    return errors


def audit_workflows(
    workflows_dir: Path = WORKFLOWS_DIR,
    *,
    strict: bool = False,
) -> dict[str, int]:
    """Return `{workflow_filename: run_block_count}` across `.github/workflows/`."""
    workflows = list_workflows(workflows_dir)
    if strict and not workflows:
        raise ValueError(f"No workflow files found in {workflows_dir}")

    counts: dict[str, int] = {}
    errors: list[str] = []
    for wf in workflows:
        try:
            text = wf.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{wf.name}: invalid UTF-8 encoding ({exc})") from exc
        if strict:
            errors.extend(validate_workflow_text(text, wf.name))
        counts[wf.name] = len(_RUN_BLOCK_RE.findall(text))

    if errors:
        raise ValueError("Workflow validation failed:\n- " + "\n- ".join(errors))
    return counts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit and validate GitHub Actions workflow files deterministically.",
    )
    parser.add_argument(
        "--workflows-dir",
        type=Path,
        default=WORKFLOWS_DIR,
        help="Directory containing .yml/.yaml workflow files (default: .github/workflows).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any workflow is empty, uses tab indentation, or lacks 'on:'/'jobs:'.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print deterministic JSON summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        counts = audit_workflows(args.workflows_dir, strict=args.strict)
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"check_workflows: error: {exc}", file=sys.stderr)
        return 1

    total_runs = sum(counts.values())
    if args.json:
        payload = {
            "totalWorkflows": len(counts),
            "totalRuns": total_runs,
            "counts": counts,
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    else:
        print(f"check_workflows: ok ({len(counts)} workflows, {total_runs} run steps audited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
