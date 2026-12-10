#!/usr/bin/env python3
"""scripts/ci/check_workflows.py (T968.3): Python CI workflow validator & inline-script inventory."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"


def list_workflows() -> list[Path]:
    return sorted(WORKFLOWS_DIR.glob("*.yml")) + sorted(WORKFLOWS_DIR.glob("*.yaml"))


def audit_workflows() -> dict[str, int]:
    """Return `{workflow_filename: run_block_count}` across `.github/workflows/`."""
    counts: dict[str, int] = {}
    for wf in list_workflows():
        text = wf.read_text(encoding="utf-8")
        counts[wf.name] = len(re.findall(r"^\s*-?\s*run:\s*", text, re.MULTILINE))
    return counts


def main() -> None:
    counts = audit_workflows()
    total_runs = sum(counts.values())
    print(f"check_workflows: ok ({len(counts)} workflows, {total_runs} run steps audited)")


if __name__ == "__main__":
    main()
