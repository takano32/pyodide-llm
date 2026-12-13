"""T2690: Audit & regression tests for CI artifact retention periods (`retention-days`)
across `.github/workflows/*.yml` — ensures every `actions/upload-artifact` step
explicitly specifies an integer `retention-days` in `1..30` to prevent unbounded
90-day default storage accumulation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"


def _iter_upload_artifact_steps() -> list[tuple[str, str, str, dict[str, Any]]]:
    found: list[tuple[str, str, str, dict[str, Any]]] = []
    for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"{wf.name}: workflow must parse as a YAML mapping"
        jobs = parsed.get("jobs") or {}
        assert isinstance(jobs, dict)
        for job_id, job in jobs.items():
            if not isinstance(job, dict):
                continue
            for idx, step in enumerate(job.get("steps") or []):
                if not isinstance(step, dict):
                    continue
                uses = str(step.get("uses", ""))
                if "actions/upload-artifact" in uses:
                    step_name = str(step.get("name") or f"step #{idx}")
                    found.append((wf.name, str(job_id), step_name, step))
    return found


def test_upload_artifact_steps_exist_and_have_valid_retention_days() -> None:
    steps = _iter_upload_artifact_steps()
    assert len(steps) >= 10, "Expected upload-artifact steps across CI workflows"

    for wf_name, job_id, step_name, step in steps:
        with_block = step.get("with")
        assert isinstance(with_block, dict), (
            f"{wf_name} -> {job_id} -> {step_name}: missing `with:` block"
        )
        assert "retention-days" in with_block, (
            f"{wf_name} -> {job_id} -> {step_name}: missing explicit `retention-days`"
        )
        retention = with_block["retention-days"]
        assert isinstance(retention, int) and not isinstance(retention, bool), (
            f"{wf_name} -> {job_id} -> {step_name}: retention-days={retention!r} must be an int"
        )
        assert 1 <= retention <= 30, (
            f"{wf_name} -> {job_id} -> {step_name}: retention-days={retention} must be in 1..30"
        )


def test_intermediate_and_failure_artifacts_use_short_retention_windows() -> None:
    steps = _iter_upload_artifact_steps()
    by_workflow: dict[str, list[int]] = {}
    for wf_name, _, _, step in steps:
        retention = step["with"]["retention-days"]
        by_workflow.setdefault(wf_name, []).append(retention)

    # Ephemeral intra-workflow handoff (`site` in bench.yml) stays at 1 day, and
    # routine failure/test logs stay <= 14 days.
    assert 1 in by_workflow.get("bench.yml", [])
    for wf_name, days in by_workflow.items():
        assert max(days) <= 14, f"{wf_name}: expected routine artifact retention <= 14 days, got {days}"
