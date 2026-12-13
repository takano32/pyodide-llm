"""T2629: Unit tests validating `.github/workflows/catalog-links.yml` —
valid YAML, least-privilege permissions, concurrency/rerun resilience,
timeout-minutes ceilings, failure/warning annotations, and shell-injection hygiene.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "catalog-links.yml"

_UNTRUSTED_EXPR_RE = re.compile(
    r"\$\{\{\s*(?:github\.event\.|inputs\.|steps\.[^}]+\.outputs\.)"
)


def _load_workflow() -> tuple[str, dict[str, Any]]:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    return text, parsed


def _get_triggers(parsed: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 parses bare `on:` as boolean True.
    triggers = parsed.get("on", parsed.get(True))
    assert isinstance(triggers, dict)
    return triggers


def test_workflow_is_valid_yaml_without_tabs() -> None:
    text, parsed = _load_workflow()
    assert "\t" not in text
    assert parsed.get("name") == "Catalog links"
    assert isinstance(parsed.get("jobs"), dict)
    assert "hf-links" in parsed["jobs"]


def test_workflow_triggers_schedule_and_dispatch_inputs() -> None:
    _, parsed = _load_workflow()
    triggers = _get_triggers(parsed)

    assert "schedule" in triggers
    schedules = triggers["schedule"]
    assert isinstance(schedules, list) and len(schedules) >= 1
    assert any(isinstance(item, dict) and isinstance(item.get("cron"), str) for item in schedules)

    dispatch = triggers.get("workflow_dispatch")
    assert isinstance(dispatch, dict)
    inputs = dispatch.get("inputs", {})
    assert isinstance(inputs, dict)
    assert "concurrency" in inputs
    assert inputs["concurrency"].get("default") == "12"


def test_workflow_enforces_least_privilege_permissions() -> None:
    _, parsed = _load_workflow()
    perms = parsed.get("permissions")
    assert isinstance(perms, dict)
    assert perms == {"contents": "read", "issues": "write"}

    for job in parsed["jobs"].values():
        assert isinstance(job, dict)
        job_perms = job.get("permissions")
        if job_perms is not None:
            assert isinstance(job_perms, dict)
            for scope, level in job_perms.items():
                if level == "write":
                    assert scope == "issues"


def test_workflow_configures_concurrency_for_rerun_resilience() -> None:
    _, parsed = _load_workflow()
    concurrency = parsed.get("concurrency")
    assert isinstance(concurrency, dict)
    group = concurrency.get("group")
    assert isinstance(group, str) and "catalog-links-" in group
    assert concurrency.get("cancel-in-progress") is True


def test_workflow_enforces_job_and_network_step_timeouts() -> None:
    _, parsed = _load_workflow()
    for job_id, job in parsed["jobs"].items():
        assert isinstance(job, dict)
        job_timeout = job.get("timeout-minutes")
        assert isinstance(job_timeout, int), f"{job_id} missing integer timeout-minutes"
        assert 1 <= job_timeout <= 30

        steps = job.get("steps", [])
        assert isinstance(steps, list) and len(steps) >= 4
        for step in steps:
            if not isinstance(step, dict):
                continue
            step_timeout = step.get("timeout-minutes")
            if step_timeout is not None:
                assert isinstance(step_timeout, int)
                assert 1 <= step_timeout <= job_timeout

    hf_steps = parsed["jobs"]["hf-links"]["steps"]
    link_step = next(s for s in hf_steps if s.get("id") == "link-check")
    assert isinstance(link_step.get("timeout-minutes"), int)
    assert link_step["timeout-minutes"] <= 10

    issue_step = next(s for s in hf_steps if "GitHub Issue" in str(s.get("name", "")))
    assert isinstance(issue_step.get("timeout-minutes"), int)
    assert issue_step["timeout-minutes"] <= 5


def test_workflow_emits_annotations_and_runs_python_ssot_script() -> None:
    text, parsed = _load_workflow()
    assert "python3 scripts/check_hf_links.py" in text
    assert "::warning title=HF repo redirected/renamed::" in text
    assert "::warning title=HF repo gated (auth required)::" in text
    assert "::error title=HF catalog link broken::" in text
    assert "GITHUB_STEP_SUMMARY" in text

    hf_steps = parsed["jobs"]["hf-links"]["steps"]
    checkout = next(s for s in hf_steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["uses"] == "actions/checkout@v7"


def test_workflow_avoids_direct_expression_injection_in_run_blocks() -> None:
    _, parsed = _load_workflow()
    for job_id, job in parsed["jobs"].items():
        for idx, step in enumerate(job.get("steps", [])):
            if not isinstance(step, dict):
                continue
            run_body = step.get("run")
            if isinstance(run_body, str):
                match = _UNTRUSTED_EXPR_RE.search(run_body)
                assert match is None, (
                    f"{job_id} step #{idx} ({step.get('name')}) interpolates {match.group(0)!r} "
                    "directly in `run:`; pass via `env:` instead"
                )
