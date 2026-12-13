"""T2630: Unit tests auditing .github/workflows/coi.yml for valid YAML structure,
least-privilege permissions, bounded timeouts, concurrency/retry resilience,
failure annotations, and shell-injection safety.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "coi.yml"

if str(ROOT / "scripts" / "ci") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import check_workflows


def _load_workflow() -> tuple[str, dict[str, Any]]:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    return text, data


def _get_triggers(data: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 parses bare `on:` as boolean True
    triggers = data.get("on") if "on" in data else data.get(True)
    assert isinstance(triggers, dict)
    return triggers


def test_coi_workflow_is_valid_yaml_and_passes_strict_validator() -> None:
    text, data = _load_workflow()
    assert check_workflows.validate_workflow_text(text, WORKFLOW_PATH.name) == []
    assert data["name"] == "Cross-origin isolation"
    assert "\t" not in text


def test_coi_workflow_enforces_least_privilege_permissions_and_concurrency() -> None:
    _, data = _load_workflow()

    assert data.get("permissions") == {"contents": "read"}

    concurrency = data.get("concurrency")
    assert isinstance(concurrency, dict)
    assert isinstance(concurrency.get("group"), str) and concurrency["group"].startswith("coi-")
    assert concurrency.get("cancel-in-progress") is True

    for job_name, job in data["jobs"].items():
        assert "permissions" not in job or job["permissions"] == {"contents": "read"}, (
            f"job {job_name} must not elevate permissions"
        )


def test_coi_workflow_triggers_and_matrix_configuration() -> None:
    _, data = _load_workflow()
    triggers = _get_triggers(data)

    schedule = triggers.get("schedule")
    assert isinstance(schedule, list) and len(schedule) >= 1
    assert isinstance(schedule[0].get("cron"), str)

    dispatch = triggers.get("workflow_dispatch")
    assert isinstance(dispatch, dict)
    inputs = dispatch.get("inputs")
    assert isinstance(inputs, dict)
    assert "url" in inputs
    assert inputs["strict"]["type"] == "boolean"
    assert inputs["strict"]["default"] is False

    job = data["jobs"]["isolation"]
    assert job["strategy"]["fail-fast"] is False
    os_list = [entry["os"] for entry in job["strategy"]["matrix"]["include"]]
    assert os_list == ["ubuntu-latest", "macos-latest", "windows-latest"]


def test_coi_workflow_bounded_timeouts_caching_retry_and_failure_annotations() -> None:
    _, data = _load_workflow()
    job = data["jobs"]["isolation"]

    job_timeout = job.get("timeout-minutes")
    assert isinstance(job_timeout, int) and 0 < job_timeout <= 60

    steps = job["steps"]
    assert isinstance(steps, list)
    step_by_name = {step["name"]: step for step in steps}

    # Uses shared composite setup action (provides npm cache) without unnecessary Python setup
    setup_step = step_by_name["Set up Node"]
    assert setup_step["uses"] == "./.github/actions/setup"
    assert setup_step["with"]["python"] == ""

    # Install step has bounded timeout, apt timeout config, and retry.sh wrapper
    install_step = step_by_name["Install the test tools and the browsers"]
    install_timeout = install_step.get("timeout-minutes")
    assert isinstance(install_timeout, int) and 0 < install_timeout <= job_timeout
    assert "set -euo pipefail" in install_step["run"]
    assert "tests/scripts/apt-timeouts.sh" in install_step["run"]
    assert "tests/scripts/retry.sh" in install_step["run"]

    # Check step has bounded timeout, step summary output, and ::error failure annotation
    check_step = step_by_name["Check"]
    check_timeout = check_step.get("timeout-minutes")
    assert isinstance(check_timeout, int) and 0 < check_timeout <= job_timeout
    assert install_timeout + check_timeout <= job_timeout
    assert "set -euo pipefail" in check_step["run"]
    assert "tests/contracts/coi-check.ts" in check_step["run"]
    assert "$GITHUB_STEP_SUMMARY" in check_step["run"]
    assert "::error" in check_step["run"]


def test_coi_workflow_avoids_shell_injection_and_references_existing_files() -> None:
    _, data = _load_workflow()
    steps = data["jobs"]["isolation"]["steps"]

    expr_re = re.compile(r"\$\{\{.*?\}\}")
    for step in steps:
        run_block = step.get("run")
        if isinstance(run_block, str):
            matches = expr_re.findall(run_block)
            assert matches == [], (
                f"Step {step.get('name')!r} must pass expressions via env:, not inline in run: {matches}"
            )

    check_step = next(s for s in steps if s.get("name") == "Check")
    env = check_step.get("env", {})
    assert "SITE" in env
    assert "STRICT" in env
    assert "MATRIX_OS" in env
    assert "BROWSERS" in env

    for rel_path in (
        ".github/actions/setup/action.yml",
        "tests/scripts/apt-timeouts.sh",
        "tests/scripts/retry.sh",
        "tests/contracts/coi-check.ts",
    ):
        assert (ROOT / rel_path).is_file(), f"Referenced file missing: {rel_path}"
