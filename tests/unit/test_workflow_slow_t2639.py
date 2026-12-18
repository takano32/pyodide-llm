"""Unit tests auditing `.github/workflows/slow.yml` (T2639)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ci.check_workflows import validate_workflow_text

WORKFLOW_PATH = ROOT / ".github" / "workflows" / "slow.yml"

_UNTRUSTED_EXPR_RE = re.compile(
    r"\$\{\{\s*(?:inputs\.|github\.event\.|github\.head_ref\b)",
)


def _load_workflow() -> tuple[str, dict[Any, Any]]:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict), "slow.yml must parse as a YAML mapping"
    return text, data


def _get_on_section(data: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML 1.1 parses unquoted `on:` as boolean True.
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, dict), "slow.yml must define an 'on:' mapping"
    return triggers


def test_slow_workflow_valid_yaml_and_repo_contract() -> None:
    text, data = _load_workflow()
    assert validate_workflow_text(text, WORKFLOW_PATH.name) == []
    assert data.get("name") == "Slow line"
    assert isinstance(data.get("jobs"), dict)
    assert "slow" in data["jobs"]


def test_slow_workflow_triggers_and_dispatch_inputs() -> None:
    _, data = _load_workflow()
    triggers = _get_on_section(data)
    assert list(triggers.keys()) == ["workflow_dispatch"]

    dispatch = triggers["workflow_dispatch"]
    assert isinstance(dispatch, dict)
    inputs = dispatch.get("inputs")
    assert isinstance(inputs, dict)

    expected_defaults = {
        "scenario": "slow",
        "rate": "50000",
        "model": "stories260K",
        "queue": "lane",
        "buffer": "262144",
    }
    for key, default_val in expected_defaults.items():
        assert key in inputs, f"missing workflow_dispatch input: {key}"
        assert str(inputs[key].get("default")) == default_val
    assert "url" in inputs
    assert inputs["url"].get("required") is False


def test_slow_workflow_least_privilege_permissions() -> None:
    _, data = _load_workflow()
    perms = data.get("permissions")
    assert perms == {"contents": "read"}, f"expected minimal contents:read permissions, got {perms!r}"

    for job_name, job in data["jobs"].items():
        assert isinstance(job, dict)
        job_perms = job.get("permissions")
        if job_perms is not None:
            assert job_perms == {"contents": "read"}, (
                f"job {job_name!r} escalates permissions: {job_perms!r}"
            )


def test_slow_workflow_concurrency_for_rerun_resilience() -> None:
    _, data = _load_workflow()
    concurrency = data.get("concurrency")
    assert isinstance(concurrency, dict), "slow.yml must configure top-level concurrency"
    group = concurrency.get("group")
    assert isinstance(group, str) and group.startswith("slow-")
    assert "github.ref" in group
    assert concurrency.get("cancel-in-progress") is True


def test_slow_workflow_timeouts_on_jobs_and_long_steps() -> None:
    _, data = _load_workflow()
    for job_name, job in data["jobs"].items():
        job_timeout = job.get("timeout-minutes")
        assert isinstance(job_timeout, int) and 1 <= job_timeout <= 60, (
            f"job {job_name!r} must have bounded integer timeout-minutes"
        )
        steps = job.get("steps", [])
        assert isinstance(steps, list) and steps
        run_steps = [s for s in steps if isinstance(s, dict) and "run" in s]
        assert len(run_steps) >= 2
        for step in run_steps:
            step_timeout = step.get("timeout-minutes")
            assert isinstance(step_timeout, int) and 1 <= step_timeout <= job_timeout, (
                f"run step {step.get('name')!r} must define timeout-minutes <= {job_timeout}"
            )


def test_slow_workflow_caching_and_install_resilience() -> None:
    _, data = _load_workflow()
    steps = data["jobs"]["slow"]["steps"]
    uses_list = [s.get("uses", "") for s in steps if isinstance(s, dict)]

    assert any(u.startswith("actions/checkout@") for u in uses_list)
    assert "./.github/actions/setup" in uses_list

    cache_steps = [s for s in steps if isinstance(s, dict) and str(s.get("uses", "")).startswith("actions/cache@")]
    assert len(cache_steps) == 1, "expected a Playwright Chromium cache step"
    cache_with = cache_steps[0].get("with", {})
    assert cache_with.get("path") == "~/.cache/ms-playwright"
    assert "steps.pw-version.outputs.version" in str(cache_with.get("key", ""))
    assert "runner.os" in str(cache_with.get("key", ""))

    install_step = next(s for s in steps if s.get("name") == "Install the test tools and Chromium")
    install_run = str(install_step["run"])
    assert "tests/scripts/apt-timeouts.sh" in install_run
    assert "npm ci" in install_run
    assert "playwright-core install --with-deps chromium" in install_run


def test_slow_workflow_failure_annotations_and_summary() -> None:
    _, data = _load_workflow()
    steps = data["jobs"]["slow"]["steps"]
    run_step = next(s for s in steps if s.get("name") == "Run")
    script = str(run_step["run"])

    assert "PIPESTATUS[0]" in script
    assert "scripts/ci_summary_table.py" in script
    assert "$GITHUB_STEP_SUMMARY" in script
    assert "::error" in script
    assert 'exit "$rc"' in script


def test_slow_workflow_no_shell_injection_from_untrusted_contexts() -> None:
    _, data = _load_workflow()
    for job_name, job in data["jobs"].items():
        for step in job.get("steps", []):
            if not isinstance(step, dict) or "run" not in step:
                continue
            script = str(step["run"])
            match = _UNTRUSTED_EXPR_RE.search(script)
            assert match is None, (
                f"untrusted expression {match.group(0)!r} interpolated directly into shell in "
                f"{job_name}/{step.get('name')}"
            )

    run_step = next(s for s in data["jobs"]["slow"]["steps"] if s.get("name") == "Run")
    env = run_step.get("env")
    assert isinstance(env, dict)
    for var in ("SITE", "SCENARIO", "RATE", "MODEL", "QUEUE", "BUFFER"):
        assert var in env, f"Run step must pass {var} via env"
