"""T2641: Audit & regression tests for `.github/workflows/threads.yml` —
YAML validity, least-privilege permissions, concurrency/rerun resilience,
timeout-minutes, cached setup efficiency, failure annotations, and shell-injection safety.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from scripts.ci.check_workflows import validate_workflow_text

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "threads.yml"

UNTRUSTED_EXPRESSION_PATTERNS = (
    r"\$\{\{\s*inputs\.",
    r"\$\{\{\s*github\.event\.",
    r"\$\{\{\s*github\.head_ref\s*\}\}",
)


def _load_workflow() -> tuple[str, dict[str, Any]]:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    return text, parsed


def _get_on_section(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 parses unquoted `on:` as boolean True.
    on_block = workflow.get("on", workflow.get(True))
    assert isinstance(on_block, dict)
    return on_block


def test_threads_workflow_is_valid_yaml_and_passes_repo_validator() -> None:
    text, parsed = _load_workflow()
    assert validate_workflow_text(text, WORKFLOW_PATH.name) == []
    assert parsed.get("name") == "Threads prototype"


def test_threads_workflow_triggers_and_default_inputs() -> None:
    _, parsed = _load_workflow()
    on_block = _get_on_section(parsed)
    assert list(on_block.keys()) == ["workflow_dispatch"]

    inputs = on_block["workflow_dispatch"]["inputs"]
    assert "args" in inputs
    assert "os" in inputs
    assert "tiny-lm" in inputs["args"]["default"]
    assert "llm-jp-3-150m" in inputs["args"]["default"]

    default_runners = json.loads(inputs["os"]["default"])
    assert isinstance(default_runners, list)
    assert len(default_runners) >= 2
    assert "ubuntu-latest" in default_runners


def test_threads_workflow_enforces_least_privilege_permissions_and_concurrency() -> None:
    _, parsed = _load_workflow()
    assert parsed.get("permissions") == {"contents": "read"}

    concurrency = parsed.get("concurrency")
    assert isinstance(concurrency, dict)
    assert "github.workflow" in str(concurrency.get("group", ""))
    assert concurrency.get("cancel-in-progress") is True


def test_threads_job_has_timeout_fail_fast_disabled_and_cached_setup() -> None:
    _, parsed = _load_workflow()
    jobs = parsed.get("jobs")
    assert isinstance(jobs, dict)
    assert "threads" in jobs

    for job_name, job in jobs.items():
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and 1 <= timeout <= 120, f"{job_name} needs valid timeout-minutes"

    threads_job = jobs["threads"]
    assert threads_job["strategy"]["fail-fast"] is False
    steps = threads_job["steps"]
    assert isinstance(steps, list)

    setup_steps = [s for s in steps if s.get("uses") == "./.github/actions/setup"]
    assert len(setup_steps) == 1, "should use a single unified ./.github/actions/setup step"
    setup_with = setup_steps[0].get("with", {})
    assert setup_with.get("npm") == "true"
    assert "numpy" in str(setup_with.get("pip", ""))
    assert setup_with.get("python")

    # Build step should not duplicate npm ci or pip install now handled by cached setup action.
    build_steps = [s for s in steps if s.get("name") == "Build the two models and the kernels"]
    assert len(build_steps) == 1
    build_run = str(build_steps[0].get("run", ""))
    assert "make tiny-lm.bin llm-jp-3-150m.bin kernels" in build_run
    assert "npm ci" not in build_run
    assert "pip install" not in build_run


def test_threads_workflow_avoids_shell_injection_and_emits_summary_and_failure_annotation() -> None:
    _, parsed = _load_workflow()
    steps = parsed["jobs"]["threads"]["steps"]

    for step in steps:
        run_script = step.get("run")
        if not isinstance(run_script, str):
            continue
        for pattern in UNTRUSTED_EXPRESSION_PATTERNS:
            assert re.search(pattern, run_script) is None, (
                f"Step {step.get('name')!r} interpolates untrusted expression {pattern!r} directly in run:"
            )

    measure_steps = [s for s in steps if s.get("name") == "Measure"]
    assert len(measure_steps) == 1
    measure = measure_steps[0]

    env = measure.get("env", {})
    assert env.get("THREAD_ARGS") == "${{ inputs.args }}"
    assert env.get("MATRIX_OS") == "${{ matrix.os }}"

    run_script = str(measure.get("run", ""))
    assert "read -r -a args_array" in run_script
    assert '"${args_array[@]}"' in run_script
    assert "scripts/ci_summary_table.py" in run_script
    assert "GITHUB_STEP_SUMMARY" in run_script
    assert "::error" in run_script
    assert 'exit "$rc"' in run_script
