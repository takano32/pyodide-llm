"""T2638: Audit & regression tests for .github/workflows/quant-quality.yml —
valid YAML, least-privilege permissions, timeout-minutes, concurrency/rerun resilience,
pip cache via ./.github/actions/setup, failure annotations, and shell-injection guards."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/quant-quality.yml"
CHECK_WORKFLOWS_SCRIPT = REPO_ROOT / "scripts/ci/check_workflows.py"

UNTRUSTED_EXPRESSION_RE = re.compile(
    r"\$\{\{\s*github\.event\.(?:"
    r"issue\.(?:title|body)"
    r"|pull_request\.(?:title|body|head\.ref|head\.label)"
    r"|comment\.body"
    r"|review\.body"
    r"|head_commit\.message"
    r"|commits\[[^\]]+\]\.message"
    r")\s*\}\}"
)


def _load_workflow() -> tuple[str, dict[str, object]]:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    return text, parsed


def _get_on_section(data: dict[str, object]) -> dict[str, object]:
    # PyYAML 1.1 parses unquoted `on:` as boolean True
    on_block = data.get("on", data.get(True))
    assert isinstance(on_block, dict), "Missing top-level 'on:' trigger section"
    return on_block


def test_workflow_passes_repo_validator_and_valid_yaml() -> None:
    text, data = _load_workflow()
    assert "\t" not in text
    assert data.get("name") == "Quantization Quality Regression"

    proc = subprocess.run(
        [sys.executable, str(CHECK_WORKFLOWS_SCRIPT), "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "check_workflows: ok" in proc.stdout


def test_minimal_permissions_and_concurrency_rerun_resilience() -> None:
    _, data = _load_workflow()

    # Least-privilege top-level permissions: contents: read only
    perms = data.get("permissions")
    assert perms == {"contents": "read"}

    # Concurrency group cancels superseded PR runs for rerun resilience
    concurrency = data.get("concurrency")
    assert isinstance(concurrency, dict)
    group = concurrency.get("group")
    assert isinstance(group, str) and "github.workflow" in group
    assert concurrency.get("cancel-in-progress") is True


def test_expected_triggers_and_path_filters() -> None:
    _, data = _load_workflow()
    on_block = _get_on_section(data)

    assert "workflow_dispatch" in on_block
    pr_trigger = on_block.get("pull_request")
    assert isinstance(pr_trigger, dict)
    paths = pr_trigger.get("paths")
    assert isinstance(paths, list)
    for expected in (
        "src/python/convert/**",
        "src/python/engine/**",
        "kernels/**",
        "tests/eval/**",
        "tests/unit/test_quant_quality.py",
        ".github/workflows/quant-quality.yml",
    ):
        assert expected in paths


def test_jobs_enforce_timeout_cache_setup_failure_annotation_and_no_shell_injection() -> None:
    _, data = _load_workflow()
    jobs = data.get("jobs")
    assert isinstance(jobs, dict)
    assert "quant-quality" in jobs

    for job_id, job in jobs.items():
        assert isinstance(job, dict), f"Job {job_id} must be a mapping"
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and 1 <= timeout <= 60, (
            f"Job {job_id} must define bounded timeout-minutes"
        )
        # Ensure no job escalates permissions
        assert "permissions" not in job or job["permissions"] == {"contents": "read"}

        steps = job.get("steps")
        assert isinstance(steps, list) and len(steps) >= 3
        for step in steps:
            assert isinstance(step, dict)
            run_script = step.get("run")
            if isinstance(run_script, str):
                assert not UNTRUSTED_EXPRESSION_RE.search(run_script), (
                    f"Untrusted GitHub context interpolated in run script of {job_id}"
                )

    job = jobs["quant-quality"]
    assert isinstance(job, dict)
    steps = job["steps"]
    assert isinstance(steps, list)

    # Uses shared cached setup action with pip packages rather than uncached ad-hoc pip
    setup_steps = [s for s in steps if isinstance(s, dict) and s.get("uses") == "./.github/actions/setup"]
    assert len(setup_steps) == 1
    setup_with = setup_steps[0].get("with")
    assert isinstance(setup_with, dict)
    assert setup_with.get("node") == "false"
    pip_spec = str(setup_with.get("pip", ""))
    assert "numpy" in pip_spec and "pytest" in pip_spec

    # Main regression run executes both unit tests and eval gate with summary output
    run_scripts = [s["run"] for s in steps if isinstance(s, dict) and isinstance(s.get("run"), str)]
    combined_runs = "\n".join(run_scripts)
    assert "set -euo pipefail" in combined_runs
    assert "tests/unit/test_quant_quality.py" in combined_runs
    assert "tests/eval/quant_quality.py --check --summary-out" in combined_runs

    # Failure annotation step exists for immediate PR diagnostics
    failure_steps = [s for s in steps if isinstance(s, dict) and s.get("if") == "failure()"]
    assert len(failure_steps) == 1
    assert "::error" in str(failure_steps[0].get("run", ""))
