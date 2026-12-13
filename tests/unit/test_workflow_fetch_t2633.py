"""Unit tests for T2633: audit & regression validation of .github/workflows/fetch.yml."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "fetch.yml"


def _load_workflow() -> tuple[str, dict[str, Any]]:
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def test_fetch_workflow_is_valid_yaml_with_manual_dispatch_and_least_privilege() -> None:
    _raw, wf = _load_workflow()
    assert wf["name"] == "Fetch from Hugging Face"

    # PyYAML 1.1 parses bare `on:` as boolean True.
    triggers = wf.get("on") if "on" in wf else wf.get(True)
    assert isinstance(triggers, dict)
    assert list(triggers.keys()) == ["workflow_dispatch"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert "rounds" in inputs
    assert inputs["rounds"]["default"] == "3"
    assert "url" in inputs

    # Least-privilege top-level permissions: contents: read only, no write scopes.
    perms = wf.get("permissions")
    assert perms == {"contents": "read"}

    # Concurrency group configured for rerun resilience.
    concurrency = wf.get("concurrency")
    assert isinstance(concurrency, dict)
    assert concurrency.get("group") == "fetch-${{ github.ref }}"
    assert concurrency.get("cancel-in-progress") is False


def test_fetch_workflow_job_timeouts_strategy_and_step_requirements() -> None:
    _raw, wf = _load_workflow()
    jobs = wf.get("jobs")
    assert isinstance(jobs, dict)
    assert list(jobs.keys()) == ["fetch"]

    job = jobs["fetch"]
    assert job["runs-on"] == "ubuntu-latest"
    assert isinstance(job["timeout-minutes"], int)
    assert 1 <= job["timeout-minutes"] <= 180

    strategy = job["strategy"]
    assert strategy["fail-fast"] is False
    models = strategy["matrix"]["model"]
    assert models == ["hf-qwen2.5-0.5b-instruct", "hf-qwen2.5-1.5b-instruct"]

    steps = job["steps"]
    assert isinstance(steps, list)

    # Every run step has an explicit timeout-minutes, and install step sets apt-timeouts.sh first.
    install_step = next(s for s in steps if s.get("name") == "Install the test tools and Chromium")
    assert isinstance(install_step["timeout-minutes"], int)
    assert install_step["timeout-minutes"] <= 20
    install_run = install_step["run"]
    assert "tests/scripts/apt-timeouts.sh" in install_run
    assert install_run.index("apt-timeouts.sh") < install_run.index("playwright-core install")

    # Fetch benchmark step validates ROUNDS, emits failure annotations, and has explicit timeout.
    fetch_step = next(
        s for s in steps if s.get("name") == "Fetch, convert and run, setting after setting"
    )
    assert isinstance(fetch_step["timeout-minutes"], int)
    assert fetch_step["timeout-minutes"] < job["timeout-minutes"]
    assert "::error" in fetch_step["run"]
    assert "::warning" in fetch_step["run"]

    # Summary table and artifact upload always run even on partial failure.
    table_step = next(s for s in steps if s.get("name") == "The table")
    assert table_step["if"] == "always()"
    assert "GITHUB_STEP_SUMMARY" in table_step["run"]

    upload_step = next(s for s in steps if s.get("name") == "Keep the results")
    assert upload_step["if"] == "always()"
    assert upload_step["with"]["retention-days"] == 14


def test_fetch_workflow_has_no_untrusted_shell_interpolation_and_passes_bash_syntax() -> None:
    _raw, wf = _load_workflow()
    steps = wf["jobs"]["fetch"]["steps"]

    # No ${{ inputs.* }} or ${{ github.event.* }} or ${{ matrix.* }} directly inside run: blocks.
    inline_expr = re.compile(r"\$\{\{\s*(?:inputs|github\.event|matrix)\.")
    for step in steps:
        run_block = step.get("run")
        if not isinstance(run_block, str):
            continue
        assert not inline_expr.search(run_block), (
            f"Step {step.get('name')!r} interpolates untrusted/matrix expression directly in run:"
        )
        proc = subprocess.run(
            ["bash", "-n"],
            input=run_block,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for step {step.get('name')!r}: {proc.stderr}"
