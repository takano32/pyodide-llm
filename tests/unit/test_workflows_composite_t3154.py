"""Unit tests for T3154.3.1: shared GitHub Actions composite action across 15 workflows."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION_PATH = ROOT / ".github" / "actions" / "setup-env" / "action.yml"
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

EXPECTED_WORKFLOW_COUNT = 15
COMPOSITE_REF = "./.github/actions/setup-env"
LEGACY_SETUP_REF = "./.github/actions/setup"

REFACTORED_WORKFLOWS = (
    "bench.yml",
    "browsers.yml",
    "deploy.yml",
    "fetch.yml",
    "gguf.yml",
    "gpu-prompt.yml",
    "models.yml",
    "preview.yml",
    "tests.yml",
)

# Workflows that do not set up Python or Node at all.
NO_RUNTIME_SETUP_WORKFLOWS = frozenset({"catalog-links.yml"})

# Allowlist for specialized dynamic/target pip installs in tests.yml that cannot be static inputs.
ALLOWED_RAW_PIP_SNIPPETS = (
    'tokenizers==${TOK_VER}',
    "--target .tmp/numba-site",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict), f"{path} did not parse to a YAML mapping"
    return parsed


def _iter_steps(wf: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    jobs = wf.get("jobs") or {}
    assert isinstance(jobs, dict)
    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            continue
        out.extend(
            (str(job_name), step)
            for step in (job.get("steps") or [])
            if isinstance(step, dict)
        )
    return out


def test_setup_env_composite_action_structure_and_security() -> None:
    assert ACTION_PATH.is_file(), f"Missing composite action: {ACTION_PATH}"
    action = _load_yaml(ACTION_PATH)

    runs = action.get("runs")
    assert isinstance(runs, dict)
    assert runs.get("using") == "composite"

    steps = runs.get("steps")
    assert isinstance(steps, list) and len(steps) >= 4

    inputs = action.get("inputs")
    assert isinstance(inputs, dict)
    for key in ("python", "node", "npm", "npm-cache-hit", "pip", "python-facts"):
        assert key in inputs, f"setup-env action missing input {key!r}"

    uses_list = [s.get("uses", "") for s in steps if isinstance(s, dict)]
    assert "actions/setup-python@v7" in uses_list
    assert "actions/setup-node@v7" in uses_list

    # Ensure no direct ${{ inputs.* }} interpolation inside run: blocks and valid bash syntax.
    inline_input_re = re.compile(r"\$\{\{\s*inputs\.")
    for step in steps:
        run_block = step.get("run")
        if not isinstance(run_block, str):
            continue
        assert step.get("shell") == "bash", f"Composite run step {step.get('name')!r} must set shell: bash"
        assert not inline_input_re.search(run_block), (
            f"Composite step {step.get('name')!r} interpolates inputs directly in run:"
        )
        proc = subprocess.run(
            ["bash", "-n"],
            input=run_block,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for composite step {step.get('name')!r}: {proc.stderr}"


def test_all_15_workflows_parse_and_use_shared_composite_action() -> None:
    wf_files = sorted(WORKFLOWS_DIR.glob("*.yml"))
    assert len(wf_files) == EXPECTED_WORKFLOW_COUNT, f"Expected {EXPECTED_WORKFLOW_COUNT} workflows, got {len(wf_files)}"

    for wf_path in wf_files:
        wf = _load_yaml(wf_path)
        assert "permissions" in wf, f"{wf_path.name} missing top-level permissions"
        assert "concurrency" in wf, f"{wf_path.name} missing top-level concurrency"

        steps = _iter_steps(wf)
        uses_values = [str(step.get("uses", "")) for _, step in steps]

        # No workflow should duplicate raw setup-python or setup-node calls.
        for uses in uses_values:
            assert not uses.startswith("actions/setup-python@"), (
                f"{wf_path.name} duplicates raw {uses}; use {COMPOSITE_REF}"
            )
            assert not uses.startswith("actions/setup-node@"), (
                f"{wf_path.name} duplicates raw {uses}; use {COMPOSITE_REF}"
            )

        if wf_path.name in REFACTORED_WORKFLOWS:
            assert COMPOSITE_REF in uses_values, f"{wf_path.name} must reference {COMPOSITE_REF}"
        elif wf_path.name not in NO_RUNTIME_SETUP_WORKFLOWS:
            assert COMPOSITE_REF in uses_values or LEGACY_SETUP_REF in uses_values, (
                f"{wf_path.name} must reference a shared setup composite action"
            )


def test_workflows_do_not_duplicate_raw_pip_install_boilerplate() -> None:
    raw_pip_re = re.compile(r"(?:^|\s)(?:python3?\s+-m\s+)?pip\s+install\b")
    for wf_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        wf = _load_yaml(wf_path)
        for job_name, step in _iter_steps(wf):
            run_block = step.get("run")
            if not isinstance(run_block, str):
                continue
            for line in run_block.splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or not raw_pip_re.search(stripped):
                    continue
                if any(allowed in stripped for allowed in ALLOWED_RAW_PIP_SNIPPETS):
                    continue
                raise AssertionError(
                    f"{wf_path.name} job {job_name!r} step {step.get('name')!r} "
                    f"duplicates raw pip install boilerplate: {stripped}"
                )
