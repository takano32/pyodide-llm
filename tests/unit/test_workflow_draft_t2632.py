"""T2632: Audit and regression tests for `.github/workflows/draft.yml`."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from scripts.ci.check_workflows import audit_workflows, validate_workflow_text

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "draft.yml"

# Untrusted or dynamic GitHub expression interpolation directly inside shell `run:` blocks
_DIRECT_EXPR_RE = re.compile(r"\$\{\{\s*[^}]+\s*\}\}")
_UNTRUSTED_CONTEXT_RE = re.compile(
    r"\$\{\{\s*github\.event\.(?:issue|pull_request|comment|discussion|head_commit|commits|workflow_run)\b"
)


def _load_workflow() -> tuple[str, dict[str, Any]]:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    return text, parsed


def _get_on_section(doc: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 loads bare `on:` as boolean True
    on_val = doc.get("on") if "on" in doc else doc.get(True)
    assert isinstance(on_val, dict)
    return on_val


def test_draft_workflow_valid_yaml_and_passes_repo_validator() -> None:
    text, doc = _load_workflow()
    assert doc.get("name") == "Drafts for speculative decoding"
    assert validate_workflow_text(text, WORKFLOW_PATH.name) == []

    counts = audit_workflows(WORKFLOW_PATH.parent, strict=True)
    assert WORKFLOW_PATH.name in counts
    assert counts[WORKFLOW_PATH.name] == 2


def test_draft_workflow_triggers_minimal_permissions_and_concurrency() -> None:
    _, doc = _load_workflow()

    on_section = _get_on_section(doc)
    assert list(on_section.keys()) == ["workflow_dispatch"]

    permissions = doc.get("permissions")
    assert permissions == {"contents": "read"}

    concurrency = doc.get("concurrency")
    assert isinstance(concurrency, dict)
    assert concurrency.get("group") == "${{ github.workflow }}-${{ github.ref }}"
    assert concurrency.get("cancel-in-progress") is False


def test_draft_job_timeout_strategy_and_matrix_pairs() -> None:
    _, doc = _load_workflow()
    jobs = doc.get("jobs")
    assert isinstance(jobs, dict)
    assert list(jobs.keys()) == ["draft"]

    job = jobs["draft"]
    assert isinstance(job, dict)
    assert job.get("runs-on") == "ubuntu-latest"

    timeout = job.get("timeout-minutes")
    assert isinstance(timeout, int)
    assert 0 < timeout <= 180

    strategy = job.get("strategy")
    assert isinstance(strategy, dict)
    assert strategy.get("fail-fast") is False

    matrix = strategy.get("matrix")
    assert isinstance(matrix, dict)
    includes = matrix.get("include")
    assert isinstance(includes, list)
    assert len(includes) == 7
    for item in includes:
        assert isinstance(item, dict)
        assert isinstance(item.get("small"), str) and item["small"]
        assert isinstance(item.get("large"), str) and item["large"]
        assert item.get("language") in {"en", "ja"}


def test_draft_steps_use_consolidated_cached_setup_and_failure_annotations() -> None:
    _, doc = _load_workflow()
    steps = doc["jobs"]["draft"]["steps"]
    assert isinstance(steps, list)

    setup_steps = [s for s in steps if isinstance(s, dict) and s.get("uses") == "./.github/actions/setup"]
    assert len(setup_steps) == 1
    setup_with = setup_steps[0].get("with")
    assert isinstance(setup_with, dict)
    assert setup_with.get("python") == "3.14"
    assert setup_with.get("npm") == "true"
    assert "numpy" in str(setup_with.get("pip", ""))
    assert "jinja2" in str(setup_with.get("pip", ""))

    measure_steps = [s for s in steps if isinstance(s, dict) and s.get("name") == "Measure"]
    assert len(measure_steps) == 1
    measure_run = str(measure_steps[0].get("run", ""))
    assert "PIPESTATUS[0]" in measure_run
    assert "scripts/ci_summary_table.py" in measure_run
    assert "GITHUB_STEP_SUMMARY" in measure_run
    assert "::error " in measure_run
    assert 'exit "$rc"' in measure_run


def test_draft_run_steps_avoid_direct_expression_injection_and_are_rerun_resilient() -> None:
    text, doc = _load_workflow()
    assert not _UNTRUSTED_CONTEXT_RE.search(text)

    steps = doc["jobs"]["draft"]["steps"]
    run_steps = [s for s in steps if isinstance(s, dict) and "run" in s]
    assert len(run_steps) == 2

    for step in run_steps:
        assert step.get("shell") == "bash"
        run_script = str(step["run"])
        # Matrix/context values must be passed via env:, never interpolated directly into shell code
        assert not _DIRECT_EXPR_RE.search(run_script), f"Direct expression in run block of {step.get('name')}"
        env = step.get("env")
        assert isinstance(env, dict)
        assert env.get("SMALL_MODEL") == "${{ matrix.small }}"
        assert env.get("LARGE_MODEL") == "${{ matrix.large }}"
        assert env.get("LANGUAGE") == "${{ matrix.language }}"

    build_step = run_steps[0]
    build_run = str(build_step["run"])
    assert "mkdir -p downloads prepared" in build_run
    assert 'rm -rf "prepared/${id}"' in build_run
