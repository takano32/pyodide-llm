"""T2696: Bidirectional sync audit between .github/workflows/*.yml and docs/notes/ci-workflows-playbook.md."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
PLAYBOOK_PATH = ROOT / "docs" / "notes" / "ci-workflows-playbook.md"


def _load_workflows() -> dict[str, dict[str, Any]]:
    workflows: dict[str, dict[str, Any]] = {}
    for wf_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"Workflow {wf_path.name} did not parse to a YAML mapping"
        workflows[wf_path.name] = data
    return workflows


def _extract_documented_workflow_files(markdown: str) -> set[str]:
    # Extract backtick-quoted workflow filenames referenced in the playbook,
    # excluding placeholder tokens like `<workflow.yml>`.
    found = set(re.findall(r"`([A-Za-z0-9._-]+\.yml)`", markdown))
    return found


def test_ci_playbook_exists_and_has_triage_guidance() -> None:
    assert PLAYBOOK_PATH.is_file(), f"Missing CI playbook: {PLAYBOOK_PATH}"
    text = PLAYBOOK_PATH.read_text(encoding="utf-8")
    assert len(text.strip()) > 0
    assert "gh run rerun" in text
    assert "gh workflow run" in text


def test_ci_playbook_bidirectional_sync_with_github_workflows() -> None:
    workflows = _load_workflows()
    assert len(workflows) > 0, "Expected at least one workflow in .github/workflows/"

    text = PLAYBOOK_PATH.read_text(encoding="utf-8")
    actual_files = set(workflows.keys())
    documented_files = _extract_documented_workflow_files(text)

    missing = sorted(actual_files - documented_files)
    stale = sorted(documented_files - actual_files)
    assert not missing, f"Workflows missing from {PLAYBOOK_PATH.name}: {missing}"
    assert not stale, f"Stale workflows in {PLAYBOOK_PATH.name} not in .github/workflows/: {stale}"


def test_ci_playbook_records_workflow_names_and_triggers() -> None:
    workflows = _load_workflows()
    text = PLAYBOOK_PATH.read_text(encoding="utf-8")

    for filename, data in workflows.items():
        wf_name = data.get("name")
        if isinstance(wf_name, str) and wf_name:
            assert wf_name in text, f"Workflow name {wf_name!r} ({filename}) missing from playbook"

        # PyYAML parses bare `on:` as boolean True unless quoted
        on_block = data.get("on") if "on" in data else data.get(True)
        if isinstance(on_block, dict) or isinstance(on_block, list):
            triggers = [str(k) for k in on_block]
        elif isinstance(on_block, str):
            triggers = [on_block]
        else:
            triggers = []

        # Locate the dedicated section for this workflow to ensure its triggers are documented there
        section_match = re.search(
            rf"^###\s+\d+\.\s+`{re.escape(filename)}`.*?(?=^###\s+\d+\.|\Z)",
            text,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert section_match is not None, f"Dedicated playbook section missing for {filename}"
        section_text = section_match.group(0)
        for trigger in triggers:
            assert trigger in section_text, f"Trigger {trigger!r} for {filename} missing in its playbook section"
