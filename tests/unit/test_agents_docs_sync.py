"""Sync contract between AGENTS.md and docs/agents/ (T1435)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENTS_MD = ROOT / "AGENTS.md"
AGENTS_DIR = ROOT / "docs" / "agents"


def test_agents_md_links_all_docs_agents_files_without_bloat() -> None:
    agents_text = AGENTS_MD.read_text(encoding="utf-8")
    lines = agents_text.splitlines()
    assert len(lines) <= 60, f"AGENTS.md should stay concise (<= 60 lines) and delegate details to docs/agents/, got {len(lines)}"

    missing: list[str] = []
    for doc in sorted(AGENTS_DIR.glob("*.md")):
        rel = f"docs/agents/{doc.name}"
        if rel not in agents_text:
            missing.append(rel)
    assert missing == [], f"docs/agents/ files missing from AGENTS.md index: {missing}"


def test_verification_doc_lists_latest_preflight_and_quality_gates() -> None:
    ver_text = (AGENTS_DIR / "verification.md").read_text(encoding="utf-8")
    for required in (
        "npm run preflight",
        "npm run check",
        "npm run types",
        "npm run build",
        "dist-check.ts",
        "test_python_ts_boundary.py",
        "test_ts_circular_deps.py",
        "test_css_custom_properties.py",
        "test_html_id_integrity.py",
        "test_python_public_api.py",
        "test_package_dependencies.py",
    ):
        assert required in ver_text, f"docs/agents/verification.md is missing gate reference: {required}"
