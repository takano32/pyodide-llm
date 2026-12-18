"""T3145: Automated documentation link integrity and stale script reference audit."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
STALE_TS_SCRIPT_RE = re.compile(r"scripts/(?:validate_wgsl|export_catalog|update_catalog_entry)\.ts\b")


def _active_doc_files() -> list[Path]:
    files = [REPO_ROOT / "README.md"]
    for pat in (
        "docs/*.md",
        "docs/notes/guides/*.md",
        "docs/agents/*.md",
        "docs/notes/adding/*.md",
        "docs/notes/learned/*.md",
    ):
        files.extend(sorted(REPO_ROOT.glob(pat)))
    return [p for p in files if p.is_file()]


def test_zero_broken_relative_links_in_active_docs() -> None:
    broken: list[str] = []
    for md in _active_doc_files():
        text = md.read_text(encoding="utf-8", errors="ignore")
        for match in LINK_RE.finditer(text):
            href = match.group(1)
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (md.parent / href).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {href}")
    assert broken == [], f"Broken relative links found: {broken}"


def test_no_stale_deleted_ts_scripts_in_active_guides() -> None:
    offenders: list[str] = []
    for md in _active_doc_files():
        text = md.read_text(encoding="utf-8", errors="ignore")
        if STALE_TS_SCRIPT_RE.search(text):
            offenders.append(str(md.relative_to(REPO_ROOT)))
    assert offenders == [], f"Stale deleted .ts script references found in active docs: {offenders}"


def test_core_docs_and_agents_present() -> None:
    top_docs = list((REPO_ROOT / "docs").glob("*.md"))
    agent_docs = list((REPO_ROOT / "docs" / "agents").glob("*.md"))
    assert len(top_docs) >= 10
    assert len(agent_docs) >= 10
