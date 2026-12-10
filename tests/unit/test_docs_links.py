"""Documentation integrity tests: broken relative links, orphan pages, and stale adding paths (T939.3.2)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"
TASK_ARCHIVE_RE = re.compile(r"^T\d+\.md$")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
FENCED_RE = re.compile(r"```.*?```", flags=re.DOTALL)
ADDING_PATH_RE = re.compile(
    r"`((?:src|tests|scripts|kernels|docs|benchmark|convert|models)/[A-Za-z0-9_./-]+)`"
)


def _non_task_doc_files() -> list[Path]:
    return sorted(
        p
        for p in DOCS_DIR.rglob("*.md")
        if not (p.parent == DOCS_DIR / "tasks" and TASK_ARCHIVE_RE.match(p.name))
    )


def _iter_relative_links(md_path: Path) -> list[tuple[str, Path]]:
    text = md_path.read_text(encoding="utf-8", errors="replace")
    cleaned = FENCED_RE.sub("", text)
    results: list[tuple[str, Path]] = []
    for match in LINK_RE.finditer(cleaned):
        raw = match.group(1).strip()
        if not raw or raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_part = raw.split("#", 1)[0].split("?", 1)[0]
        if not target_part:
            continue
        if target_part.startswith("/"):
            resolved = (ROOT / target_part.lstrip("/")).resolve()
        else:
            resolved = (md_path.parent / target_part).resolve()
        results.append((raw, resolved))
    return results


def test_no_broken_relative_links_in_docs() -> None:
    root_docs = [p for p in (ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "TASKS.md", ROOT / "CHANGELOG.md") if p.exists()]
    targets = _non_task_doc_files() + root_docs

    broken: list[str] = []
    for md in targets:
        for raw, resolved in _iter_relative_links(md):
            if not resolved.exists():
                rel_md = md.relative_to(ROOT).as_posix()
                broken.append(f"{rel_md} -> {raw}")

    assert not broken, "Broken relative links found:\n" + "\n".join(broken)


def test_no_orphan_pages_in_docs() -> None:
    non_task_docs = _non_task_doc_files()
    incoming: dict[Path, int] = {p.resolve(): 0 for p in non_task_docs}

    sources = non_task_docs + [
        p for p in (ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "TASKS.md", ROOT / "CHANGELOG.md") if p.exists()
    ]
    for src in sources:
        src_resolved = src.resolve()
        for _, resolved in _iter_relative_links(src):
            if resolved in incoming and resolved != src_resolved:
                incoming[resolved] += 1

    orphans = sorted(
        p.relative_to(ROOT).as_posix() for p, count in incoming.items() if count == 0
    )
    assert not orphans, "Orphan documentation pages with 0 incoming links:\n" + "\n".join(orphans)


def test_adding_guides_reference_existing_paths() -> None:
    adding_dir = DOCS_DIR / "notes" / "adding"
    missing: list[str] = []
    for md in sorted(adding_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for match in ADDING_PATH_RE.finditer(text):
            cand = match.group(1).rstrip(".,:;")
            if "*" in cand or "<" in cand or "{" in cand or cand.endswith("/"):
                continue
            if not (ROOT / cand).exists():
                rel_md = md.relative_to(ROOT).as_posix()
                missing.append(f"{rel_md}: `{cand}`")

    assert not missing, "Stale paths referenced in docs/notes/adding:\n" + "\n".join(sorted(set(missing)))
