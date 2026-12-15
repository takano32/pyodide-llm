"""Documentation integrity tests: broken relative links, anchors, external URL format, orphan pages, and stale adding paths (T939.3.2, T1405)."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT / "docs"
TASK_ARCHIVE_RE = re.compile(r"^T\d+\.md$")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
FENCED_RE = re.compile(r"```.*?```", flags=re.DOTALL)
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", flags=re.MULTILINE)
HTML_ANCHOR_RE = re.compile(r'<a\s+(?:id|name)=["\']([^"\']+)["\']')
ADDING_PATH_RE = re.compile(
    r"`((?:src|tests|scripts|kernels|docs|benchmark|convert|models)/[A-Za-z0-9_./-]+)`"
)


def _all_doc_files() -> list[Path]:
    return sorted(DOCS_DIR.rglob("*.md"))


def _non_task_doc_files() -> list[Path]:
    return [
        p
        for p in _all_doc_files()
        if not (p.parent == DOCS_DIR / "tasks" and TASK_ARCHIVE_RE.match(p.name))
    ]


def _github_slug(heading: str) -> str:
    """Compute GitHub-compatible Markdown heading anchor slug."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    cleaned = cleaned.replace("`", "").strip().lower()
    chars = [ch for ch in cleaned if ch.isalnum() or ch in (" ", "-", "_")]
    return "".join(chars).replace(" ", "-")


def _heading_slugs(md_path: Path) -> set[str]:
    text = FENCED_RE.sub("", md_path.read_text(encoding="utf-8", errors="replace"))
    seen: dict[str, int] = {}
    slugs: set[str] = set()
    for match in HEADING_RE.finditer(text):
        base = _github_slug(match.group(1))
        if not base:
            continue
        count = seen.get(base, 0)
        slugs.add(base if count == 0 else f"{base}-{count}")
        seen[base] = count + 1
    for match in HTML_ANCHOR_RE.finditer(text):
        slugs.add(match.group(1).strip().lower())
    return slugs


def _validate_external_url(raw: str) -> str | None:
    """Return an error reason if an external http(s) URL is malformed, else None."""
    if raw.startswith(("http:/", "https:/")) and not raw.startswith(("http://", "https://")):
        return "missing double slash in scheme"
    if any(ch.isspace() for ch in raw):
        return "contains unencoded whitespace"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return f"unsupported scheme: {parsed.scheme}"
    if not parsed.netloc or "." not in parsed.netloc and parsed.hostname not in ("localhost", "127.0.0.1"):
        return f"invalid host: {parsed.netloc!r}"
    return None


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
    targets = _all_doc_files() + root_docs

    broken: list[str] = []
    for md in targets:
        for raw, resolved in _iter_relative_links(md):
            if not resolved.exists():
                rel_md = md.relative_to(ROOT).as_posix()
                broken.append(f"{rel_md} -> {raw}")

    assert not broken, "Broken relative links found:\n" + "\n".join(broken)


def test_markdown_heading_anchors_exist() -> None:
    root_docs = [p for p in (ROOT / "README.md", ROOT / "AGENTS.md") if p.exists()]
    targets = _non_task_doc_files() + root_docs
    slug_cache: dict[Path, set[str]] = {}
    broken_anchors: list[str] = []

    for md in targets:
        cleaned = FENCED_RE.sub("", md.read_text(encoding="utf-8", errors="replace"))
        for match in LINK_RE.finditer(cleaned):
            raw = match.group(1).strip()
            if not raw or raw.startswith(("http://", "https://", "mailto:")) or "#" not in raw:
                continue
            file_part, anchor = raw.split("#", 1)
            anchor_norm = unquote(anchor.strip()).lower()
            if not anchor_norm:
                continue
            if not file_part:
                target_file = md.resolve()
            elif file_part.startswith("/"):
                target_file = (ROOT / file_part.lstrip("/")).resolve()
            else:
                target_file = (md.parent / file_part).resolve()
            if target_file.suffix.lower() != ".md" or not target_file.exists():
                continue
            if target_file not in slug_cache:
                slug_cache[target_file] = _heading_slugs(target_file)
            if anchor_norm not in slug_cache[target_file]:
                rel_md = md.relative_to(ROOT).as_posix()
                broken_anchors.append(f"{rel_md} -> {raw}")

    assert not broken_anchors, "Broken Markdown heading anchors found:\n" + "\n".join(broken_anchors)


def test_external_link_format_valid() -> None:
    root_docs = [p for p in (ROOT / "README.md", ROOT / "AGENTS.md") if p.exists()]
    targets = _non_task_doc_files() + root_docs
    malformed: list[str] = []

    for md in targets:
        cleaned = FENCED_RE.sub("", md.read_text(encoding="utf-8", errors="replace"))
        for match in LINK_RE.finditer(cleaned):
            raw = match.group(1).strip()
            if not raw.startswith(("http://", "https://", "http:/", "https:/")):
                continue
            reason = _validate_external_url(raw)
            if reason is not None:
                rel_md = md.relative_to(ROOT).as_posix()
                malformed.append(f"{rel_md} -> {raw} ({reason})")

    assert not malformed, "Malformed external URLs found:\n" + "\n".join(malformed)


def test_anchor_slug_and_external_url_helpers() -> None:
    assert _github_slug("Worker Lifecycle & Fallback Priority") == "worker-lifecycle--fallback-priority"
    assert _github_slug("`coi.yml` 運用メモ") == "coiyml-運用メモ"
    assert _validate_external_url("https://example.com/path?x=1#top") is None
    assert _validate_external_url("https:/broken.example.com") is not None
    assert _validate_external_url("https://example.com/has space") is not None
    assert _validate_external_url("https://nodot/path") is not None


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
            if "*" in cand or "<" in cand or "{" in cand or cand.endswith("/") or cand.startswith("src/runtime/built/"):
                continue
            if not (ROOT / cand).exists():
                rel_md = md.relative_to(ROOT).as_posix()
                missing.append(f"{rel_md}: `{cand}`")

    assert not missing, "Stale paths referenced in docs/notes/adding:\n" + "\n".join(sorted(set(missing)))
