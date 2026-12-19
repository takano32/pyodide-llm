#!/usr/bin/env python3
"""Generate and verify banded CHANGELOG.md and docs/changelog/CHANGELOG-T*.md from docs/tasks/T*.md."""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS_DIR = ROOT / "docs" / "tasks"
DEFAULT_OUTPUT = ROOT / "CHANGELOG.md"
DEFAULT_ARCHIVE_DIR = ROOT / "docs" / "changelog"

BAND_SIZE = 500
RECENT_ENTRY_LIMIT = 150

TASK_FILE_RE = re.compile(r"^T(\d+)\.md$")
BAND_FILE_RE = re.compile(r"^CHANGELOG-T\d+-T\d+\.md$")
HEADING_RE = re.compile(r"^#{1,3}\s+(T\d+)\s*(.*)$")
TAG_RE = re.compile(r"\[([^\]]+)\]")
STATUS_SPLIT_RE = re.compile(r"\s+[—-]\s+状態[:：].*$")
DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

PRIORITY_TAGS = frozenset({"最優先", "高", "中", "低", "終盤"})

# Ordered mapping from normalized category to matching tag keywords.
CATEGORY_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "WebGPU & Shaders",
        frozenset({"WebGPU", "GPU", "WGSL", "描画", "シェーダ", "shader"}),
    ),
    (
        "CPU & Kernels",
        frozenset({"CPU", "WASM", "カーネル", "C", "SIMD", "Threads", "メモリ"}),
    ),
    (
        "Models & Conversion",
        frozenset({"モデル", "変換", "GGUF", "量子化", "Bonsai", "トークナイザ", "マルチモーダル", "音声"}),
    ),
    (
        "Python & Engine",
        frozenset({"Python", "API", "エンジン", "推論", "RAG", "設計", "改革", "整理", "解析分割"}),
    ),
    (
        "UI & UX",
        frozenset({"UI", "UX", "PWA", "音声UI", "アクセシビリティ", "i18n"}),
    ),
    (
        "Benchmarks & Performance",
        frozenset({"性能", "計測", "計測実行", "ベンチマーク", "実機", "遠隔試験"}),
    ),
    (
        "CI, Tests & Operations",
        frozenset({"CI", "テスト", "試験", "運用", "セキュリティ", "バグ", "リリース", "Docker"}),
    ),
    (
        "Documentation",
        frozenset({"文書", "ドキュメント"}),
    ),
)

CATEGORY_ORDER: dict[str, int] = {
    name: idx for idx, (name, _) in enumerate(CATEGORY_RULES)
}
CATEGORY_ORDER["Other"] = len(CATEGORY_RULES)


@dataclass(frozen=True)
class TaskEntry:
    task_num: int
    task_id: str
    title: str
    tags: tuple[str, ...]
    category: str
    date: str  # YYYY-MM-DD or "Undated"
    month: str  # YYYY-MM or "Undated"
    rel_path: str


def band_bounds(task_num: int, band_size: int = BAND_SIZE) -> tuple[int, int]:
    """Return inclusive 1-based (lo, hi) task number band for task_num."""
    lo = ((max(1, task_num) - 1) // band_size) * band_size + 1
    return lo, lo + band_size - 1


def band_filename(lo: int, hi: int) -> str:
    """Return canonical banded archive filename for inclusive range [lo, hi]."""
    return f"CHANGELOG-T{lo:04d}-T{hi:04d}.md"


def _classify_category(tags: tuple[str, ...]) -> str:
    tag_set = set(tags)
    for category, keywords in CATEGORY_RULES:
        if tag_set & keywords:
            return category
    return "Other"


def _extract_date(heading: str, lines: list[str]) -> str:
    # 1. Prefer date directly on the heading line (e.g. 完了（2026-10-13）).
    heading_dates = DATE_RE.findall(heading)
    if heading_dates:
        return heading_dates[-1]

    # 2. Prefer date on a completion/result line near the top of the file.
    for line in lines[:30]:
        if any(kw in line for kw in ("完了", "実施", "検証", "記録", "Date", "日付")):
            found = [d for d in DATE_RE.findall(line) if d >= "2025-01-01"]
            if found:
                return found[-1]

    # 3. Fallback to any plausible project-era date (2025-01-01 or later).
    all_dates = [d for d in DATE_RE.findall("\n".join(lines)) if d >= "2025-01-01"]
    if all_dates:
        return max(all_dates)

    return "Undated"


def parse_task_file(path: Path, repo_root: Path = ROOT) -> TaskEntry | None:
    """Parse a single docs/tasks/T*.md file into a TaskEntry."""
    m_name = TASK_FILE_RE.match(path.name)
    if not m_name:
        return None
    task_num = int(m_name.group(1))
    task_id = f"T{m_name.group(1)}"

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    heading_line = ""
    rest = ""
    for line in lines:
        hm = HEADING_RE.match(line.strip())
        if hm:
            heading_line = line.strip()
            rest = hm.group(2).strip()
            break

    raw_tags = TAG_RE.findall(rest)
    tags = tuple(t.strip() for t in raw_tags if t.strip() and t.strip() not in PRIORITY_TAGS)

    title = TAG_RE.sub("", rest)
    title = STATUS_SPLIT_RE.sub("", title)
    title = re.sub(r"\s+", " ", title).strip()
    if not title:
        title = task_id

    date = _extract_date(heading_line, lines)
    month = date[:7] if date != "Undated" else "Undated"
    category = _classify_category(tags)

    try:
        rel_path = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_path = f"docs/tasks/{path.name}"

    return TaskEntry(
        task_num=task_num,
        task_id=task_id,
        title=title,
        tags=tags,
        category=category,
        date=date,
        month=month,
        rel_path=rel_path,
    )


def collect_tasks(tasks_dir: Path = DEFAULT_TASKS_DIR, repo_root: Path = ROOT) -> list[TaskEntry]:
    """Collect all completed task entries sorted deterministically by task_num descending."""
    if not tasks_dir.is_dir():
        return []
    entries: list[TaskEntry] = []
    for path in sorted(tasks_dir.iterdir(), key=lambda p: p.name):
        if not path.is_file():
            continue
        entry = parse_task_file(path, repo_root=repo_root)
        if entry is not None:
            entries.append(entry)
    entries.sort(key=lambda e: (-e.task_num, e.task_id))
    return entries


def _render_month_sections(
    entries: list[TaskEntry],
    *,
    month_level: str = "##",
    category_level: str = "###",
    archive_link: bool = False,
) -> list[str]:
    """Render entries grouped by month (descending, Undated last) and category."""
    by_month: dict[str, list[TaskEntry]] = defaultdict(list)
    for entry in entries:
        by_month[entry.month].append(entry)

    dated_months = sorted((m for m in by_month if m != "Undated"), reverse=True)
    ordered_months = list(dated_months)
    if "Undated" in by_month:
        ordered_months.append("Undated")

    lines: list[str] = []
    for month in ordered_months:
        month_entries = by_month[month]
        lines.append(f"{month_level} {month} ({len(month_entries)} tasks)")
        lines.append("")

        by_cat: dict[str, list[TaskEntry]] = defaultdict(list)
        for entry in month_entries:
            by_cat[entry.category].append(entry)

        ordered_cats = sorted(by_cat.keys(), key=lambda c: (CATEGORY_ORDER.get(c, 999), c))
        for cat in ordered_cats:
            lines.append(f"{category_level} {cat}")
            cat_entries = sorted(by_cat[cat], key=lambda e: (-e.task_num, e.task_id))
            for entry in cat_entries:
                date_suffix = f" ({entry.date})" if entry.date != "Undated" else ""
                link_path = f"../tasks/{entry.task_id}.md" if archive_link else entry.rel_path
                lines.append(f"- [{entry.task_id}]({link_path}) {entry.title}{date_suffix}")
            lines.append("")

    return lines


def format_changelog(entries: list[TaskEntry]) -> str:
    """Render a deterministic single-file Markdown CHANGELOG grouped by month and area."""
    dated_months = sorted({e.month for e in entries if e.month != "Undated"}, reverse=True)
    lines: list[str] = [
        "# Changelog",
        "",
        "<!-- Auto-generated by scripts/gen_changelog.py from docs/tasks/T*.md. Do not edit manually. -->",
        "",
        f"Total archived tasks: **{len(entries)}** across **{len(dated_months)}** dated month(s).",
        "Regenerate with `python3 scripts/gen_changelog.py --write` and verify with `python3 scripts/gen_changelog.py --check`.",
        "",
    ]
    lines.extend(_render_month_sections(entries))
    return "\n".join(lines).rstrip() + "\n"


def format_banded_changelog(
    entries: list[TaskEntry],
    *,
    recent_limit: int = RECENT_ENTRY_LIMIT,
    band_size: int = BAND_SIZE,
    archive_rel_dir: str = "docs/changelog",
) -> tuple[str, dict[str, str]]:
    """Render compact root CHANGELOG.md plus banded docs/changelog/CHANGELOG-T*.md archives."""
    dated_months = sorted({e.month for e in entries if e.month != "Undated"}, reverse=True)

    by_band: dict[tuple[int, int], list[TaskEntry]] = defaultdict(list)
    for entry in entries:
        by_band[band_bounds(entry.task_num, band_size=band_size)].append(entry)

    ordered_bands = sorted(by_band.keys(), reverse=True)
    band_files: dict[str, str] = {}

    for idx, (lo, hi) in enumerate(ordered_bands):
        band_entries = sorted(by_band[(lo, hi)], key=lambda e: (-e.task_num, e.task_id))
        fname = band_filename(lo, hi)
        min_id = band_entries[-1].task_id
        max_id = band_entries[0].task_id
        nav_parts = ["[CHANGELOG.md](../../CHANGELOG.md)"]
        if idx > 0:
            newer_lo, newer_hi = ordered_bands[idx - 1]
            nav_parts.append(
                f"Newer: [T{newer_lo:04d}–T{newer_hi:04d}]({band_filename(newer_lo, newer_hi)})"
            )
        if idx + 1 < len(ordered_bands):
            older_lo, older_hi = ordered_bands[idx + 1]
            nav_parts.append(
                f"Older: [T{older_lo:04d}–T{older_hi:04d}]({band_filename(older_lo, older_hi)})"
            )

        band_lines: list[str] = [
            f"# Changelog Archive (T{lo:04d}–T{hi:04d})",
            "",
            "<!-- Auto-generated by scripts/gen_changelog.py from docs/tasks/T*.md. Do not edit manually. -->",
            "",
            " | ".join(nav_parts),
            "",
            f"Archived tasks in this band: **{len(band_entries)}** ({min_id}–{max_id}).",
            "",
        ]
        band_lines.extend(_render_month_sections(band_entries, archive_link=True))
        band_files[fname] = "\n".join(band_lines).rstrip() + "\n"

    root_lines: list[str] = [
        "# Changelog",
        "",
        "<!-- Auto-generated by scripts/gen_changelog.py from docs/tasks/T*.md. Do not edit manually. -->",
        "",
        f"Total archived tasks: **{len(entries)}** across **{len(dated_months)}** dated month(s) "
        f"in **{len(ordered_bands)}** banded archive(s).",
        "Regenerate with `python3 scripts/gen_changelog.py --write` (or `python3 tests/ledger.py index`) "
        "and verify with `python3 scripts/gen_changelog.py --check`.",
        "",
        "## Banded Archives",
        "",
        "| Band | Tasks | Task Range |",
        "|---|---:|---|",
    ]

    for lo, hi in ordered_bands:
        band_entries = by_band[(lo, hi)]
        fname = band_filename(lo, hi)
        min_id = min(band_entries, key=lambda e: e.task_num).task_id
        max_id = max(band_entries, key=lambda e: e.task_num).task_id
        task_range = min_id if min_id == max_id else f"{min_id}–{max_id}"
        root_lines.append(
            f"| [T{lo:04d}–T{hi:04d}]({archive_rel_dir}/{fname}) | {len(band_entries)} | {task_range} |"
        )

    recent_entries = entries[:recent_limit]
    if recent_entries:
        root_lines.extend([
            "",
            f"## Recent Entries (Latest {len(recent_entries)} Tasks)",
            "",
        ])
        root_lines.extend(
            _render_month_sections(
                recent_entries,
                month_level="###",
                category_level="####",
                archive_link=False,
            )
        )

    root_text = "\n".join(root_lines).rstrip() + "\n"
    return root_text, band_files


def _resolve_archive_dir(archive_dir: Path | None, repo_root: Path) -> Path:
    return archive_dir if archive_dir is not None else repo_root / "docs" / "changelog"


def sync_changelog(
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    output: Path = DEFAULT_OUTPUT,
    archive_dir: Path | None = None,
    repo_root: Path = ROOT,
) -> tuple[int, int]:
    """Write banded CHANGELOG.md and docs/changelog/CHANGELOG-T*.md archives.

    Returns (task_count, band_file_count).
    """
    resolved_archive = _resolve_archive_dir(archive_dir, repo_root)
    try:
        archive_rel_dir = resolved_archive.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        archive_rel_dir = "docs/changelog"

    entries = collect_tasks(tasks_dir, repo_root=repo_root)
    root_text, band_files = format_banded_changelog(entries, archive_rel_dir=archive_rel_dir)

    output.write_text(root_text, encoding="utf-8")
    resolved_archive.mkdir(parents=True, exist_ok=True)
    for fname, content in band_files.items():
        (resolved_archive / fname).write_text(content, encoding="utf-8")

    # Remove stale banded archive files no longer represented by docs/tasks/T*.md.
    for existing in sorted(resolved_archive.iterdir()):
        if existing.is_file() and BAND_FILE_RE.match(existing.name) and existing.name not in band_files:
            existing.unlink()

    return len(entries), len(band_files)


def check_changelog(
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    output: Path = DEFAULT_OUTPUT,
    archive_dir: Path | None = None,
    repo_root: Path = ROOT,
) -> tuple[int, list[str], list[str]]:
    """Verify CHANGELOG.md and docs/changelog/CHANGELOG-T*.md match generated output.

    Returns (task_count, problems, root_diff_lines).
    """
    resolved_archive = _resolve_archive_dir(archive_dir, repo_root)
    try:
        archive_rel_dir = resolved_archive.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        archive_rel_dir = "docs/changelog"

    entries = collect_tasks(tasks_dir, repo_root=repo_root)
    root_text, band_files = format_banded_changelog(entries, archive_rel_dir=archive_rel_dir)

    problems: list[str] = []
    root_diff: list[str] = []

    if not output.exists():
        problems.append(f"{output.name} does not exist")
    else:
        current = output.read_text(encoding="utf-8")
        if current != root_text:
            problems.append(f"{output.name} is out of date")
            root_diff = list(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    root_text.splitlines(keepends=True),
                    fromfile=str(output),
                    tofile="generated",
                    n=2,
                )
            )

    if not resolved_archive.is_dir():
        if band_files:
            problems.append(f"{archive_rel_dir}/ does not exist")
    else:
        for fname, expected in band_files.items():
            target = resolved_archive / fname
            if not target.exists():
                problems.append(f"{archive_rel_dir}/{fname} is missing")
            elif target.read_text(encoding="utf-8") != expected:
                problems.append(f"{archive_rel_dir}/{fname} is out of date")
        problems.extend(
            f"stale archive {archive_rel_dir}/{existing.name}"
            for existing in sorted(resolved_archive.iterdir())
            if existing.is_file() and BAND_FILE_RE.match(existing.name) and existing.name not in band_files
        )

    return len(entries), problems, root_diff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify banded CHANGELOG.md and docs/changelog/CHANGELOG-T*.md from docs/tasks/T*.md."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write generated output to CHANGELOG.md and archives")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify CHANGELOG.md and banded archives match generated output (exit 1 on mismatch)",
    )
    mode.add_argument("--stdout", action="store_true", help="Print generated root CHANGELOG.md to stdout")
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=DEFAULT_TASKS_DIR,
        help="Directory containing T*.md archive files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Target CHANGELOG.md path",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Directory for banded CHANGELOG-T*.md archives (default: <repo-root>/docs/changelog)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root for computing relative archive links",
    )
    args = parser.parse_args(argv)

    if args.stdout:
        entries = collect_tasks(args.tasks_dir, repo_root=args.repo_root)
        resolved_archive = _resolve_archive_dir(args.archive_dir, args.repo_root)
        try:
            archive_rel_dir = resolved_archive.resolve().relative_to(args.repo_root.resolve()).as_posix()
        except ValueError:
            archive_rel_dir = "docs/changelog"
        root_text, _ = format_banded_changelog(entries, archive_rel_dir=archive_rel_dir)
        sys.stdout.write(root_text)
        return 0

    if args.check:
        task_count, problems, root_diff = check_changelog(
            tasks_dir=args.tasks_dir,
            output=args.output,
            archive_dir=args.archive_dir,
            repo_root=args.repo_root,
        )
        if problems:
            sys.stderr.write(
                "ERROR: CHANGELOG.md is out of date ("
                + "; ".join(problems)
                + "). Run: python3 scripts/gen_changelog.py --write\n"
            )
            if root_diff:
                sys.stderr.writelines(root_diff[:60])
            return 1
        print(f"OK: {args.output.name} is up to date ({task_count} tasks).")
        return 0

    # Default or --write
    task_count, band_count = sync_changelog(
        tasks_dir=args.tasks_dir,
        output=args.output,
        archive_dir=args.archive_dir,
        repo_root=args.repo_root,
    )
    print(f"Wrote {args.output} and {band_count} archive file(s) ({task_count} tasks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
