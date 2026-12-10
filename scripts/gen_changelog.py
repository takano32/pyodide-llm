#!/usr/bin/env python3
"""Generate and verify CHANGELOG.md deterministically from docs/tasks/T*.md."""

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

TASK_FILE_RE = re.compile(r"^T(\d+)\.md$")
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


def format_changelog(entries: list[TaskEntry]) -> str:
    """Render a deterministic Markdown CHANGELOG grouped by month and area."""
    by_month: dict[str, list[TaskEntry]] = defaultdict(list)
    for entry in entries:
        by_month[entry.month].append(entry)

    dated_months = sorted((m for m in by_month if m != "Undated"), reverse=True)
    ordered_months = list(dated_months)
    if "Undated" in by_month:
        ordered_months.append("Undated")

    lines: list[str] = [
        "# Changelog",
        "",
        "<!-- Auto-generated by scripts/gen_changelog.py from docs/tasks/T*.md. Do not edit manually. -->",
        "",
        f"Total archived tasks: **{len(entries)}** across **{len(dated_months)}** dated month(s).",
        "Regenerate with `python3 scripts/gen_changelog.py --write` and verify with `python3 scripts/gen_changelog.py --check`.",
        "",
    ]

    for month in ordered_months:
        month_entries = by_month[month]
        heading = f"## {month} ({len(month_entries)} tasks)"
        lines.append(heading)
        lines.append("")

        by_cat: dict[str, list[TaskEntry]] = defaultdict(list)
        for entry in month_entries:
            by_cat[entry.category].append(entry)

        ordered_cats = sorted(by_cat.keys(), key=lambda c: (CATEGORY_ORDER.get(c, 999), c))
        for cat in ordered_cats:
            lines.append(f"### {cat}")
            cat_entries = sorted(by_cat[cat], key=lambda e: (-e.task_num, e.task_id))
            for entry in cat_entries:
                date_suffix = f" ({entry.date})" if entry.date != "Undated" else ""
                lines.append(
                    f"- [{entry.task_id}]({entry.rel_path}) {entry.title}{date_suffix}"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify CHANGELOG.md from docs/tasks/T*.md."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Write generated output to CHANGELOG.md")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify CHANGELOG.md matches generated output (exit 1 on mismatch)",
    )
    mode.add_argument("--stdout", action="store_true", help="Print generated output to stdout")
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
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root for computing relative archive links",
    )
    args = parser.parse_args(argv)

    entries = collect_tasks(args.tasks_dir, repo_root=args.repo_root)
    rendered = format_changelog(entries)

    if args.stdout:
        sys.stdout.write(rendered)
        return 0

    if args.check:
        if not args.output.exists():
            sys.stderr.write(f"ERROR: {args.output} does not exist. Run --write first.\n")
            return 1
        current = args.output.read_text(encoding="utf-8")
        if current != rendered:
            diff = list(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    rendered.splitlines(keepends=True),
                    fromfile=str(args.output),
                    tofile="generated",
                    n=2,
                )
            )
            sys.stderr.write("ERROR: CHANGELOG.md is out of date. Run: python3 scripts/gen_changelog.py --write\n")
            sys.stderr.writelines(diff[:60])
            return 1
        print(f"OK: {args.output.name} is up to date ({len(entries)} tasks).")
        return 0

    # Default or --write
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.output} ({len(entries)} tasks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
