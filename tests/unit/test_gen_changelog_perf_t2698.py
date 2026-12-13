"""tests/unit/test_gen_changelog_perf_t2698.py (T2698):
Performance and output-readability verification for `scripts/gen_changelog.py`
at large task counts (1,500–3,000+ tasks).
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from scripts import gen_changelog

MONTH_HEADING_RE = re.compile(r"^## (20\d{2}-\d{2}|Undated) \((\d+) tasks\)$")
CATEGORY_HEADING_RE = re.compile(r"^### (.+)$")
BULLET_RE = re.compile(r"^- \[(T(\d+))\]\(([^)]+)\) (.+)$")

SYNTHETIC_TASK_COUNT = 3000
PERF_BUDGET_SECONDS = 5.0


def _build_synthetic_tasks(root: Path, count: int = SYNTHETIC_TASK_COUNT) -> Path:
    tasks_dir = root / "docs" / "tasks"
    tasks_dir.mkdir(parents=True)

    tags = ("WebGPU", "CPU", "モデル", "Python", "UI", "性能", "CI", "文書", "Misc")
    months = ("2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12")

    for i in range(1, count + 1):
        tag = tags[i % len(tags)]
        if i % 100 == 0:
            content = f"# T{i} [{tag}] Undated synthetic task {i}\n\nSummary body for T{i}.\n"
        else:
            month = months[i % len(months)]
            day = (i % 28) + 1
            content = (
                f"# T{i} [{tag}] Synthetic task {i} — 状態: 完了（{month}-{day:02d}）\n\n"
                f"Verified details for T{i}.\n"
            )
        (tasks_dir / f"T{i}.md").write_text(content, encoding="utf-8")

    # Non-task file that collect_tasks must ignore
    (tasks_dir / "README.md").write_text("# Task Archive\n", encoding="utf-8")
    return tasks_dir


def test_gen_changelog_3000_tasks_performance_and_readability(tmp_path: Path) -> None:
    tasks_dir = _build_synthetic_tasks(tmp_path, SYNTHETIC_TASK_COUNT)

    t0 = time.perf_counter()
    entries = gen_changelog.collect_tasks(tasks_dir, repo_root=tmp_path)
    rendered = gen_changelog.format_changelog(entries)
    elapsed = time.perf_counter() - t0

    assert len(entries) == SYNTHETIC_TASK_COUNT
    assert elapsed < PERF_BUDGET_SECONDS, (
        f"Generating changelog for {SYNTHETIC_TASK_COUNT} tasks took {elapsed:.3f}s "
        f"(budget {PERF_BUDGET_SECONDS:.1f}s)"
    )

    # Determinism: identical output on repeated formatting
    assert gen_changelog.format_changelog(entries) == rendered

    # Clean Markdown hygiene
    assert rendered.startswith("# Changelog\n")
    assert rendered.endswith("\n")
    assert "\r\n" not in rendered
    assert "\n\n\n" not in rendered
    assert f"Total archived tasks: **{SYNTHETIC_TASK_COUNT}**" in rendered

    # Parse structure: month ordering, category ordering, descending task numbers, zero duplicates
    months_seen: list[str] = []
    seen_task_ids: set[str] = set()
    current_month: str | None = None
    month_bullet_counts: dict[str, int] = {}
    month_declared_counts: dict[str, int] = {}
    categories_in_month: list[str] = []
    task_nums_in_cat: list[int] = []

    def _flush_category() -> None:
        if task_nums_in_cat:
            assert task_nums_in_cat == sorted(task_nums_in_cat, reverse=True)
            task_nums_in_cat.clear()

    def _flush_month() -> None:
        _flush_category()
        if categories_in_month:
            expected_cat_order = sorted(
                categories_in_month,
                key=lambda c: (gen_changelog.CATEGORY_ORDER.get(c, 999), c),
            )
            assert categories_in_month == expected_cat_order
            categories_in_month.clear()

    for line in rendered.splitlines():
        mm = MONTH_HEADING_RE.match(line)
        if mm:
            _flush_month()
            current_month = mm.group(1)
            months_seen.append(current_month)
            month_declared_counts[current_month] = int(mm.group(2))
            month_bullet_counts[current_month] = 0
            continue

        cm = CATEGORY_HEADING_RE.match(line)
        if cm:
            _flush_category()
            categories_in_month.append(cm.group(1))
            continue

        bm = BULLET_RE.match(line)
        if bm:
            tid, tnum_str, rel_path, title = bm.groups()
            assert tid not in seen_task_ids, f"Duplicate task ID in changelog: {tid}"
            seen_task_ids.add(tid)
            assert rel_path == f"docs/tasks/{tid}.md"
            assert len(title.strip()) > 0
            task_nums_in_cat.append(int(tnum_str))
            assert current_month is not None
            month_bullet_counts[current_month] += 1

    _flush_month()

    # All 3,000 tasks accounted for with zero duplicates
    assert len(seen_task_ids) == SYNTHETIC_TASK_COUNT
    assert month_bullet_counts == month_declared_counts

    # Dated months strictly descending, Undated last
    assert months_seen[-1] == "Undated"
    dated_months = months_seen[:-1]
    assert dated_months == sorted(dated_months, reverse=True)


def test_gen_changelog_cli_write_and_check_roundtrip_on_large_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks_dir = _build_synthetic_tasks(tmp_path, 1500)
    out_path = tmp_path / "CHANGELOG.md"

    t0 = time.perf_counter()
    rc_write = gen_changelog.main(
        ["--write", "--tasks-dir", str(tasks_dir), "--output", str(out_path), "--repo-root", str(tmp_path)]
    )
    rc_check = gen_changelog.main(
        ["--check", "--tasks-dir", str(tasks_dir), "--output", str(out_path), "--repo-root", str(tmp_path)]
    )
    elapsed = time.perf_counter() - t0

    captured = capsys.readouterr()
    assert rc_write == 0
    assert rc_check == 0
    assert "OK: CHANGELOG.md is up to date (1500 tasks)." in captured.out
    assert captured.err == ""
    assert elapsed < PERF_BUDGET_SECONDS


def test_real_repo_gen_changelog_check_within_budget(capsys: pytest.CaptureFixture[str]) -> None:
    t0 = time.perf_counter()
    rc = gen_changelog.main(["--check"])
    elapsed = time.perf_counter() - t0

    captured = capsys.readouterr()
    assert rc == 0, f"gen_changelog --check failed:\n{captured.err}"
    assert captured.err == ""
    assert "OK: CHANGELOG.md is up to date" in captured.out
    assert elapsed < PERF_BUDGET_SECONDS, (
        f"Real repo gen_changelog --check took {elapsed:.3f}s (budget {PERF_BUDGET_SECONDS:.1f}s)"
    )

    m = re.search(r"\((\d+) tasks\)", captured.out)
    assert m is not None
    assert int(m.group(1)) >= 1500
