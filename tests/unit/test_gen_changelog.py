"""Unit tests for scripts/gen_changelog.py (T939.3.1)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "gen_changelog.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("gen_changelog", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["gen_changelog"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_and_deterministic_format(tmp_path: Path) -> None:
    mod = _load_module()
    tasks_dir = tmp_path / "docs" / "tasks"
    tasks_dir.mkdir(parents=True)

    (tasks_dir / "T101.md").write_text(
        "### T101 [高][WebGPU] Shader fix — 状態: 完了（2026-11-20）\n\n- details\n",
        encoding="utf-8",
    )
    (tasks_dir / "T102.md").write_text(
        "# T102 [低][Python] Add CLI helper — 状態: **完了**\n\n- 完了記録 (2026-12-01): done\n",
        encoding="utf-8",
    )
    (tasks_dir / "T100.md").write_text(
        "### T100 [文書] Old doc note — 状態: 完了\n\n- undated\n",
        encoding="utf-8",
    )

    entries_a = mod.collect_tasks(tasks_dir, repo_root=tmp_path)
    entries_b = mod.collect_tasks(tasks_dir, repo_root=tmp_path)
    out_a = mod.format_changelog(entries_a)
    out_b = mod.format_changelog(entries_b)

    assert out_a == out_b
    assert [e.task_id for e in entries_a] == ["T102", "T101", "T100"]
    assert "## 2026-12 (1 tasks)" in out_a
    assert "## 2026-11 (1 tasks)" in out_a
    assert "## Undated (1 tasks)" in out_a
    assert out_a.index("## 2026-12") < out_a.index("## 2026-11") < out_a.index("## Undated")
    assert "[T102](docs/tasks/T102.md) Add CLI helper (2026-12-01)" in out_a
    assert "[T101](docs/tasks/T101.md) Shader fix (2026-11-20)" in out_a
    assert "[T100](docs/tasks/T100.md) Old doc note" in out_a


def test_cli_write_and_check_detects_drift(tmp_path: Path) -> None:
    mod = _load_module()
    tasks_dir = tmp_path / "docs" / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "T200.md").write_text(
        "### T200 [中][CI] Pipeline check — 状態: 完了（2026-12-05）\n",
        encoding="utf-8",
    )
    output = tmp_path / "CHANGELOG.md"

    # Missing file -> --check fails
    rc_missing = mod.main(
        ["--check", "--tasks-dir", str(tasks_dir), "--output", str(output), "--repo-root", str(tmp_path)]
    )
    assert rc_missing == 1

    # --write succeeds and subsequent --check passes
    rc_write = mod.main(
        ["--write", "--tasks-dir", str(tasks_dir), "--output", str(output), "--repo-root", str(tmp_path)]
    )
    assert rc_write == 0
    rc_ok = mod.main(
        ["--check", "--tasks-dir", str(tasks_dir), "--output", str(output), "--repo-root", str(tmp_path)]
    )
    assert rc_ok == 0

    # Tampering causes --check to fail
    output.write_text(output.read_text(encoding="utf-8") + "\nmanual drift\n", encoding="utf-8")
    rc_drift = mod.main(
        ["--check", "--tasks-dir", str(tasks_dir), "--output", str(output), "--repo-root", str(tmp_path)]
    )
    assert rc_drift == 1


def test_repo_changelog_is_up_to_date() -> None:
    mod = _load_module()
    assert mod.main(["--check"]) == 0
