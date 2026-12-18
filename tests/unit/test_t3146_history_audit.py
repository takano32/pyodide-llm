"""T3146: Automated git history, revert resolution, and conflict-marker non-regression audit."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFLICT_RE = re.compile(r"^(?:<<<<<<< |>>>>>>> )", re.MULTILINE)
REVERT_COMMITS = ("abbaa168", "54f3d26c", "eb254422", "1031cdd4", "0029e71d", "a722be1c")


def test_no_unresolved_conflict_markers_in_repo() -> None:
    offenders: list[str] = []
    for folder in ("src", "scripts", "tests", "docs", "kernels", "public"):
        base = REPO_ROOT / folder
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix in {".wasm", ".so", ".zip", ".png", ".bin", ".pyc"}:
                continue
            if path.name == "test_t3146_history_audit.py":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if CONFLICT_RE.search(text):
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], f"Unresolved conflict markers found: {offenders}"


def test_no_merge_backup_artifacts() -> None:
    bad = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and p.suffix in {".orig", ".rej"} and ".git" not in p.parts
    ]
    assert bad == [], f"Leftover merge backup files found: {bad}"


def test_six_historical_revert_resolutions_documented_and_held() -> None:
    report = (REPO_ROOT / "docs" / "notes" / "milestones" / "t3146-history-regression-audit.md").read_text(
        encoding="utf-8"
    )
    for sha in REVERT_COMMITS:
        assert sha in report, f"Missing revert/workaround audit entry for {sha}"
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert (REPO_ROOT / "src" / "python" / "engine" / "tokenizer.py").is_file()
    assert (REPO_ROOT / "src" / "runtime" / "forward" / "memory.ts").is_file()
    assert (REPO_ROOT / "public" / "coi.js").is_file()


def test_archived_task_ledger_integrity() -> None:
    tasks_dir = REPO_ROOT / "docs" / "tasks"
    assert tasks_dir.is_dir()
    archived = list(tasks_dir.glob("T*.md"))
    assert len(archived) >= 3100, f"Expected >= 3100 archived tasks, got {len(archived)}"
