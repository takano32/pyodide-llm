"""T1191: Verify auto-generation and drift detection for docs/notes/adding/family.md."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gen_family_constraints.py"
SCHEMA = ROOT / "schema" / "families.json"
FAMILY_MD = ROOT / "docs" / "notes" / "adding" / "family.md"


def test_family_constraints_doc_is_up_to_date() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    import json

    expected_count = len(json.loads(SCHEMA.read_text(encoding="utf-8"))["families"])
    assert f"{expected_count} families" in proc.stdout


def test_family_constraints_contains_all_schema_families_and_columns() -> None:
    import json

    families = json.loads(SCHEMA.read_text(encoding="utf-8"))["families"]
    md = FAMILY_MD.read_text(encoding="utf-8")
    assert "<!-- BEGIN:FAMILY_CONSTRAINTS -->" in md
    assert "<!-- END:FAMILY_CONSTRAINTS -->" in md
    assert "最大コンテキスト制約" in md
    assert "対応バックエンド" in md
    assert "推奨量子化" in md
    for entry in families:
        assert f"| {entry['title']} |" in md


def test_family_constraints_detects_drift_and_regenerates(tmp_path: Path) -> None:
    drifted = tmp_path / "family.md"
    drifted.write_text(
        FAMILY_MD.read_text(encoding="utf-8").replace("O(1) 定数状態", "STALE_TEXT"),
        encoding="utf-8",
    )
    bad = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--doc", str(drifted)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    assert "out of date" in bad.stderr

    regen = subprocess.run(
        [sys.executable, str(SCRIPT), "--doc", str(drifted)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert regen.returncode == 0, regen.stderr

    ok = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--doc", str(drifted)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr


def test_family_constraints_rejects_missing_markers(tmp_path: Path) -> None:
    broken = tmp_path / "broken.md"
    broken.write_text("# No markers here\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--doc", str(broken)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr or "could not locate" in proc.stderr


@pytest.mark.parametrize("family_title,expected_snippet", [
    ("GPT-2", "固定位置埋め込み上限"),
    ("BitNet", "i2_s (1.58-bit)"),
    ("RWKV-7", "O(1) 定数状態"),
    ("Gemma 4", "Sliding Window"),
])
def test_family_constraints_specific_entries(family_title: str, expected_snippet: str) -> None:
    md = FAMILY_MD.read_text(encoding="utf-8")
    line = next(row for row in md.splitlines() if row.startswith(f"| {family_title} |"))
    assert expected_snippet in line
