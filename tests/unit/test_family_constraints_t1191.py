"""T1191: Verify auto-generation and drift detection for docs/notes/adding/family.md."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import gen_family_constraints

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "schema" / "families.json"
FAMILY_MD = ROOT / "docs" / "notes" / "adding" / "family.md"


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = gen_family_constraints.main(list(args))
            rc = 0 if result is None else int(result)
        except SystemExit as exc:
            code = exc.code
            if code is None:
                rc = 0
            elif isinstance(code, int):
                rc = code
            else:
                print(code, file=stderr)
                rc = 1
    return SimpleNamespace(returncode=rc, stdout=stdout.getvalue(), stderr=stderr.getvalue())


def test_family_constraints_doc_is_up_to_date() -> None:
    proc = _run_cli("--check")
    assert proc.returncode == 0, proc.stderr or proc.stdout
    expected_count = len(json.loads(SCHEMA.read_text(encoding="utf-8"))["families"])
    assert f"{expected_count} families" in proc.stdout


def test_family_constraints_contains_all_schema_families_and_columns() -> None:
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
    bad = _run_cli("--check", "--doc", str(drifted))
    assert bad.returncode == 1
    assert "out of date" in bad.stderr

    regen = _run_cli("--doc", str(drifted))
    assert regen.returncode == 0, regen.stderr

    ok = _run_cli("--check", "--doc", str(drifted))
    assert ok.returncode == 0, ok.stderr


def test_family_constraints_rejects_missing_markers(tmp_path: Path) -> None:
    broken = tmp_path / "broken.md"
    broken.write_text("# No markers here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="could not locate"):
        gen_family_constraints.main(["--check", "--doc", str(broken)])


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
