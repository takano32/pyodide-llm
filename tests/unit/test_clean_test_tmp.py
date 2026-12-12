"""Unit tests for scripts/clean_test_tmp.py (T2670)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.clean_test_tmp import clean_test_tmp, main


def test_clean_test_tmp_dry_run_and_remove_unicode_spaces(tmp_path: Path) -> None:
    target = tmp_path / "tests" / ".tmp"
    d1 = target / "serving check 試験 42870"
    d2 = target / "page-memory-check-30665"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    (d1 / "sample.txt").write_text("ok", encoding="utf-8")
    (target / "stray.log").write_text("log", encoding="utf-8")

    dry = clean_test_tmp(target, dry_run=True)
    assert [p.name for p in dry] == ["page-memory-check-30665", "serving check 試験 42870", "stray.log"]
    assert d1.exists() and d2.exists()

    removed = clean_test_tmp(target, dry_run=False)
    assert [p.name for p in removed] == ["page-memory-check-30665", "serving check 試験 42870", "stray.log"]
    assert not target.exists()


def test_clean_test_tmp_missing_dir_is_noop(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    assert clean_test_tmp(missing) == []
    assert main(["--tmp-dir", str(missing)]) == 0


def test_clean_test_tmp_rejects_file_root(tmp_path: Path) -> None:
    f = tmp_path / "not-a-dir"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        clean_test_tmp(f)
