"""T2619: Audit tests for scripts/python_facts.py — CLI argument validation,
error handling, deterministic output, and idempotency."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import python_facts

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "python_facts.py"


def test_deterministic_and_idempotent_write_in_tmp_path(tmp_path: Path) -> None:
    out_base = tmp_path / "built"

    facts_dir_1 = python_facts.write(out_base)
    assert facts_dir_1 == out_base / "facts"
    assert facts_dir_1.is_dir()

    files_1 = sorted(p.name for p in facts_dir_1.glob("*.ts"))
    expected_names = sorted(f"{name}.ts" for name in python_facts.facts())
    assert files_1 == expected_names
    assert len(files_1) >= 12

    snapshot_1 = {p.name: p.read_bytes() for p in facts_dir_1.glob("*.ts")}
    mtimes_1 = {p.name: p.stat().st_mtime_ns for p in facts_dir_1.glob("*.ts")}

    # All generated files use LF line endings and export their PYTHON_<SECTION> constant.
    for fname, raw in snapshot_1.items():
        assert b"\r\n" not in raw
        section = fname[: -len(".ts")].upper()
        assert f"export const PYTHON_{section} = ".encode() in raw

    # Repeated write must be byte-identical and skip unnecessary file rewrites (mtime preserved).
    facts_dir_2 = python_facts.write(out_base)
    assert facts_dir_2 == facts_dir_1
    snapshot_2 = {p.name: p.read_bytes() for p in facts_dir_2.glob("*.ts")}
    mtimes_2 = {p.name: p.stat().st_mtime_ns for p in facts_dir_2.glob("*.ts")}
    assert snapshot_2 == snapshot_1
    assert mtimes_2 == mtimes_1

    # Fresh output passes --check with zero drift.
    assert python_facts.check(out_base) == []
    assert python_facts.main(["--check", str(out_base)]) == 0


def test_prunes_stale_modules_and_legacy_facts_ts(tmp_path: Path) -> None:
    out_base = tmp_path / "built"
    facts_dir = out_base / "facts"
    facts_dir.mkdir(parents=True)
    legacy = out_base / "facts.ts"
    legacy.write_text("// legacy\n", encoding="utf-8")
    stale = facts_dir / "obsolete_section.ts"
    stale.write_text("export const PYTHON_OBSOLETE = 1 as const;\n", encoding="utf-8")

    python_facts.write(out_base)
    assert not legacy.exists()
    assert not stale.exists()
    assert python_facts.check(out_base) == []


def test_check_detects_missing_stale_and_modified_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_base = tmp_path / "built"

    # Missing directory fails --check cleanly
    rc_missing = python_facts.main(["--check", str(out_base)])
    assert rc_missing == 1
    assert "facts directory not found" in capsys.readouterr().err

    python_facts.write(out_base)
    facts_dir = out_base / "facts"

    # Stale extra file fails --check
    stale = facts_dir / "extra_stale.ts"
    stale.write_text("// stale\n", encoding="utf-8")
    rc_stale = python_facts.main(["--check", str(out_base)])
    assert rc_stale == 1
    assert "stale fact file: extra_stale.ts" in capsys.readouterr().err
    stale.unlink()

    # Modified file fails --check
    target = facts_dir / "weights.ts"
    original_bytes = target.read_bytes()
    target.write_bytes(original_bytes + b"// drift\n")
    rc_drift = python_facts.main(["--check", str(out_base)])
    assert rc_drift == 1
    assert "out-of-sync fact file: weights.ts" in capsys.readouterr().err
    target.write_bytes(original_bytes)

    # Deleted expected file fails --check
    target.unlink()
    rc_deleted = python_facts.main(["--check", str(out_base)])
    assert rc_deleted == 1
    assert "missing fact file: weights.ts" in capsys.readouterr().err


def test_error_handling_for_invalid_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Base path is an existing file (not a directory)
    file_base = tmp_path / "not-a-dir"
    file_base.write_text("file", encoding="utf-8")
    rc_file_base = python_facts.main([str(file_base)])
    assert rc_file_base == 1
    assert "target path is not a directory" in capsys.readouterr().err

    # Base path is a directory, but base/facts is an existing file
    bad_facts_base = tmp_path / "bad-facts-base"
    bad_facts_base.mkdir()
    (bad_facts_base / "facts").write_text("file", encoding="utf-8")
    rc_bad_facts = python_facts.main([str(bad_facts_base)])
    assert rc_bad_facts == 1
    assert "facts path is not a directory" in capsys.readouterr().err

    # --audit on missing facts directory fails cleanly
    missing_audit = tmp_path / "missing-audit"
    rc_audit_missing = python_facts.main(["--audit", str(missing_audit)])
    assert rc_audit_missing == 1
    assert "facts directory not found" in capsys.readouterr().err


def test_cli_validation_and_subprocess_determinism(tmp_path: Path) -> None:
    # Unknown flag is rejected with exit code 2 (and does NOT create a `--bogus-flag/facts` dir)
    bad_flag = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--bogus-flag"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_flag.returncode == 2
    assert "unrecognized arguments" in bad_flag.stderr
    assert not (tmp_path / "--bogus-flag").exists()

    # Mutually exclusive flags --audit and --check are rejected
    mutex = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--audit", "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mutex.returncode == 2
    assert "not allowed with argument" in mutex.stderr

    # Extra positional arguments are rejected
    extra = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(tmp_path / "a"), str(tmp_path / "b")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert extra.returncode == 2
    assert "unrecognized arguments" in extra.stderr

    # Subprocess write to two separate tmp_path targets produces byte-identical trees
    dir_a = tmp_path / "run-a"
    dir_b = tmp_path / "run-b"
    run_a = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(dir_a)],
        capture_output=True,
        text=True,
        check=False,
    )
    run_b = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(dir_b)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_a.returncode == 0, run_a.stderr
    assert run_b.returncode == 0, run_b.stderr
    assert run_a.stdout.strip() == str(dir_a / "facts")
    assert run_b.stdout.strip() == str(dir_b / "facts")

    tree_a = {p.name: p.read_bytes() for p in sorted((dir_a / "facts").glob("*.ts"))}
    tree_b = {p.name: p.read_bytes() for p in sorted((dir_b / "facts").glob("*.ts"))}
    assert tree_a == tree_b
