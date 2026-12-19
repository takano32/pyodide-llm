"""T2618: Audit tests for scripts/python_archive.py — CLI validation, error handling,
deterministic ZIP output (fixed timestamps/modes/order), and idempotency."""
from __future__ import annotations

import contextlib
import io
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import python_archive


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = python_archive.cli(list(args))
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


def _make_sample_sources(base: Path) -> Path:
    src = base / "python"
    (src / "engine").mkdir(parents=True)
    (src / "convert").mkdir(parents=True)
    (src / "engine" / "__pycache__").mkdir(parents=True)

    (src / "llm.py").write_text('"""entry"""\nVALUE = 1\n', encoding="utf-8")
    (src / "engine" / "b_mod.py").write_text("B = 2\n", encoding="utf-8")
    (src / "engine" / "a_mod.py").write_text("A = 1\n", encoding="utf-8")
    (src / "engine" / "__pycache__" / "a_mod.cpython-311.py").write_text(
        "# ignored cache\n", encoding="utf-8"
    )
    (src / "llama2_convert.py").write_text("CONVERT = True\n", encoding="utf-8")
    (src / "convert" / "z_step.py").write_text("Z = 9\n", encoding="utf-8")
    (src / "convert" / "a_step.py").write_text("A = 0\n", encoding="utf-8")
    return src


def test_deterministic_zip_bytes_fixed_metadata_and_sorted_order(tmp_path: Path) -> None:
    src_a = _make_sample_sources(tmp_path / "a")
    src_b = _make_sample_sources(tmp_path / "b")

    # Mutate mtimes and file permissions on src_b; output bytes must stay identical
    os.utime(src_b / "llm.py", (1_600_000_000, 1_600_000_000))
    os.utime(src_b / "engine" / "a_mod.py", (1_700_000_000, 1_700_000_000))
    os.chmod(src_b / "llm.py", 0o755)

    eng_a = python_archive.archive(src_a, "llm.py", "engine")
    eng_b = python_archive.archive(src_b, "llm.py", "engine")
    assert eng_a == eng_b

    conv_a = python_archive.archive(src_a, "llama2_convert.py", "convert")
    conv_b = python_archive.archive(src_b, "llama2_convert.py", "convert")
    assert conv_a == conv_b

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    eng_zip = out_dir / "engine.zip"
    eng_zip.write_bytes(eng_a)

    with zipfile.ZipFile(eng_zip, "r") as zf:
        infos = zf.infolist()
        assert [info.filename for info in infos] == [
            "engine/a_mod.py",
            "engine/b_mod.py",
            "llm.py",
        ]
        for info in infos:
            assert info.date_time == python_archive.DATE
            assert info.create_system == 3
            assert info.external_attr == (0o100644 << 16)
            assert info.compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("llm.py") == b"VALUE = 1\n"


def test_main_and_feature_archives_are_idempotent_in_tmp_path(tmp_path: Path) -> None:
    src = _make_sample_sources(tmp_path / "src")
    out_dir = tmp_path / "built"

    proc1 = _run_cli(str(src), str(out_dir))
    assert proc1.returncode == 0, proc1.stderr
    eng_path = out_dir / "engine.zip"
    conv_path = out_dir / "converter.zip"
    assert eng_path.is_file()
    assert conv_path.is_file()

    eng_bytes_1 = eng_path.read_bytes()
    conv_bytes_1 = conv_path.read_bytes()
    eng_mtime_1 = eng_path.stat().st_mtime_ns
    conv_mtime_1 = conv_path.stat().st_mtime_ns

    # Second run must keep byte-identical archives and skip redundant rewrites
    proc2 = _run_cli(str(src), str(out_dir))
    assert proc2.returncode == 0, proc2.stderr
    assert eng_path.read_bytes() == eng_bytes_1
    assert conv_path.read_bytes() == conv_bytes_1
    assert eng_path.stat().st_mtime_ns == eng_mtime_1
    assert conv_path.stat().st_mtime_ns == conv_mtime_1

    # 5-way feature archive build is also deterministic and idempotent
    feat_out = tmp_path / "features"
    first_feats = python_archive.build_feature_archives(src, feat_out)
    core_mtime = (feat_out / "core.zip").stat().st_mtime_ns
    second_feats = python_archive.build_feature_archives(src, feat_out)
    assert first_feats == second_feats
    assert (feat_out / "core.zip").stat().st_mtime_ns == core_mtime


def test_cli_help_and_audit_mode_on_sample_and_real_sources(tmp_path: Path) -> None:
    help_proc = _run_cli("--help")
    assert help_proc.returncode == 0
    assert "python_archive.py" in help_proc.stdout

    src = _make_sample_sources(tmp_path / "src")
    audit_ok = _run_cli("--audit", str(src))
    assert audit_ok.returncode == 0, audit_ok.stderr
    assert "[main] engine.zip:" in audit_ok.stdout
    assert "[features] core.zip:" in audit_ok.stdout

    # Introducing a forbidden test file must fail --audit cleanly with exit 1
    (src / "engine" / "test_leak.py").write_text("assert True\n", encoding="utf-8")
    audit_fail = _run_cli("--audit", str(src))
    assert audit_fail.returncode == 1
    assert "forbidden files" in audit_fail.stderr


def test_cli_validation_and_error_handling_without_dirtying_disk(tmp_path: Path) -> None:
    # Unknown option
    unknown = _run_cli("--unknown-flag")
    assert unknown.returncode == 2
    assert "unknown option" in unknown.stderr

    # Too many positional arguments
    too_many = _run_cli("a", "b", "c")
    assert too_many.returncode == 2
    assert "at most 2 positional arguments" in too_many.stderr

    # Too many --audit arguments
    bad_audit_args = _run_cli("--audit", "a", "b")
    assert bad_audit_args.returncode == 2
    assert "--audit accepts at most one" in bad_audit_args.stderr

    # Missing source directory must fail cleanly and NOT create output directory
    missing_src = tmp_path / "missing-src"
    untouched_out = tmp_path / "should-not-be-created"
    missing_proc = _run_cli(str(missing_src), str(untouched_out))
    assert missing_proc.returncode == 1
    assert "Source directory does not exist" in missing_proc.stderr
    assert not untouched_out.exists()

    # Output path is an existing file -> clean error
    src = _make_sample_sources(tmp_path / "valid-src")
    file_out = tmp_path / "not-a-dir"
    file_out.write_text("occupied", encoding="utf-8")
    bad_out = _run_cli(str(src), str(file_out))
    assert bad_out.returncode == 1
    assert "Output path is not a directory" in bad_out.stderr

    # Missing window module raises clean FileNotFoundError
    incomplete = tmp_path / "incomplete"
    (incomplete / "engine").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Entry module does not exist"):
        python_archive.names(incomplete, "llm.py", "engine")
