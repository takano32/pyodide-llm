# tests/unit/test_memfs_cleanup.py (T1699): Pyodide MEMFS temp directory cleanup tests.
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from engine.worker_rpc import WorkerRpcController
from engine.worker_state import (
    MEMFS_TEMP_PREFIXES,
    MEMFS_TEMP_SUFFIXES,
    LoadLifecycle,
    MemfsCleanupReport,
    cleanup_memfs_temp,
    memfs_temp_scope,
)


def _count_tree_files_and_bytes(root: Path) -> tuple[int, int]:
    files = 0
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            p = Path(dirpath) / fname
            files += 1
            if not p.is_symlink():
                total_bytes += p.stat().st_size
    return files, total_bytes


def test_cleanup_memfs_temp_normal_and_preserves_non_temp(tmp_path: Path) -> None:
    # Matching temp files (by prefix and by suffix)
    f1 = tmp_path / "pyodide-llm-scratch.bin"
    f1.write_bytes(b"a" * 128)
    f2 = tmp_path / "weights.q4.tmp"
    f2.write_bytes(b"b" * 256)
    f3 = tmp_path / "shard-001.part"
    f3.write_bytes(b"c" * 64)
    f4 = tmp_path / "ckpt.staging"
    f4.write_bytes(b"d" * 32)

    # Matching nested temp directory
    nested_dir = tmp_path / "convert-session-42"
    (nested_dir / "sub").mkdir(parents=True)
    (nested_dir / "a.bin").write_bytes(b"x" * 100)
    (nested_dir / "sub" / "b.bin").write_bytes(b"y" * 200)

    # Non-temporary files & directories that must NOT be touched
    keep_file = tmp_path / "simdkernel.so"
    keep_file.write_bytes(b"ELF" * 10)
    keep_dir = tmp_path / "models"
    keep_dir.mkdir()
    keep_model = keep_dir / "model.bin"
    keep_model.write_bytes(b"MODEL")

    report = cleanup_memfs_temp(tmp_path)
    assert isinstance(report, MemfsCleanupReport)
    assert report.removed_files == 6
    assert report.removed_dirs == 2
    assert report.total_removed == 8
    assert report.reclaimed_bytes == 128 + 256 + 64 + 32 + 100 + 200
    assert report.skipped == 2
    assert report.errors == ()

    # Temp entries are gone; non-temp entries remain intact
    for removed in (f1, f2, f3, f4, nested_dir):
        assert not removed.exists()
    assert keep_file.read_bytes() == b"ELF" * 10
    assert keep_model.read_bytes() == b"MODEL"

    # Second pass is an idempotent no-op
    second = cleanup_memfs_temp(tmp_path)
    assert second.removed_files == 0
    assert second.removed_dirs == 0
    assert second.reclaimed_bytes == 0
    assert second.skipped == 2
    assert second.errors == ()


def test_repeated_inference_cycles_zero_memfs_growth(tmp_path: Path) -> None:
    baseline_file = tmp_path / "simdkernel.so"
    baseline_file.write_bytes(b"K" * 64)
    baseline_files, baseline_bytes = _count_tree_files_and_bytes(tmp_path)

    lc = LoadLifecycle()
    epoch = lc.begin_load("qwen-tiny")
    assert lc.mark_ready(epoch) is True

    for i in range(40):
        assert lc.mark_generating(epoch) is True
        try:
            with memfs_temp_scope(tmp_path, prefix="infer-") as workdir:
                (workdir / f"prompt_{i}.bin").write_bytes(b"P" * 512)
                sub = workdir / "kv"
                sub.mkdir()
                (sub / "chunk.tmp").write_bytes(b"V" * 1024)
            # Also simulate an orphaned staging file left directly in tmp_path
            (tmp_path / f"pllm-orphan-{i}.tmp").write_bytes(b"O" * 256)
        finally:
            assert lc.finish_generating(epoch) is True
            report = cleanup_memfs_temp(tmp_path)
            assert report.errors == ()

        cur_files, cur_bytes = _count_tree_files_and_bytes(tmp_path)
        assert cur_files == baseline_files
        assert cur_bytes == baseline_bytes
        assert [p.name for p in tmp_path.iterdir()] == ["simdkernel.so"]


def test_error_and_abort_paths_clean_up_temp_files(tmp_path: Path) -> None:
    # 1. Exception inside memfs_temp_scope cleans up scratch dir and propagates error
    created_workdir: Path | None = None
    with pytest.raises(RuntimeError, match="inference aborted"):
        with memfs_temp_scope(tmp_path, prefix="infer-") as workdir:
            created_workdir = workdir
            (workdir / "partial.bin").write_bytes(b"Z" * 2048)
            raise RuntimeError("inference aborted")

    assert created_workdir is not None
    assert not created_workdir.exists()
    assert list(tmp_path.iterdir()) == []

    # 2. Already-deleted workdir inside scope does not raise on exit
    with memfs_temp_scope(tmp_path, prefix="convert-") as workdir:
        workdir.rmdir()
    assert list(tmp_path.iterdir()) == []

    # 3. WorkerRpcController failed generate + cleanup_memfs_temp restores state & clears leftovers
    ctrl = WorkerRpcController()
    load_res = ctrl.dispatch({"type": "load", "model": {"id": "demo-model"}})
    assert load_res["type"] == "status"
    assert ctrl.lifecycle.mark_ready(ctrl.lifecycle.epoch) is True

    def failing_generate(_msg: object, _epoch: int) -> dict[str, object]:
        (tmp_path / "infer-aborted.part").write_bytes(b"X" * 1024)
        raise RuntimeError("oom during decode")

    ctrl.register("generate", failing_generate)
    with pytest.raises(RuntimeError, match="oom during decode"):
        try:
            ctrl.dispatch({"type": "generate", "prompt": "hello"})
        finally:
            cleanup_report = cleanup_memfs_temp(tmp_path)
            assert cleanup_report.removed_files == 1
            assert cleanup_report.reclaimed_bytes == 1024

    assert ctrl.lifecycle.state == "ready"
    assert list(tmp_path.iterdir()) == []


def test_nonexistent_file_and_symlink_safety(tmp_path: Path) -> None:
    # Missing directory
    missing = tmp_path / "does-not-exist"
    assert cleanup_memfs_temp(missing) == MemfsCleanupReport()

    # Path is a regular file, not a directory
    reg_file = tmp_path / "not-a-dir.txt"
    reg_file.write_text("keep", encoding="utf-8")
    assert cleanup_memfs_temp(reg_file) == MemfsCleanupReport(skipped=1)
    assert reg_file.exists()

    # External target that must NEVER be touched through symlinks
    outside = tmp_path / "outside"
    outside.mkdir()
    precious = outside / "precious.txt"
    precious.write_text("do-not-delete", encoding="utf-8")

    # Symlinked tmp_dir itself is refused as a no-op
    linked_tmp = tmp_path / "linked-tmp"
    linked_tmp.symlink_to(outside)
    assert cleanup_memfs_temp(linked_tmp) == MemfsCleanupReport()
    assert precious.exists()

    # Matching symlink inside real tmp_dir is unlinked without touching outside target
    memfs_tmp = tmp_path / "memfs_tmp"
    memfs_tmp.mkdir()
    top_link = memfs_tmp / "tmp-escape-link"
    top_link.symlink_to(outside)

    # Nested symlink inside a matching temp directory also never traverses outside
    nested = memfs_tmp / "pyodide-llm-nested"
    nested.mkdir()
    nested_link = nested / "escape"
    nested_link.symlink_to(outside)
    (nested / "real.bin").write_bytes(b"1234")

    report = cleanup_memfs_temp(memfs_tmp)
    assert report.errors == ()
    assert report.removed_files == 3  # top_link, nested_link, real.bin
    assert report.removed_dirs == 1  # nested
    assert report.reclaimed_bytes == 4  # symlinks contribute 0 bytes
    assert not top_link.exists() and not top_link.is_symlink()
    assert not nested.exists()
    assert precious.read_text(encoding="utf-8") == "do-not-delete"


def test_readonly_and_oserror_resilience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Deterministic PermissionError on one file does not prevent cleaning others
    locked = tmp_path / "tmp-locked.tmp"
    locked.write_bytes(b"L" * 16)
    removable = tmp_path / "tmp-ok.tmp"
    removable.write_bytes(b"R" * 32)
    vanished = tmp_path / "tmp-vanished.tmp"
    vanished.write_bytes(b"V" * 16)

    real_unlink = os.unlink

    def flaky_unlink(path: os.PathLike[str] | str) -> None:
        name = Path(path).name
        if name == "tmp-locked.tmp":
            raise PermissionError(13, "Read-only file system", str(path))
        if name == "tmp-vanished.tmp":
            real_unlink(path)
            raise FileNotFoundError(2, "No such file or directory", str(path))
        real_unlink(path)

    monkeypatch.setattr(os, "unlink", flaky_unlink)
    report = cleanup_memfs_temp(tmp_path)
    assert report.removed_files == 1
    assert report.reclaimed_bytes == 32
    assert report.skipped == 1
    assert len(report.errors) == 1
    assert "tmp-locked.tmp" in report.errors[0]
    assert not removable.exists()
    assert locked.exists()

    # Unreadable tmp_dir returns structured error instead of raising
    def failing_scandir(_path: os.PathLike[str] | str) -> object:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "scandir", failing_scandir)
    err_report = cleanup_memfs_temp(tmp_path)
    assert err_report.removed_files == 0
    assert err_report.skipped == 1
    assert len(err_report.errors) == 1


def test_readonly_directory_chmod_when_non_root(tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod read-only test is bypassed when running as root")

    ro_dir = tmp_path / "infer-readonly"
    ro_dir.mkdir()
    inner = ro_dir / "file.bin"
    inner.write_bytes(b"hello")
    other = tmp_path / "infer-clean.tmp"
    other.write_bytes(b"world")

    os.chmod(ro_dir, 0o500)
    try:
        report = cleanup_memfs_temp(tmp_path)
        assert not other.exists()
        assert report.removed_files >= 1
        assert len(report.errors) >= 1
    finally:
        os.chmod(ro_dir, 0o700)


def test_age_threshold_filtering(tmp_path: Path) -> None:
    old_file = tmp_path / "tmp-old.tmp"
    old_file.write_bytes(b"OLD")
    new_file = tmp_path / "tmp-new.tmp"
    new_file.write_bytes(b"NEW")

    os.utime(old_file, (1_000.0, 1_000.0))
    os.utime(new_file, (1_090.0, 1_090.0))

    report = cleanup_memfs_temp(tmp_path, min_age_seconds=60.0, now=1_100.0)
    assert report.removed_files == 1
    assert report.reclaimed_bytes == 3
    assert report.skipped == 1
    assert not old_file.exists()
    assert new_file.exists()


def test_cleanup_validation_guards(tmp_path: Path) -> None:
    assert MEMFS_TEMP_PREFIXES
    assert MEMFS_TEMP_SUFFIXES

    # Refuse root directory
    with pytest.raises(ValueError, match="filesystem root"):
        cleanup_memfs_temp("/")
    with pytest.raises(ValueError, match="filesystem root"):
        with memfs_temp_scope("/"):
            pass

    # Invalid tmp_dir values
    for bad_dir in ("", "   ", "bad\x00dir", b"/tmp", 123, None):
        with pytest.raises(ValueError, match="tmp_dir"):
            cleanup_memfs_temp(bad_dir)  # type: ignore[arg-type]

    # Invalid prefixes / suffixes
    for bad_affixes in ("tmp", b"tmp", [""], ["a/b"], ["a\\b"], [".."], ["."], ["a\x00b"], [123]):
        with pytest.raises(ValueError, match="prefixes"):
            cleanup_memfs_temp(tmp_path, prefixes=bad_affixes)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="suffixes"):
            cleanup_memfs_temp(tmp_path, suffixes=bad_affixes)  # type: ignore[arg-type]

    # Empty prefixes & suffixes is a safe no-op
    f = tmp_path / "tmp-keep.tmp"
    f.write_bytes(b"123")
    assert cleanup_memfs_temp(tmp_path, prefixes=(), suffixes=()) == MemfsCleanupReport()
    assert f.exists()

    # Invalid min_age_seconds / now
    for bad_num in (-1.0, math.nan, math.inf, -math.inf, True, "5"):
        with pytest.raises(ValueError, match="min_age_seconds"):
            cleanup_memfs_temp(tmp_path, min_age_seconds=bad_num)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="now"):
            cleanup_memfs_temp(tmp_path, now=bad_num)  # type: ignore[arg-type]

    # Invalid prefix in memfs_temp_scope
    for bad_prefix in ("", "../escape", "a/b", "a\x00b"):
        with pytest.raises(ValueError, match="prefix"):
            with memfs_temp_scope(tmp_path, prefix=bad_prefix):
                pass
