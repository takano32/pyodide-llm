"""Unit tests for parallel WASM kernel build support (--jobs / ThreadPoolExecutor) in kernels/build.py (T1996)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_PY = ROOT / "kernels" / "build.py"

_SPEC = importlib.util.spec_from_file_location("kernels_build_parallel_mod", BUILD_PY)
assert _SPEC is not None and _SPEC.loader is not None
build_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = build_mod
_SPEC.loader.exec_module(build_mod)

# Minimal valid WebAssembly binary (magic + version 1, zero sections)
MINIMAL_WASM = b"\x00asm\x01\x00\x00\x00"


def test_build_targets_cover_all_21_budgeted_binaries_with_unique_stems() -> None:
    targets = build_mod.build_targets()
    out_names = [t.out_name for t in targets]
    assert len(targets) == 21
    assert set(out_names) == set(build_mod.KERNEL_BUDGETS.keys())
    # Unique stems ensure .tmp.wasm / .opt.wasm temp paths never collide under parallel builds
    stems = [Path(name).stem for name in out_names]
    assert len(set(stems)) == len(targets)


def test_resolve_jobs_defaults_auto_bounds_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_mod.resolve_jobs(None) == 1
    assert build_mod.resolve_jobs(1) == 1
    assert build_mod.resolve_jobs(4) == 4
    assert build_mod.resolve_jobs(999) == 21

    monkeypatch.setattr(build_mod.os, "cpu_count", lambda: 8)
    assert build_mod.resolve_jobs(0) == 8

    monkeypatch.setattr(build_mod.os, "cpu_count", lambda: 64)
    assert build_mod.resolve_jobs(0) == 21

    monkeypatch.setattr(build_mod.os, "cpu_count", lambda: None)
    assert build_mod.resolve_jobs(0) == 1

    for bad in (-1, -10, True, False):
        with pytest.raises(ValueError, match="--jobs"):
            build_mod.resolve_jobs(bad)  # type: ignore[arg-type]


def test_build_all_parallel_matches_sequential_order_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seq_dir = tmp_path / "seq"
    par_dir = tmp_path / "par"

    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_run(cmd: list[str], check: bool = True, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal active, max_active
        assert check is True
        out_idx = cmd.index("-o") + 1
        out_file = Path(cmd[out_idx])
        with lock:
            active += 1
            if active > max_active:
                max_active = active
        try:
            # Stagger completion inversely by filename length to force out-of-order finishing
            time.sleep(0.005 + (len(out_file.name) % 4) * 0.004)
            out_file.write_bytes(MINIMAL_WASM)
        finally:
            with lock:
                active -= 1
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(build_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(build_mod, "find_wasm_opt", lambda: None)

    seq_paths = build_mod.build_all(seq_dir, use_wasm_opt=False, jobs=1)
    seq_lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip()]

    max_active = 0
    par_paths = build_mod.build_all(par_dir, use_wasm_opt=False, jobs=4)
    par_lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip()]

    expected_names = [t.out_name for t in build_mod.build_targets()]
    assert [p.name for p in seq_paths] == expected_names
    assert [p.name for p in par_paths] == expected_names
    assert max_active >= 2

    # Deterministic stdout ordering matches canonical target order
    assert [Path(line.split()[0]).name for line in seq_lines] == expected_names
    assert [Path(line.split()[0]).name for line in par_lines] == expected_names

    # Byte-for-byte identical outputs (including dylink.0 custom section on simdkernel.so)
    for name in expected_names:
        seq_bytes = (seq_dir / name).read_bytes()
        par_bytes = (par_dir / name).read_bytes()
        assert par_bytes == seq_bytes
        if name.endswith(".so"):
            sections = build_mod.parse_sections(par_bytes)
            assert sections[0][1] == "custom:dylink.0"


def test_build_all_parallel_propagates_subprocess_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_run(cmd: list[str], check: bool = True, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_file = Path(cmd[cmd.index("-o") + 1])
        if out_file.name == "blockkernel_shared64.wasm":
            raise subprocess.CalledProcessError(returncode=2, cmd=cmd)
        out_file.write_bytes(MINIMAL_WASM)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(build_mod.subprocess, "run", failing_run)
    monkeypatch.setattr(build_mod, "find_wasm_opt", lambda: None)

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        build_mod.build_all(tmp_path / "fail_out", use_wasm_opt=False, jobs=4)
    assert exc_info.value.returncode == 2


def test_main_cli_jobs_flag_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, Any] = {}

    def fake_build_all(out: Path, *, use_wasm_opt: bool = True, opt_level: str = "-O3", jobs: int = 1) -> list[Path]:
        recorded["out"] = out
        recorded["use_wasm_opt"] = use_wasm_opt
        recorded["opt_level"] = opt_level
        recorded["jobs"] = jobs
        return []

    def fake_check_budgets(out_dir: Path, **kwargs: Any) -> dict[str, object]:
        recorded["checked_dir"] = out_dir
        return {}

    monkeypatch.setattr(build_mod, "build_all", fake_build_all)
    monkeypatch.setattr(build_mod, "check_budgets", fake_check_budgets)

    build_mod.main([str(tmp_path), "--jobs", "4", "--no-wasm-opt"])
    assert recorded == {
        "out": tmp_path,
        "use_wasm_opt": False,
        "opt_level": "-O3",
        "jobs": 4,
        "checked_dir": tmp_path,
    }

    build_mod.main([str(tmp_path), "-j", "0"])
    assert recorded["jobs"] == 0
    assert recorded["use_wasm_opt"] is True

    with pytest.raises(SystemExit) as exc_info:
        build_mod.main([str(tmp_path), "--jobs", "-2"])
    assert exc_info.value.code == 2
