"""T2606: Unit tests for `scripts/build_wgsl.py` — CLI argument validation,
error handling, deterministic rendering, idempotent writes, and bundle checks.
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_wgsl


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = build_wgsl.main(list(args))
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


def test_cli_rejects_unknown_flags_and_positional_args() -> None:
    proc_flag = _run_cli("--unknown-flag")
    assert proc_flag.returncode == 2
    assert "unrecognized arguments" in proc_flag.stderr

    proc_pos = _run_cli("unexpected_positional")
    assert proc_pos.returncode == 2
    assert "unrecognized arguments" in proc_pos.stderr


def test_cli_help_exits_zero() -> None:
    proc = _run_cli("--help")
    assert proc.returncode == 0
    assert "--check" in proc.stdout
    assert "--sizes" in proc.stdout
    assert "--wgsl-dir" in proc.stdout
    assert "--output" in proc.stdout


def test_cli_missing_wgsl_dir_exits_cleanly_without_traceback(tmp_path: Path) -> None:
    missing_dir = tmp_path / "no-such-wgsl"
    out_bundle = tmp_path / "wgsl-bundle.ts"

    proc = _run_cli("--wgsl-dir", str(missing_dir), "--output", str(out_bundle))
    assert proc.returncode != 0
    assert "does not exist" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not out_bundle.exists()


def test_deterministic_sorted_bundle_generation_and_idempotency(tmp_path: Path) -> None:
    wgsl_dir = tmp_path / "wgsl"
    wgsl_dir.mkdir()
    # Write out of alphabetical order with trailing whitespace and an ignored non-.wgsl file.
    (wgsl_dir / "zeta.wgsl").write_text("fn zeta() -> u32 { return 2u; }   \n\n", encoding="utf-8")
    (wgsl_dir / "alpha.wgsl").write_text("fn alpha() -> u32 { return 1u; }\n", encoding="utf-8")
    (wgsl_dir / "notes.txt").write_text("should be ignored\n", encoding="utf-8")

    out_bundle = tmp_path / "nested" / "wgsl-bundle.ts"

    # First run creates parent dir and writes sorted bundle.
    mods1, bytes1 = build_wgsl.build_wgsl_bundle(
        check_only=False,
        wgsl_dir=wgsl_dir,
        bundle_path=out_bundle,
    )
    assert mods1 == ["alpha", "zeta"]
    assert out_bundle.is_file()
    first_content = out_bundle.read_text(encoding="utf-8")
    assert bytes1 == len(first_content.encode("utf-8"))
    assert "notes" not in first_content
    assert first_content.index('"alpha"') < first_content.index('"zeta"')
    assert 'return 2u; }",' in first_content
    assert first_content.endswith("export { WGSL_MODULES };\n")

    # Backdate mtime to prove a second identical run is a true no-op (idempotent).
    old_mtime = 1_700_000_000.0
    os.utime(out_bundle, (old_mtime, old_mtime))

    mods2, bytes2 = build_wgsl.build_wgsl_bundle(
        check_only=False,
        wgsl_dir=wgsl_dir,
        bundle_path=out_bundle,
    )
    assert mods2 == mods1
    assert bytes2 == bytes1
    assert out_bundle.read_text(encoding="utf-8") == first_content
    assert out_bundle.stat().st_mtime == pytest.approx(old_mtime)


def test_cli_end_to_end_generate_check_sizes_and_drift_detection(tmp_path: Path) -> None:
    wgsl_dir = tmp_path / "wgsl"
    wgsl_dir.mkdir()
    (wgsl_dir / "a_mod.wgsl").write_text("const A: u32 = 1u;\n", encoding="utf-8")
    (wgsl_dir / "b_mod.wgsl").write_text("const B: u32 = 2222u;\n", encoding="utf-8")
    out_bundle = tmp_path / "wgsl-bundle.ts"

    # --check before generation fails cleanly with out-of-sync message.
    proc_missing = _run_cli("--check", "--wgsl-dir", str(wgsl_dir), "--output", str(out_bundle))
    assert proc_missing.returncode != 0
    assert "out of sync" in proc_missing.stderr

    # Generate bundle via CLI.
    proc_gen = _run_cli("--wgsl-dir", str(wgsl_dir), "--output", str(out_bundle))
    assert proc_gen.returncode == 0
    assert "2 .wgsl modules bundled" in proc_gen.stdout

    # --check --sizes passes with 0 drift and prints per-module sizes.
    proc_check = _run_cli("--check", "--sizes", "--wgsl-dir", str(wgsl_dir), "--output", str(out_bundle))
    assert proc_check.returncode == 0
    assert "verified 0 drift" in proc_check.stdout
    assert "b_mod:" in proc_check.stdout
    assert "a_mod:" in proc_check.stdout
    assert "source_total=" in proc_check.stdout
    assert "bundle_total=" in proc_check.stdout

    # Mutating a source triggers drift detection on --check.
    (wgsl_dir / "a_mod.wgsl").write_text("const A: u32 = 999u;\n", encoding="utf-8")
    proc_drift = _run_cli("--check", "--wgsl-dir", str(wgsl_dir), "--output", str(out_bundle))
    assert proc_drift.returncode != 0
    assert "out of sync" in proc_drift.stderr


def test_empty_wgsl_dir_produces_valid_empty_bundle(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_wgsl"
    empty_dir.mkdir()
    out_bundle = tmp_path / "wgsl-bundle.ts"

    mods, nbytes = build_wgsl.build_wgsl_bundle(
        check_only=False,
        wgsl_dir=empty_dir,
        bundle_path=out_bundle,
    )
    assert mods == []
    assert nbytes > 0
    content = out_bundle.read_text(encoding="utf-8")
    assert "const WGSL_MODULES = {\n} as const;" in content

    fresh = build_wgsl.check_wgsl_bundle_freshness(empty_dir, out_bundle)
    assert fresh.ok is True
    assert fresh.is_fresh is True
    assert fresh.within_budget is True
    assert fresh.report.module_count == 0


def test_check_freshness_validates_budget_and_compose_deduplicates() -> None:
    with pytest.raises(ValueError, match="non-negative int"):
        build_wgsl.check_wgsl_bundle_freshness(max_total_bytes=-1)
    with pytest.raises(ValueError, match="non-negative int"):
        build_wgsl.check_wgsl_bundle_freshness(max_total_bytes=True)

    modules = {"m1": "const M1: u32 = 1u;", "m2": "const M2: u32 = 2u;"}
    body = "// #import m1\n// #import m2\n// #import m1\n// #import missing\nfn main() {}"
    composed = build_wgsl.compose_wgsl(modules, ["m1"], body)
    assert composed.count("const M1: u32 = 1u;") == 1
    assert composed.count("const M2: u32 = 2u;") == 1
    assert "// #import missing" in composed
    assert "fn main() {}" in composed


def test_repo_wgsl_bundle_is_fresh_via_cli() -> None:
    proc = _run_cli("--check")
    assert proc.returncode == 0
    assert "verified 0 drift" in proc.stdout
