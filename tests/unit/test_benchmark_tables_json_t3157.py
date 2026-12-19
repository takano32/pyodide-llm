"""T3157.2.1: Verify Python-to-JSON codegen determinism, --check mode, and TS line reduction for benchmark tables."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from benchmark.tables_spec import (
    BENCHMARK_CONSTANTS,
    NAN_READINGS,
    ROUNDS_SPEC,
    SECTION_STATES,
    SECTION_TITLES,
    SECTIONS,
    TABLE_COPY,
    build_static_tables_spec,
    serialize_tables_spec,
)

from scripts import build_benchmark_tables as bbt

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "src/benchmark/tables"
GENERATED_SPEC_PATH = REPO_ROOT / "src/benchmark/generated/tables_spec.json"


def _run_cli(*args: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        rc = bbt.main(list(args))
    return rc, stdout.getvalue(), stderr.getvalue()


def test_tables_spec_json_is_deterministic_and_complete() -> None:
    first = bbt.render_static_tables_spec_json()
    second = bbt.render_static_tables_spec_json()
    assert first == second
    assert first.endswith("\n")
    assert first == f"{serialize_tables_spec(indent=2)}\n"

    parsed = json.loads(first)
    assert parsed == build_static_tables_spec()
    assert parsed["schema_version"] == 1
    assert parsed["sections"] == list(SECTIONS)
    assert parsed["titles"] == dict(SECTION_TITLES)
    assert parsed["states"] == {k: dict(v) for k, v in SECTION_STATES.items()}
    assert parsed["constants"]["repository"] == BENCHMARK_CONSTANTS["repository"]
    assert parsed["rounds"]["drift_line"] == ROUNDS_SPEC["drift_line"]
    assert len(parsed["nan"]["readings"]) == len(NAN_READINGS) == 42
    for key in TABLE_COPY:
        if key == "nan":
            assert "head" in parsed["nan"]
        else:
            assert key in parsed["copy"]


def test_cli_spec_and_check_mode_zero_drift_and_drift_detection(tmp_path: Path) -> None:
    # Repo-committed generated JSON must pass --check with 0 drift.
    assert GENERATED_SPEC_PATH.is_file()
    rc, out, err = _run_cli("--check")
    assert rc == 0
    assert err == ""
    assert "verified 0 drift" in out

    # Missing file fails cleanly in --check mode.
    tmp_spec = tmp_path / "tables_spec.json"
    rc_missing, out_missing, err_missing = _run_cli("--check", "--output", str(tmp_spec))
    assert rc_missing == 1
    assert out_missing == ""
    assert err_missing.startswith("error:")

    # --spec writes deterministic bytes, and --check passes on the output.
    rc_gen, out_gen, err_gen = _run_cli("--spec", "--output", str(tmp_spec))
    assert rc_gen == 0
    assert err_gen == ""
    assert "generated" in out_gen
    assert tmp_spec.read_bytes() == GENERATED_SPEC_PATH.read_bytes()

    rc_ok, _, err_ok = _run_cli("--check", "--output", str(tmp_spec))
    assert rc_ok == 0
    assert err_ok == ""

    # Mutating the file triggers a clean drift error in --check mode.
    tmp_spec.write_text('{"drifted": true}\n', encoding="utf-8")
    rc_drift, out_drift, err_drift = _run_cli("--check", "--output", str(tmp_spec))
    assert rc_drift == 1
    assert out_drift == ""
    assert "out of sync" in err_drift


def test_benchmark_tables_ts_line_reduction_and_json_consumption() -> None:
    ts_files = sorted(p for p in TABLES_DIR.glob("*.ts") if p.is_file())
    assert len(ts_files) == 24
    total_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ts_files)
    # Pre-T3157.2.1 baseline was 2,491 lines across 24 files; static JSON migration cuts >800 lines.
    assert total_lines < 1800, f"Expected <1800 lines in src/benchmark/tables/, got {total_lines}"

    consumers = [
        p.name
        for p in ts_files
        if "../generated/tables_spec.json" in p.read_text(encoding="utf-8")
    ]
    assert len(consumers) >= 15
    for expected in ("constants.ts", "sections.ts", "nan.ts", "rounds.ts", "cpu.ts", "gpu.ts", "layersteps.ts"):
        assert expected in consumers
