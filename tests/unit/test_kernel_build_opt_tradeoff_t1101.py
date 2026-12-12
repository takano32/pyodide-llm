import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels"))
import build as kernel_build


def test_benchmark_opt_levels_o3_vs_oz_tradeoff(tmp_path: Path) -> None:
    report_path = tmp_path / "opt-tradeoff.json"
    built_dir = ROOT / "src" / "runtime" / "built"
    report = kernel_build.benchmark_opt_levels(
        built_dir,
        levels=("-O3", "-Oz"),
        iterations=30,
        json_path=report_path,
    )
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["binary"] == "simdkernel_plain.wasm"
    levels = loaded["levels"]
    assert "-O3" in levels and "-Oz" in levels

    o3 = levels["-O3"]
    oz = levels["-Oz"]
    for entry in (o3, oz):
        assert entry["raw_bytes"] > 0
        assert entry["gzip_bytes"] > 0
        assert entry["code_bytes"] > 0
        assert entry["elapsed_ms"] > 0
        assert entry["ops_per_sec"] > 0

    # Numerical parity between -O3 and -Oz must be exact
    assert math.isclose(o3["checksum"], oz["checksum"], rel_tol=0.0, abs_tol=1e-5)
    assert report["iterations"] == 30


def test_optimize_wasm_rejects_invalid_opt_level(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.wasm"
    dummy.write_bytes(b"\x00asm\x01\x00\x00\x00")
    with pytest.raises(ValueError, match="Unsupported wasm-opt level"):
        kernel_build.optimize_wasm(dummy, "simd", opt_level="-O9")
