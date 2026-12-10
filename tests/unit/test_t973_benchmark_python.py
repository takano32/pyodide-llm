"""T973 verification: 3-mode benchmark parity, CPU verification, and report formatting."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from engine.benchmark_check import (
    BENCHMARK_MODES,
    plan_benchmark_sections,
    verify_float16_roundtrip,
    verify_layer_output,
    verify_sampler_step,
    verify_ternary_packing,
)
from engine.benchmark_report import (
    aggregate_benchmark_runs,
    format_benchmark_markdown,
    quick_mode_budget_ok,
    summarize_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t973_1_cpu_verification_helpers() -> None:
    w = np.array([1.0, -2.0, 3.0, 0.5], dtype=np.float32)
    assert verify_layer_output(w + 1e-5, w, tolerance=1e-3)["ok"] is True
    assert verify_layer_output(w + 0.5, w, tolerance=1e-3)["ok"] is False

    tern = verify_ternary_packing([-1, 0, 1, 1, -1, 0])
    assert tern["ok"] is True and tern["packed_bytes"] == 2

    f16 = verify_float16_roundtrip(np.array([0.25, -1.5, 2.0, 0.125], dtype=np.float32))
    assert f16["ok"] is True

    logits = np.array([0.1, 4.0, 1.0, -0.5], dtype=np.float32)
    res = verify_sampler_step(logits, gpu_token=1, history=[0], temperature=0.0, topp=0.9, random_value=0.5)
    assert res["ok"] is True and res["exact"] is True


def test_t973_2_and_3_three_modes_report_and_static_manifest() -> None:
    for mode in BENCHMARK_MODES:
        secs = plan_benchmark_sections(mode, has_webgpu=True)
        assert "device" in secs
        assert len(secs) >= 2
    assert "gpu" not in plan_benchmark_sections("quick", has_webgpu=False)
    assert quick_mode_budget_ok(256.0) is True
    assert quick_mode_budget_ok(1024.0) is False

    stats = summarize_samples([10.0, 12.0, 11.0])
    assert stats["median"] == pytest.approx(11.0)

    agg = aggregate_benchmark_runs("quick", [{"section": "cpu", "name": "1t", "tok_s": 42.5, "ms": 23.5, "ok": True}])
    md = format_benchmark_markdown(agg)
    assert "# Benchmark Report (quick)" in md
    assert "| 1t | 42.50 | 23.50 | pass |" in md

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/build_benchmark_tables.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(proc.stdout)
    assert manifest["count"] == 22
    assert manifest["modes"] == ["quick", "everything", "gpu"]
