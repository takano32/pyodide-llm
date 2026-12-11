"""Unit tests for kernels/build.py per-binary WASM kernel budget enforcement (T1086)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILT_DIR = ROOT / "src" / "runtime" / "built"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("kernels_build", ROOT / "kernels" / "build.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_current_built_kernels_meet_all_budgets(tmp_path: Path) -> None:
    mod = _load_build_module()
    assert len(mod.KERNEL_BUDGETS) == 21
    report_path = tmp_path / "kernel-budget.json"
    summary = mod.check_budgets(BUILT_DIR, json_path=report_path)

    assert report_path.exists()
    assert summary["total_bytes"] <= mod.TOTAL_RAW_BUDGET
    assert summary["total_gzip_bytes"] <= mod.TOTAL_GZIP_BUDGET
    assert set(summary["families"].keys()) == {
        "simdkernel",
        "simdkernel_relaxed",
        "blockkernel",
        "blockkernel_relaxed",
        "ceilings",
    }
    assert len(summary["modules"]) == 21
    for name, info in summary["modules"].items():
        assert info["bytes"] <= info["budget"], f"{name} exceeded raw budget"
        assert info["gzip_bytes"] <= info["gzip_budget"], f"{name} exceeded gzip budget"
        assert info["code_bytes"] <= info["code_budget"], f"{name} exceeded code budget"


def test_extra_unbudgeted_binary_is_rejected(tmp_path: Path) -> None:
    mod = _load_build_module()
    for name in mod.KERNEL_BUDGETS:
        shutil.copy2(BUILT_DIR / name, tmp_path / name)
    (tmp_path / "unexpected_extra.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    with pytest.raises(SystemExit) as exc:
        mod.check_budgets(tmp_path)
    assert exc.value.code == 1


def test_baseline_regression_threshold(tmp_path: Path) -> None:
    mod = _load_build_module()
    baseline_path = tmp_path / "baseline.json"
    summary = mod.check_budgets(BUILT_DIR, json_path=baseline_path)

    # Identical binaries pass 0% regression check
    mod.check_budgets(BUILT_DIR, baseline_path=baseline_path, max_delta_pct=0.0)

    # Simulate a 20% smaller baseline for ceilings_plain.wasm so current size looks like +25% growth
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    data["modules"]["ceilings_plain.wasm"]["bytes"] = int(summary["modules"]["ceilings_plain.wasm"]["bytes"] * 0.8)
    baseline_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        mod.check_budgets(BUILT_DIR, baseline_path=baseline_path, max_delta_pct=10.0)
    assert exc.value.code == 1
