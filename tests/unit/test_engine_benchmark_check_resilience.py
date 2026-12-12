"""tests/unit/test_engine_benchmark_check_resilience.py (T1605): Resilience, boundary & memory guard tests for engine.benchmark_check."""

from __future__ import annotations

import math
from typing import Any

import engine.benchmark_check as bc
import numpy as np
import pytest
from engine.benchmark_check import (
    BENCHMARK_MODES,
    MAX_TERNARY_TRITS,
    MAX_VERIFY_ELEMENTS,
    max_relative_error,
    plan_benchmark_sections,
    verify_float16_roundtrip,
    verify_layer_output,
    verify_sampler_step,
    verify_ternary_packing,
)


def test_max_relative_error_boundaries_and_non_finite() -> None:
    assert max_relative_error(np.array([]), np.array([])) == 0.0
    assert max_relative_error(np.zeros(4), np.zeros(4)) == 0.0
    assert max_relative_error(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
    assert max_relative_error(np.array([1.0, math.nan]), np.array([1.0, 2.0])) == math.inf
    assert max_relative_error(np.array([1.0, 2.0]), np.array([1.0, math.inf])) == math.inf

    with pytest.raises(ValueError, match="Shape mismatch"):
        max_relative_error(np.zeros(3), np.zeros(4))

    for bad_floor in (0.0, -1e-6, float("nan"), float("inf"), True, "1e-30"):
        with pytest.raises(ValueError, match="floor"):
            max_relative_error(np.zeros(2), np.zeros(2), floor=bad_floor)  # type: ignore[arg-type]

    for bad_arr in (None, "abc", b"123", ["not-a-number"]):
        with pytest.raises(ValueError):
            max_relative_error(bad_arr, np.zeros(1))  # type: ignore[arg-type]


def test_max_relative_error_memory_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MAX_VERIFY_ELEMENTS > 0
    monkeypatch.setattr(bc, "MAX_VERIFY_ELEMENTS", 8)
    assert max_relative_error(np.zeros(8), np.zeros(8)) == 0.0
    with pytest.raises(ValueError, match="maximum supported element count"):
        max_relative_error(np.zeros(9), np.zeros(9))


def test_verify_layer_output_valid_and_invalid_tolerance() -> None:
    res = verify_layer_output(np.array([1.0, 2.0]), np.array([1.0005, 2.0]), tolerance=1e-3)
    assert res["ok"] is True
    assert res["tolerance"] == 1e-3

    bad_res = verify_layer_output(np.array([1.0, math.nan]), np.array([1.0, 2.0]), tolerance=1e-3)
    assert bad_res["ok"] is False
    assert bad_res["rel_error"] == math.inf

    for bad_tol in (-0.1, float("nan"), float("inf"), True, "0.01"):
        with pytest.raises(ValueError, match="tolerance"):
            verify_layer_output(np.zeros(2), np.zeros(2), tolerance=bad_tol)  # type: ignore[arg-type]


def test_verify_ternary_packing_boundaries_and_malformed_inputs() -> None:
    assert verify_ternary_packing([]) == {"ok": True, "packed_bytes": 0, "count": 0}
    assert verify_ternary_packing([-1, 0, 1]) == {"ok": True, "packed_bytes": 1, "count": 3}
    assert verify_ternary_packing([1, -1, 0, 1, -1]) == {"ok": True, "packed_bytes": 2, "count": 5}
    assert verify_ternary_packing(np.array([-1, 0, 1, 0], dtype=np.int8)) == {"ok": True, "packed_bytes": 1, "count": 4}

    for bad_input in (None, "101", b"\x01\x00", 123):
        with pytest.raises(ValueError, match="trits"):
            verify_ternary_packing(bad_input)  # type: ignore[arg-type]

    for bad_seq in ([True], [False], [2], [-2], [0.5], ["1"]):
        with pytest.raises(ValueError):
            verify_ternary_packing(bad_seq)  # type: ignore[arg-type]


def test_verify_ternary_packing_memory_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MAX_TERNARY_TRITS > 0
    monkeypatch.setattr(bc, "MAX_TERNARY_TRITS", 8)
    assert verify_ternary_packing([0] * 8)["ok"] is True
    with pytest.raises(ValueError, match="maximum supported count"):
        verify_ternary_packing([0] * 9)


def test_verify_float16_roundtrip_boundaries_and_overflow() -> None:
    assert verify_float16_roundtrip(np.array([], dtype=np.float32)) == {"ok": True, "rel_error": 0.0}
    ok_res = verify_float16_roundtrip(np.array([0.0, 1.0, -2.5, 100.0], dtype=np.float32), tolerance=1e-3)
    assert ok_res["ok"] is True

    # Values above float16 max (65504) overflow to inf -> rel_error=inf, ok=False
    ovf_res = verify_float16_roundtrip(np.array([1e5], dtype=np.float32), tolerance=1e-3)
    assert ovf_res["ok"] is False
    assert ovf_res["rel_error"] == math.inf

    for bad_tol in (-1e-3, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="tolerance"):
            verify_float16_roundtrip(np.array([1.0], dtype=np.float32), tolerance=bad_tol)  # type: ignore[arg-type]


def test_verify_sampler_step_valid_and_edge_band() -> None:
    logits = np.array([1.0, 5.0, 2.0, 0.5], dtype=np.float32)
    greedy_ok = verify_sampler_step(logits, gpu_token=1, history=[], temperature=0.0, topp=1.0, random_value=0.0)
    assert greedy_ok == {"ok": True, "exact": True, "expected": 1, "got": 1}

    greedy_bad = verify_sampler_step(logits, gpu_token=2, history=[], temperature=0.0, topp=1.0, random_value=0.0)
    assert greedy_bad == {"ok": False, "exact": False, "expected": 1, "got": 2}

    stochastic = verify_sampler_step(
        logits, gpu_token=1, history=[0], temperature=1.0, topp=0.9, random_value=0.1, penalty=1.2, presence=0.1
    )
    assert stochastic["ok"] is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"logits": np.array([], dtype=np.float32)}, "empty"),
        ({"logits": np.array([1.0, float("nan")], dtype=np.float32)}, "finite"),
        ({"logits": np.array([1.0, float("inf")], dtype=np.float32)}, "finite"),
        ({"gpu_token": -1}, "out of range"),
        ({"gpu_token": 4}, "out of range"),
        ({"gpu_token": True}, "integer"),
        ({"history": "01"}, "history"),
        ({"history": [True]}, "history token"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"topp": 0.0}, "topp"),
        ({"topp": 1.5}, "topp"),
        ({"topp": float("nan")}, "topp"),
        ({"random_value": -0.01}, "random_value"),
        ({"random_value": 1.01}, "random_value"),
        ({"random_value": float("nan")}, "random_value"),
        ({"penalty": 0.0}, "penalty"),
        ({"penalty": -1.0}, "penalty"),
        ({"penalty": float("inf")}, "penalty"),
        ({"presence": float("nan")}, "presence"),
        ({"edge": -1e-4}, "edge"),
        ({"edge": float("inf")}, "edge"),
    ],
)
def test_verify_sampler_step_rejects_malformed_parameters(kwargs: dict[str, Any], match: str) -> None:
    params: dict[str, Any] = {
        "logits": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        "gpu_token": 3,
        "history": [0],
        "temperature": 0.7,
        "topp": 0.9,
        "random_value": 0.5,
        "penalty": 1.0,
        "presence": 0.0,
        "edge": 1e-4,
    }
    params.update(kwargs)
    logits = params.pop("logits")
    with pytest.raises(ValueError, match=match):
        verify_sampler_step(logits, **params)


def test_plan_benchmark_sections_all_modes_and_guards() -> None:
    assert BENCHMARK_MODES == ("quick", "everything", "gpu")
    assert plan_benchmark_sections("quick", has_webgpu=False) == ["device", "cpu"]
    assert plan_benchmark_sections("quick", has_webgpu=True) == ["device", "cpu", "gpu"]
    assert plan_benchmark_sections("gpu", has_webgpu=False) == ["device"]
    assert plan_benchmark_sections("gpu", has_webgpu=True) == ["device", "gpu", "gpu-check"]
    assert "gpu" not in plan_benchmark_sections("everything", has_webgpu=False)
    assert "gpu-check" in plan_benchmark_sections("everything", has_webgpu=True)

    for bad_mode in ("", "fast", None, 123):
        with pytest.raises(ValueError, match="Unknown benchmark mode"):
            plan_benchmark_sections(bad_mode, has_webgpu=True)  # type: ignore[arg-type]

    for bad_flag in (1, 0, "true", None):
        with pytest.raises(ValueError, match="has_webgpu"):
            plan_benchmark_sections("quick", has_webgpu=bad_flag)  # type: ignore[arg-type]
