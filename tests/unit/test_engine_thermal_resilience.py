"""Unit tests for T1676: engine.thermal strict typing, boundary guards, and malformed-input resilience."""

from __future__ import annotations

import math

import pytest
from engine.thermal import (
    MAX_BATCH_CAP,
    MAX_SUSTAIN_STEPS,
    MAX_THREADS_CAP,
    MAX_TPS,
    MAX_WINDOW,
    MIN_TPS,
    ThermalController,
    ThermalDecision,
)


def test_init_rejects_booleans_out_of_bounds_and_memory_caps() -> None:
    for kwargs in (
        {"initial_threads": 0},
        {"initial_threads": True},
        {"initial_threads": MAX_THREADS_CAP + 1},
        {"min_threads": 0},
        {"min_threads": True},
        {"initial_threads": 2, "min_threads": 4},
        {"initial_batch": 0},
        {"initial_batch": True},
        {"initial_batch": MAX_BATCH_CAP + 1},
        {"min_batch": 0},
        {"initial_batch": 8, "min_batch": 16},
        {"throttle_ratio": 0.0},
        {"throttle_ratio": -0.2},
        {"throttle_ratio": float("nan")},
        {"throttle_ratio": True},
        {"recover_ratio": True},
        {"recover_ratio": float("inf")},
        {"recover_ratio": 1.1},
        {"throttle_ratio": 0.8, "recover_ratio": 0.8},
        {"window": 0},
        {"window": True},
        {"window": MAX_WINDOW + 1},
        {"baseline_window": 0},
        {"baseline_window": MAX_WINDOW + 1},
        {"sustain_steps": 0},
        {"sustain_steps": True},
        {"sustain_steps": MAX_SUSTAIN_STEPS + 1},
    ):
        with pytest.raises(ValueError):
            ThermalController(**kwargs)  # type: ignore[arg-type]


def test_observe_rejects_nan_inf_negative_and_non_numeric_samples() -> None:
    ctrl = ThermalController(window=4, baseline_window=2, sustain_steps=2)

    for bad in (float("nan"), float("inf"), float("-inf"), -0.1, True, False, "10.0", None):
        with pytest.raises(ValueError, match="latency_ms"):
            ctrl.observe_latency_ms(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="tps"):
            ctrl.observe_tps(bad)  # type: ignore[arg-type]

    # Zero latency / zero tps are clamped cleanly to finite bounds
    dec_zero_ms = ctrl.observe_latency_ms(0.0)
    assert isinstance(dec_zero_ms, ThermalDecision)
    assert math.isfinite(dec_zero_ms.recent_tps)
    assert dec_zero_ms.recent_tps == pytest.approx(20_000.0)

    dec_zero_tps = ctrl.observe_tps(0.0)
    assert dec_zero_tps.baseline_tps > 0.0

    # Extreme finite TPS is capped at MAX_TPS
    ctrl2 = ThermalController(window=2, baseline_window=2)
    d = ctrl2.observe_tps(1e12)
    assert d.recent_tps == pytest.approx(MAX_TPS)

    ctrl3 = ThermalController(window=2, baseline_window=2)
    d_min = ctrl3.observe_tps(0.0)
    assert d_min.recent_tps == pytest.approx(MIN_TPS)


def test_hysteresis_band_throttling_recovery_and_reset() -> None:
    ctrl = ThermalController(
        initial_threads=8,
        min_threads=2,
        initial_batch=64,
        min_batch=16,
        window=2,
        baseline_window=2,
        throttle_ratio=0.65,
        recover_ratio=0.85,
        sustain_steps=2,
    )
    # Build baseline at 100 tok/s
    assert ctrl.observe_tps(100.0).changed is False
    assert ctrl.observe_tps(100.0).changed is False

    # Deadband (ratio 0.75 between 0.65 and 0.85) must not throttle
    for _ in range(5):
        dec = ctrl.observe_tps(75.0)
        assert dec.state == "nominal"
        assert dec.changed is False

    # Sustained drop below 0.65 triggers throttling step-down
    ctrl.observe_tps(50.0)
    dec = ctrl.observe_tps(50.0)
    assert dec.state == "throttled"
    assert dec.changed is True
    assert ctrl.threads == 4
    assert ctrl.batch_size == 32

    # Reset restores nominal state and initial targets
    ctrl.reset()
    assert ctrl.state == "nominal"
    assert ctrl.threads == 8
    assert ctrl.batch_size == 64
    dec_after_reset = ctrl.observe_tps(50.0)
    assert dec_after_reset.state == "nominal"
    assert dec_after_reset.ratio == 1.0
