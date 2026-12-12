"""T1599: Deterministic unit tests for EtaSmoother (EMA ETA smoothing) and conduct() on_eta integration."""

from __future__ import annotations

import math
from typing import Any

import pytest
from convert import conduct as conduct_mod
from convert.conduct import DEFAULT_ETA_ALPHA, DEFAULT_ETA_MIN_DT_S, EtaSmoother


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_eta_smoother_steady_rate_convergence() -> None:
    """At a steady rate of 10 units/sec over 100 total units, ETA matches exact remaining time."""
    clock = FakeClock(100.0)
    smoother = EtaSmoother(alpha=0.25, clock=clock)

    # First observation establishes baseline; ETA is unknown yet.
    assert smoother.update(0.0, 100.0) is None
    assert smoother.smoothed_rate is None

    for step in range(1, 10):
        clock.advance(1.0)
        done = step * 10.0
        eta = smoother.update(done, 100.0)
        assert eta == pytest.approx(10.0 - step, rel=1e-9, abs=1e-9)
        assert smoother.smoothed_rate == pytest.approx(10.0, rel=1e-9)

    clock.advance(1.0)
    assert smoother.update(100.0, 100.0) == 0.0
    assert smoother.eta_seconds == 0.0


def test_eta_smoother_damps_jitter_and_spikes_vs_raw_eta() -> None:
    """EMA smoothing significantly reduces ETA oscillation compared to raw instantaneous ETA."""
    smoother = EtaSmoother(alpha=0.2)
    total = 1000.0
    t = 0.0
    done = 0.0
    assert smoother.update(done, total, now=t) is None

    # Alternating fast/slow chunks (e.g. 50 units/s vs 5 units/s) plus a sudden 10x dip
    deltas = [20.0, 20.0, 20.0, 2.0, 50.0, 4.0, 40.0, 5.0, 35.0, 20.0]
    raw_etas: list[float] = []
    smooth_etas: list[float] = []

    for dd in deltas:
        t += 1.0
        done += dd
        remaining = total - done
        raw_etas.append(remaining / dd)
        eta = smoother.update(done, total, now=t)
        assert eta is not None and math.isfinite(eta)
        smooth_etas.append(eta)

    raw_jumps = [abs(b - a) for a, b in zip(raw_etas, raw_etas[1:], strict=False)]
    smooth_jumps = [abs(b - a) for a, b in zip(smooth_etas, smooth_etas[1:], strict=False)]
    assert max(smooth_jumps) < max(raw_jumps) * 0.4
    assert sum(smooth_jumps) < sum(raw_jumps) * 0.4


def test_eta_smoother_completion_and_overshoot_return_zero() -> None:
    smoother = EtaSmoother(alpha=0.3)
    assert smoother.update(0.0, 50.0, now=0.0) is None
    assert smoother.update(25.0, 50.0, now=5.0) == pytest.approx(5.0)
    assert smoother.update(50.0, 50.0, now=10.0) == 0.0
    assert smoother.update(60.0, 50.0, now=11.0) == 0.0
    assert smoother.eta_seconds == 0.0


def test_eta_smoother_stalled_and_zero_progress_safety() -> None:
    # Stalled from the start -> remains None without raising
    smoother = EtaSmoother(alpha=0.5)
    assert smoother.update(0.0, 100.0, now=0.0) is None
    assert smoother.update(0.0, 100.0, now=1.0) is None
    assert smoother.update(0.0, 100.0, now=5.0) is None

    # After progress, a brief stall decays rate smoothly instead of producing inf/NaN
    eta1 = smoother.update(20.0, 100.0, now=7.0)  # dt=2s, rate=10/s, rem=80 -> eta=8.0
    assert eta1 == pytest.approx(8.0)
    eta2 = smoother.update(20.0, 100.0, now=8.0)  # rate decays to 5/s, rem=80 -> eta=16.0
    assert eta2 == pytest.approx(16.0)

    # With alpha=1.0 (unsmoothed), a zero-progress interval drops rate to 0 -> None (not inf)
    raw = EtaSmoother(alpha=1.0)
    assert raw.update(0.0, 100.0, now=0.0) is None
    assert raw.update(10.0, 100.0, now=1.0) == pytest.approx(9.0)
    assert raw.update(10.0, 100.0, now=2.0) is None


def test_eta_smoother_guards_zero_negative_tiny_deltas_and_invalid_values() -> None:
    smoother = EtaSmoother(alpha=0.25, min_dt_s=1e-3, max_eta_s=60.0)
    assert smoother.update(0.0, 100.0, now=10.0) is None
    eta = smoother.update(10.0, 100.0, now=11.0)  # rate=10/s, rem=90 -> 9.0
    assert eta == pytest.approx(9.0)

    # Tiny / zero dt: does not blow up rate; keeps baseline
    assert smoother.update(10.0001, 100.0, now=11.0 + 1e-6) == pytest.approx((100.0 - 10.0001) / 10.0)
    assert smoother.smoothed_rate == pytest.approx(10.0)

    # Backward clock jump: resyncs without poisoning rate
    eta_back = smoother.update(15.0, 100.0, now=5.0)
    assert eta_back == pytest.approx(8.5)
    assert smoother.smoothed_rate == pytest.approx(10.0)

    # Negative progress delta: resyncs without negative rate
    eta_regressed = smoother.update(12.0, 100.0, now=6.0)
    assert eta_regressed == pytest.approx(8.8)
    assert smoother.smoothed_rate == pytest.approx(10.0)

    # NaN / Inf / bool inputs safely return last valid ETA without crashing
    for bad_done, bad_total, bad_now in (
        (float("nan"), 100.0, 7.0),
        (20.0, float("inf"), 7.0),
        (20.0, 100.0, float("nan")),
        (True, 100.0, 7.0),
    ):
        assert smoother.update(bad_done, bad_total, now=bad_now) == pytest.approx(8.8)  # type: ignore[arg-type]

    # Non-positive total returns None
    assert smoother.update(5.0, 0.0, now=8.0) is None
    assert smoother.update(5.0, -10.0, now=9.0) is None

    # max_eta_s clamps huge ETAs
    smoother.reset()
    assert smoother.smoothed_rate is None
    assert smoother.eta_seconds is None
    assert smoother.update(0.0, 10000.0, now=0.0) is None
    assert smoother.update(1.0, 10000.0, now=1.0) == 60.0


@pytest.mark.parametrize("bad_alpha", [0.0, -0.1, 1.01, float("nan"), float("inf"), True, False, "0.25"])
def test_eta_smoother_validates_alpha(bad_alpha: Any) -> None:
    with pytest.raises(ValueError, match="alpha"):
        EtaSmoother(alpha=bad_alpha)


@pytest.mark.parametrize("bad_min_dt", [0.0, -1e-6, float("nan"), float("inf"), True])
def test_eta_smoother_validates_min_dt_s(bad_min_dt: Any) -> None:
    with pytest.raises(ValueError, match="min_dt_s"):
        EtaSmoother(min_dt_s=bad_min_dt)


@pytest.mark.parametrize("bad_max_eta", [0.0, -10.0, float("nan"), float("inf"), False])
def test_eta_smoother_validates_max_eta_s(bad_max_eta: Any) -> None:
    with pytest.raises(ValueError, match="max_eta_s"):
        EtaSmoother(max_eta_s=bad_max_eta)


def test_conduct_on_eta_callback_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """`conduct(..., on_eta=...)` emits smoothed ETA updates and finishes at (1.0, 0.0)."""
    clock = FakeClock(50.0)

    class DummyStream:
        def __init__(self) -> None:
            self.n = 0

        @property
        def state(self) -> dict[str, int]:
            return {"step": self.n}

    class DummyConversion:
        def __init__(self) -> None:
            self.stream = DummyStream()
            self.finished = False

        def feed(self, _part: bytes) -> float:
            self.stream.n += 1
            return min(1.0, self.stream.n / 10.0)

        def finish(self) -> None:
            self.finished = True

    dummy = DummyConversion()

    def fake_opened(_hf: Any, _make: Any):
        if False:
            yield None
        return dummy, [("model.safetensors", 0, 100)], 0, 100

    monkeypatch.setattr(conduct_mod, "opened", fake_opened)

    eta_events: list[tuple[float, float | None]] = []
    gen = conduct_mod.conduct(
        {"weights": "model.safetensors"},
        on_eta=lambda share, eta: eta_events.append((share, eta)),
        eta_alpha=DEFAULT_ETA_ALPHA,
        progress_interval_s=0.5,
        progress_clock=clock,
    )

    req = next(gen)
    assert req[0] == "stream"
    feed_fn = req[7]
    for _ in range(10):
        feed_fn(b"x" * 10)
        clock.advance(0.5)

    done = next(gen)
    assert done == ("done", dummy)
    assert dummy.finished is True
    assert len(eta_events) >= 3
    assert eta_events[0][0] == pytest.approx(0.1)
    assert eta_events[0][1] is None  # first sample has no prior rate
    # Middle updates have finite positive smoothed ETA
    mid_etas = [eta for share, eta in eta_events[1:-1] if share < 1.0]
    assert all(eta is not None and eta > 0.0 and math.isfinite(eta) for eta in mid_etas)
    assert eta_events[-1] == (pytest.approx(1.0), 0.0)
    assert DEFAULT_ETA_MIN_DT_S > 0.0
