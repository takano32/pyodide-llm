"""tests/unit/test_conduct_progress_throttle_t1143.py (T1143): Unit and contract tests for
ProgressThrottle and conduct() progress/state callback throttling.
"""

from __future__ import annotations

import pytest
from convert import conduct as conduct_mod
from convert.conduct_sources import DEFAULT_PROGRESS_INTERVAL_S, ProgressThrottle


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_progress_throttle_rate_limits_bursts_and_guarantees_completion() -> None:
    clock = FakeClock(10.0)
    throttle = ProgressThrottle(min_interval_s=0.25, clock=clock)
    seen: list[float] = []

    # 100 rapid updates within 0.05s each -> should only emit ~1 every 5 updates, plus first and completion edge
    for i in range(1, 101):
        share = i / 100.0
        throttle.call(seen.append, share, progress=share)
        clock.advance(0.05)

    # First call (0.01) + every 5 calls (0.25s) + completion (1.0)
    assert seen[0] == pytest.approx(0.01)
    assert seen[-1] == pytest.approx(1.0)
    assert len(seen) <= 22
    assert throttle.emitted_count == len(seen)
    assert throttle.suppressed_count == 100 - len(seen)

    # Duplicate completion immediately after must be suppressed
    assert throttle.call(seen.append, 1.0, progress=1.0) is False


def test_progress_throttle_min_delta_and_validation() -> None:
    clock = FakeClock(0.0)
    throttle = ProgressThrottle(min_interval_s=0.0, min_delta=0.1, clock=clock)
    seen: list[float] = []
    for p in (0.0, 0.02, 0.05, 0.09, 0.10, 0.15, 0.21, 1.0):
        throttle.call(seen.append, p, progress=p)
    assert seen == [0.0, 0.10, 0.21, 1.0]

    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ProgressThrottle(min_interval_s=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ProgressThrottle(min_delta=bad)  # type: ignore[arg-type]


def test_conduct_throttles_on_progress_and_on_state_without_dropping_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock(100.0)

    class DummyStream:
        def __init__(self) -> None:
            self.n = 0

        @property
        def state(self) -> dict[str, int]:
            return {"step": self.n, "begin": self.n * 10, "done": self.n, "total": 50}

    class DummyConversion:
        def __init__(self) -> None:
            self.stream = DummyStream()
            self.finished = False

        def feed(self, part: bytes) -> float:
            self.stream.n += 1
            return min(1.0, self.stream.n / 50.0)

        def finish(self) -> None:
            self.finished = True

    dummy = DummyConversion()

    def fake_opened(_hf, _make):
        if False:
            yield None
        return dummy, [("model.safetensors", 0, 500)], 0, 500

    monkeypatch.setattr(conduct_mod, "opened", fake_opened)

    progress_events: list[float] = []
    state_events: list[dict[str, int]] = []
    gen = conduct_mod.conduct(
        {"weights": "model.safetensors"},
        on_progress=progress_events.append,
        on_state=lambda s: state_events.append(dict(s)),
        progress_interval_s=DEFAULT_PROGRESS_INTERVAL_S,
        state_interval_s=1.0,
        progress_clock=clock,
    )

    req = next(gen)
    assert req[0] == "stream"
    feed_fn = req[7]
    for _ in range(50):
        feed_fn(b"x" * 10)
        clock.advance(0.05)  # 50 * 0.05 = 2.5s total

    done = next(gen)
    assert done == ("done", dummy)
    assert dummy.finished is True
    # 2.5s / 0.25s => ~10-11 progress events instead of 50
    assert 8 <= len(progress_events) <= 13
    assert progress_events[0] == pytest.approx(0.02)
    assert progress_events[-1] == pytest.approx(1.0)
    # 2.5s / 1.0s => 3-4 state events instead of 50
    assert 3 <= len(state_events) <= 5
