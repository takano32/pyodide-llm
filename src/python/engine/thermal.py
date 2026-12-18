"""engine/thermal.py (T931.2.1, T931.2.2, T1676): Mobile thermal-throttling detector & adaptive controller.

Monitors a rolling moving average of decode throughput (tok/s) against the initial
steady-state baseline. When sustained degradation indicates thermal throttling, steps down
thread count and batch size; when throughput recovers, steps back up gradually.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Final, Literal

ThermalState = Literal["nominal", "throttled", "recovering"]

MAX_WINDOW: Final[int] = 4_096
MAX_THREADS_CAP: Final[int] = 1_024
MAX_BATCH_CAP: Final[int] = 65_536
MAX_SUSTAIN_STEPS: Final[int] = 1_024
MIN_LATENCY_MS: Final[float] = 0.05
MIN_TPS: Final[float] = 0.01
MAX_TPS: Final[float] = 1_000_000.0

__all__ = [
    "MAX_BATCH_CAP",
    "MAX_SUSTAIN_STEPS",
    "MAX_THREADS_CAP",
    "MAX_TPS",
    "MAX_WINDOW",
    "MIN_LATENCY_MS",
    "MIN_TPS",
    "ThermalController",
    "ThermalDecision",
    "ThermalState",
]


def _is_valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_finite_non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}.")
    return float(value)


@dataclass(frozen=True)
class ThermalDecision:
    """Adaptive control snapshot produced after observing a token latency sample."""

    state: ThermalState
    recent_tps: float
    baseline_tps: float
    ratio: float
    recommended_threads: int
    recommended_batch: int
    changed: bool


class ThermalController:
    """Adaptive thermal throttle detector & load reducer for mobile/long-running generation."""

    def __init__(
        self,
        *,
        initial_threads: int = 4,
        min_threads: int = 1,
        initial_batch: int = 64,
        min_batch: int = 16,
        window: int = 8,
        baseline_window: int = 6,
        throttle_ratio: float = 0.65,
        recover_ratio: float = 0.82,
        sustain_steps: int = 3,
    ) -> None:
        if (
            not _is_valid_int(initial_threads)
            or not _is_valid_int(min_threads)
            or initial_threads < 1
            or min_threads < 1
            or min_threads > initial_threads
            or initial_threads > MAX_THREADS_CAP
        ):
            raise ValueError("Invalid thread bounds")
        if (
            not _is_valid_int(initial_batch)
            or not _is_valid_int(min_batch)
            or initial_batch < 1
            or min_batch < 1
            or min_batch > initial_batch
            or initial_batch > MAX_BATCH_CAP
        ):
            raise ValueError("Invalid batch bounds")
        if (
            isinstance(throttle_ratio, bool)
            or isinstance(recover_ratio, bool)
            or not isinstance(throttle_ratio, (int, float))  # pyright: ignore[reportUnnecessaryIsInstance]
            or not isinstance(recover_ratio, (int, float))  # pyright: ignore[reportUnnecessaryIsInstance]
            or not math.isfinite(throttle_ratio)
            or not math.isfinite(recover_ratio)
            or not (0.0 < float(throttle_ratio) < float(recover_ratio) <= 1.0)
        ):
            raise ValueError("Must satisfy 0 < throttle_ratio < recover_ratio <= 1.0")
        if not _is_valid_int(window) or window < 1 or window > MAX_WINDOW:
            raise ValueError(f"window must be an integer in [1, {MAX_WINDOW}], got {window!r}.")
        if not _is_valid_int(baseline_window) or baseline_window < 1 or baseline_window > MAX_WINDOW:
            raise ValueError(
                f"baseline_window must be an integer in [1, {MAX_WINDOW}], got {baseline_window!r}."
            )
        if not _is_valid_int(sustain_steps) or sustain_steps < 1 or sustain_steps > MAX_SUSTAIN_STEPS:
            raise ValueError(
                f"sustain_steps must be an integer in [1, {MAX_SUSTAIN_STEPS}], got {sustain_steps!r}."
            )

        self.initial_threads: int = initial_threads
        self.min_threads: int = min_threads
        self.initial_batch: int = initial_batch
        self.min_batch: int = min_batch
        self.window: int = max(2, window)
        self.baseline_window: int = max(2, baseline_window)
        self.throttle_ratio: float = float(throttle_ratio)
        self.recover_ratio: float = float(recover_ratio)
        self.sustain_steps: int = sustain_steps

        self._samples: deque[float] = deque(maxlen=self.window)
        self._baseline_samples: list[float] = []
        self._baseline_tps: float = 0.0
        self._state: ThermalState = "nominal"
        self._threads: int = initial_threads
        self._batch: int = initial_batch
        self._low_streak: int = 0
        self._high_streak: int = 0

    @property
    def state(self) -> ThermalState:
        return self._state

    @property
    def threads(self) -> int:
        return self._threads

    @property
    def batch_size(self) -> int:
        return self._batch

    def reset(self) -> None:
        """Reset rolling throughput history and restore initial thread/batch targets."""
        self._samples.clear()
        self._baseline_samples.clear()
        self._baseline_tps = 0.0
        self._state = "nominal"
        self._threads = self.initial_threads
        self._batch = self.initial_batch
        self._low_streak = 0
        self._high_streak = 0

    def observe_latency_ms(self, latency_ms: float) -> ThermalDecision:
        """Record a single token generation latency in milliseconds and compute control decision."""
        ms = _validate_finite_non_negative(latency_ms, "latency_ms")
        safe_ms = max(MIN_LATENCY_MS, ms)
        tps = 1000.0 / safe_ms
        return self.observe_tps(tps)

    def observe_tps(self, tps: float) -> ThermalDecision:
        """Record an instantaneous tok/s sample and update thermal adaptation state."""
        raw = _validate_finite_non_negative(tps, "tps")
        val = min(MAX_TPS, max(MIN_TPS, raw))
        self._samples.append(val)

        if len(self._baseline_samples) < self.baseline_window:
            self._baseline_samples.append(val)
            self._baseline_tps = sum(self._baseline_samples) / len(self._baseline_samples)
            recent = sum(self._samples) / len(self._samples)
            return ThermalDecision(
                state=self._state,
                recent_tps=round(recent, 3),
                baseline_tps=round(self._baseline_tps, 3),
                ratio=1.0,
                recommended_threads=self._threads,
                recommended_batch=self._batch,
                changed=False,
            )

        recent = sum(self._samples) / len(self._samples)
        ratio = recent / max(1e-6, self._baseline_tps)
        prev_state = self._state
        prev_threads = self._threads
        prev_batch = self._batch

        if ratio < self.throttle_ratio:
            self._low_streak += 1
            self._high_streak = 0
            if self._low_streak >= self.sustain_steps:
                self._state = "throttled"
                self._threads = max(self.min_threads, self._threads // 2)
                self._batch = max(self.min_batch, self._batch // 2)
                self._low_streak = 0
        elif ratio >= self.recover_ratio:
            self._high_streak += 1
            self._low_streak = 0
            if self._state != "nominal" and self._high_streak >= self.sustain_steps:
                next_threads = min(self.initial_threads, max(self._threads + 1, self._threads * 2))
                next_batch = min(self.initial_batch, max(self._batch + 8, self._batch * 2))
                self._threads = next_threads
                self._batch = next_batch
                self._high_streak = 0
                if self._threads == self.initial_threads and self._batch == self.initial_batch:
                    self._state = "nominal"
                else:
                    self._state = "recovering"
        else:
            self._low_streak = 0
            self._high_streak = 0

        changed = (
            self._state != prev_state
            or self._threads != prev_threads
            or self._batch != prev_batch
        )
        return ThermalDecision(
            state=self._state,
            recent_tps=round(recent, 3),
            baseline_tps=round(self._baseline_tps, 3),
            ratio=round(ratio, 4),
            recommended_threads=self._threads,
            recommended_batch=self._batch,
            changed=changed,
        )
