"""engine/thermal.py (T931.2.1, T931.2.2): Mobile thermal-throttling detector & adaptive controller.

Monitors a rolling moving average of decode throughput (tok/s) against the initial
steady-state baseline. When sustained degradation indicates thermal throttling, steps down
thread count and batch size; when throughput recovers, steps back up gradually.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ThermalDecision:
    """Adaptive control snapshot produced after observing a token latency sample."""

    state: str  # "nominal" | "throttled" | "recovering"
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
        if initial_threads < 1 or min_threads < 1 or min_threads > initial_threads:
            raise ValueError("Invalid thread bounds")
        if initial_batch < 1 or min_batch < 1 or min_batch > initial_batch:
            raise ValueError("Invalid batch bounds")
        if not (0.0 < throttle_ratio < recover_ratio <= 1.0):
            raise ValueError("Must satisfy 0 < throttle_ratio < recover_ratio <= 1.0")

        self.initial_threads = initial_threads
        self.min_threads = min_threads
        self.initial_batch = initial_batch
        self.min_batch = min_batch
        self.window = max(2, window)
        self.baseline_window = max(2, baseline_window)
        self.throttle_ratio = throttle_ratio
        self.recover_ratio = recover_ratio
        self.sustain_steps = max(1, sustain_steps)

        self._samples: deque[float] = deque(maxlen=self.window)
        self._baseline_samples: list[float] = []
        self._baseline_tps: float = 0.0
        self._state: str = "nominal"
        self._threads: int = initial_threads
        self._batch: int = initial_batch
        self._low_streak: int = 0
        self._high_streak: int = 0

    @property
    def state(self) -> str:
        return self._state

    @property
    def threads(self) -> int:
        return self._threads

    @property
    def batch_size(self) -> int:
        return self._batch

    def observe_latency_ms(self, latency_ms: float) -> ThermalDecision:
        """Record a single token generation latency in milliseconds and compute control decision."""
        safe_ms = max(0.05, float(latency_ms))
        tps = 1000.0 / safe_ms
        return self.observe_tps(tps)

    def observe_tps(self, tps: float) -> ThermalDecision:
        """Record an instantaneous tok/s sample and update thermal adaptation state."""
        val = max(0.01, float(tps))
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
