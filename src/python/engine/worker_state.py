"""T971.2: Canonical Python worker planning & coordination state machines.

Unifies non-I/O state machines from src/runtime/worker/ (ranges, load, convert,
kv-snapshot, timing, weights, alone, conduct, extensions, vision, translate).
SAB thread tables (jobs.ts), Pyodide boot (worker/pyodide.ts), and WASM memory
pooling (worker/pool.ts) stay in TS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HF_PART_BYTES = 16 * 1024 * 1024
HF_SMALL_PART_BYTES = 8 * 1024 * 1024
HF_FAST_BYTES_PER_SECOND = 4_000_000.0


def worth_retrying_status(status: int) -> bool:
    """HTTP status codes worth retrying for HF Range downloads."""
    return status >= 500 or status == 408 or status == 429


def plan_range_chunks(
    total_bytes: int,
    *,
    bytes_per_second: float = 0.0,
    start_offset: int = 0,
) -> list[tuple[int, int]]:
    """Split [start_offset, total_bytes) into adaptive HF Range byte intervals [begin, end)."""
    if total_bytes <= start_offset:
        return []
    part = HF_PART_BYTES if bytes_per_second >= HF_FAST_BYTES_PER_SECOND else HF_SMALL_PART_BYTES
    chunks: list[tuple[int, int]] = []
    pos = start_offset
    while pos < total_bytes:
        end = min(total_bytes, pos + part)
        chunks.append((pos, end))
        pos = end
    return chunks


@dataclass
class LoadLifecycle:
    """Deterministic worker model-load epoch & cancellation state machine."""

    epoch: int = 0
    state: str = "idle"  # idle | loading | ready | generating | error
    active_model_id: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def begin_load(self, model_id: str) -> int:
        self.epoch += 1
        self.state = "loading"
        self.active_model_id = model_id
        self.timings_ms.clear()
        return self.epoch

    def record_timing(self, phase: str, ms: float) -> None:
        self.timings_ms[phase] = max(0.0, float(ms))

    def mark_ready(self, epoch: int) -> bool:
        if epoch != self.epoch:
            return False
        self.state = "ready"
        return True

    def mark_generating(self, epoch: int) -> bool:
        if epoch != self.epoch or self.state != "ready":
            return False
        self.state = "generating"
        return True

    def finish_generating(self, epoch: int) -> bool:
        if epoch != self.epoch:
            return False
        self.state = "ready"
        return True

    def cancel(self) -> int:
        self.epoch += 1
        if self.state in ("loading", "generating"):
            self.state = "idle" if self.state == "loading" else "ready"
        return self.epoch


@dataclass
class KvSnapshotBudget:
    """LRU budget controller for KV-cache snapshots (worker/kv-snapshot.ts)."""

    max_bytes: int
    entries: dict[str, int] = field(default_factory=dict)

    def total_bytes(self) -> int:
        return sum(self.entries.values())

    def admit(self, key: str, size_bytes: int) -> list[str]:
        """Admit snapshot `key` of `size_bytes`, returning evicted keys in FIFO/LRU order."""
        if size_bytes <= 0 or size_bytes > self.max_bytes:
            return []
        evicted: list[str] = []
        if key in self.entries:
            del self.entries[key]
        while self.total_bytes() + size_bytes > self.max_bytes and self.entries:
            oldest = next(iter(self.entries))
            del self.entries[oldest]
            evicted.append(oldest)
        self.entries[key] = size_bytes
        return evicted
