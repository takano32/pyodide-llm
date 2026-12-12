"""T971.2 (hardened in T1686): Canonical Python worker planning & coordination state machines.

Unifies non-I/O state machines from src/runtime/worker/ (ranges, load, convert,
kv-snapshot, timing, weights, alone, conduct, extensions, vision, translate).
SAB thread tables (jobs.ts), Pyodide boot (worker/pyodide.ts), and WASM memory
pooling (worker/pool.ts) stay in TS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final, Literal

HF_PART_BYTES: Final[int] = 16 * 1024 * 1024
HF_SMALL_PART_BYTES: Final[int] = 8 * 1024 * 1024
HF_FAST_BYTES_PER_SECOND: Final[float] = 4_000_000.0
_MAX_RANGE_CHUNKS: Final[int] = 1_000_000

LifecycleState = Literal["idle", "loading", "ready", "generating", "error"]
_VALID_LIFECYCLE_STATES: Final[frozenset[str]] = frozenset(
    {"idle", "loading", "ready", "generating", "error"}
)


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(value: object, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}")
    return result


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def worth_retrying_status(status: int) -> bool:
    """HTTP status codes worth retrying for HF Range downloads."""
    code = _require_int(status, "status", min_value=0)
    return 500 <= code <= 599 or code == 408 or code == 429


def plan_range_chunks(
    total_bytes: int,
    *,
    bytes_per_second: float = 0.0,
    start_offset: int = 0,
) -> list[tuple[int, int]]:
    """Split [start_offset, total_bytes) into adaptive HF Range byte intervals [begin, end)."""
    total = _require_int(total_bytes, "total_bytes", min_value=0)
    offset = _require_int(start_offset, "start_offset", min_value=0)
    bps = _require_finite_float(bytes_per_second, "bytes_per_second", min_value=0.0)
    if total <= offset:
        return []
    part = HF_PART_BYTES if bps >= HF_FAST_BYTES_PER_SECOND else HF_SMALL_PART_BYTES
    remaining = total - offset
    chunk_count = (remaining + part - 1) // part
    if chunk_count > _MAX_RANGE_CHUNKS:
        raise ValueError(
            f"range plan requires {chunk_count} chunks, exceeding maximum {_MAX_RANGE_CHUNKS}"
        )
    chunks: list[tuple[int, int]] = []
    pos = offset
    while pos < total:
        end = min(total, pos + part)
        chunks.append((pos, end))
        pos = end
    return chunks


@dataclass
class LoadLifecycle:
    """Deterministic worker model-load epoch & cancellation state machine."""

    epoch: int = 0
    state: LifecycleState = "idle"
    active_model_id: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.epoch = _require_int(self.epoch, "epoch", min_value=0)
        if not isinstance(self.state, str) or self.state not in _VALID_LIFECYCLE_STATES:
            raise ValueError(
                f"state must be one of {sorted(_VALID_LIFECYCLE_STATES)}, got {self.state!r}"
            )
        if self.active_model_id is not None:
            _require_non_empty_str(self.active_model_id, "active_model_id")
        if not isinstance(self.timings_ms, dict):
            raise ValueError(f"timings_ms must be a dict, got {type(self.timings_ms).__name__}")
        for phase, ms in list(self.timings_ms.items()):
            _require_non_empty_str(phase, "phase")
            self.timings_ms[phase] = _require_finite_float(ms, f"timings_ms[{phase!r}]", min_value=0.0)

    def begin_load(self, model_id: str) -> int:
        mid = _require_non_empty_str(model_id, "model_id")
        self.epoch += 1
        self.state = "loading"
        self.active_model_id = mid
        self.timings_ms.clear()
        return self.epoch

    def record_timing(self, phase: str, ms: float) -> None:
        key = _require_non_empty_str(phase, "phase")
        val = _require_finite_float(ms, "ms")
        self.timings_ms[key] = max(0.0, val)

    def mark_ready(self, epoch: int) -> bool:
        ep = _require_int(epoch, "epoch", min_value=0)
        if ep != self.epoch:
            return False
        self.state = "ready"
        return True

    def mark_generating(self, epoch: int) -> bool:
        ep = _require_int(epoch, "epoch", min_value=0)
        if ep != self.epoch or self.state != "ready":
            return False
        self.state = "generating"
        return True

    def finish_generating(self, epoch: int) -> bool:
        ep = _require_int(epoch, "epoch", min_value=0)
        if ep != self.epoch:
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

    def __post_init__(self) -> None:
        self.max_bytes = _require_int(self.max_bytes, "max_bytes", min_value=0)
        if not isinstance(self.entries, dict):
            raise ValueError(f"entries must be a dict, got {type(self.entries).__name__}")
        running_total = 0
        for key, size in self.entries.items():
            _require_non_empty_str(key, "key")
            checked = _require_int(size, f"entries[{key!r}]", min_value=1)
            running_total += checked
        if running_total > self.max_bytes:
            raise ValueError(
                f"initial entries total {running_total} bytes exceeds max_bytes {self.max_bytes}"
            )

    def total_bytes(self) -> int:
        return sum(self.entries.values())

    def admit(self, key: str, size_bytes: int) -> list[str]:
        """Admit snapshot `key` of `size_bytes`, returning evicted keys in FIFO/LRU order."""
        k = _require_non_empty_str(key, "key")
        size = _require_int(size_bytes, "size_bytes")
        if size <= 0 or size > self.max_bytes:
            return []
        evicted: list[str] = []
        if k in self.entries:
            del self.entries[k]
        while self.total_bytes() + size > self.max_bytes and self.entries:
            oldest = next(iter(self.entries))
            del self.entries[oldest]
            evicted.append(oldest)
        self.entries[k] = size
        return evicted


__all__ = [
    "HF_FAST_BYTES_PER_SECOND",
    "HF_PART_BYTES",
    "HF_SMALL_PART_BYTES",
    "KvSnapshotBudget",
    "LifecycleState",
    "LoadLifecycle",
    "plan_range_chunks",
    "worth_retrying_status",
]
