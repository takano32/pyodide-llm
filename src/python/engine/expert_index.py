"""T840.1.1: Expert-level OPFS alignment layout & offset index table for large Sparse MoE models.

Computes exact byte offsets and sizes for every (layer, expert) slice of `moe_w1`, `moe_w2`, and `moe_w3`
so inactive experts can remain on OPFS while only active Top-K experts are paged into a fixed Wasm LRU cache.
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from engine.dtypes import KINDS
from engine.layout import placed

MOE_EXPERT_TENSORS = ("moe_w1", "moe_w2", "moe_w3")


@dataclass(frozen=True)
class ExpertSpan:
    offset: int
    bytes: int
    scales_offset: int
    scales_bytes: int
    kind: str
    group: int


@dataclass(frozen=True)
class ExpertSlotIndex:
    layer: int
    expert: int
    w1: ExpertSpan
    w2: ExpertSpan
    w3: ExpertSpan

    @property
    def total_bytes(self) -> int:
        return (
            self.w1.bytes + self.w1.scales_bytes
            + self.w2.bytes + self.w2.scales_bytes
            + self.w3.bytes + self.w3.scales_bytes
        )


@dataclass(frozen=True)
class ExpertIndex:
    n_layers: int
    experts: int
    expert_dim: int
    dim: int
    resident_bytes: int
    expert_bytes: int
    total_bytes: int
    slot_bytes: int
    slots: tuple[ExpertSlotIndex, ...]


def _span_for(place: Any, layer: int, expert: int, experts: int) -> ExpertSpan:
    if place.layers:
        sub = place.layers[layer]
        kind_name = sub.kind
        group = sub.group
        base_offset = sub.offset
        base_scales = sub.scales
        sub_size = sub.size
        idx = expert
        denom = experts
    else:
        kind_name = place.kind
        group = place.group
        base_offset = place.offset
        base_scales = place.scales
        sub_size = place.size
        n_layers = place.row.shape[0]
        idx = layer * experts + expert
        denom = n_layers * experts

    kind = KINDS[kind_name]
    rows, cols = place.row.shape[-2], place.row.shape[-1]
    if kind.group:
        total_val_bytes = base_scales - base_offset
        total_scale_bytes = (base_offset + sub_size) - base_scales
        val_bytes = total_val_bytes // denom
        scale_bytes = total_scale_bytes // denom
        return ExpertSpan(
            offset=base_offset + idx * val_bytes,
            bytes=val_bytes,
            scales_offset=base_scales + idx * scale_bytes,
            scales_bytes=scale_bytes,
            kind=kind_name,
            group=group,
        )
    elem_bytes = rows * cols * kind.itemsize
    return ExpertSpan(
        offset=base_offset + idx * elem_bytes,
        bytes=elem_bytes,
        scales_offset=0,
        scales_bytes=0,
        kind=kind_name,
        group=0,
    )


def build_expert_index(rows: list[Any], dtype: str) -> ExpertIndex:
    """Build an ExpertIndex from placed checkpoint rows for a Sparse MoE model."""
    places = placed(rows, dtype)
    by_name = {p.row.name: p for p in places if p.kind is not None}
    for req in MOE_EXPERT_TENSORS:
        if req not in by_name:
            raise ValueError(f"build_expert_index requires MoE tensor {req!r} in checkpoint rows.")

    w1_p, w2_p, w3_p = by_name["moe_w1"], by_name["moe_w2"], by_name["moe_w3"]
    if len(w1_p.row.shape) != 4:
        raise ValueError(f"Expected 4D moe_w1 shape (layers, experts, expert_dim, dim), got {w1_p.row.shape}")
    n_layers, experts, expert_dim, dim = w1_p.row.shape

    total_bytes = places[-1].offset + places[-1].size if places else 28
    expert_bytes = sum(by_name[name].size for name in MOE_EXPERT_TENSORS)
    resident_bytes = total_bytes - expert_bytes

    slots = [
        ExpertSlotIndex(
            layer=l,
            expert=e,
            w1=_span_for(w1_p, l, e, experts),
            w2=_span_for(w2_p, l, e, experts),
            w3=_span_for(w3_p, l, e, experts),
        )
        for l in range(n_layers)
        for e in range(experts)
    ]
    slot_bytes = max((s.total_bytes for s in slots), default=0)
    # 64-byte aligned slot size for SIMD/Wasm linear memory pools
    aligned_slot_bytes = int(math.ceil(slot_bytes / 64) * 64)
    return ExpertIndex(
        n_layers=n_layers,
        experts=experts,
        expert_dim=expert_dim,
        dim=dim,
        resident_bytes=resident_bytes,
        expert_bytes=expert_bytes,
        total_bytes=total_bytes,
        slot_bytes=aligned_slot_bytes,
        slots=tuple(slots),
    )


def serialize_expert_index(index: ExpertIndex) -> str:
    """Serialize ExpertIndex to compact JSON for OPFS sidecar storage."""
    return json.dumps(asdict(index), separators=(",", ":"))


def deserialize_expert_index(raw: str) -> ExpertIndex:
    """Deserialize ExpertIndex JSON back into typed dataclasses."""
    data = json.loads(raw)
    slots = tuple(
        ExpertSlotIndex(
            layer=int(s["layer"]),
            expert=int(s["expert"]),
            w1=ExpertSpan(**s["w1"]),
            w2=ExpertSpan(**s["w2"]),
            w3=ExpertSpan(**s["w3"]),
        )
        for s in data["slots"]
    )
    return ExpertIndex(
        n_layers=int(data["n_layers"]),
        experts=int(data["experts"]),
        expert_dim=int(data["expert_dim"]),
        dim=int(data["dim"]),
        resident_bytes=int(data["resident_bytes"]),
        expert_bytes=int(data["expert_bytes"]),
        total_bytes=int(data["total_bytes"]),
        slot_bytes=int(data["slot_bytes"]),
        slots=slots,
    )


# ---------------------------------------------------------------------------
# T1186: On-demand expert LRU cache with OPFS random-access latency & hit-rate telemetry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExpertCacheTelemetry:
    """Quantitative metrics for MoE expert on-demand paging (T1186)."""

    capacity_slots: int
    cached_slots: int
    requests: int
    hits: int
    misses: int
    evictions: int
    read_ops: int
    bytes_read: int
    total_miss_latency_ms: float
    mean_miss_latency_ms: float
    p50_miss_latency_ms: float
    p95_miss_latency_ms: float
    max_miss_latency_ms: float
    effective_bandwidth_mb_s: float

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.requests) if self.requests > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["hit_rate"] = round(self.hit_rate, 6)
        return out


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


class ExpertCache:
    """Fixed-slot LRU cache for MoE experts backed by a random-access byte reader (e.g. OPFS)."""

    def __init__(
        self,
        index: ExpertIndex,
        capacity_slots: int,
        reader: Callable[[int, int], bytes | bytearray | memoryview],
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if capacity_slots < 1:
            raise ValueError(f"capacity_slots must be >= 1, got {capacity_slots}")
        self.index = index
        self.capacity_slots = int(capacity_slots)
        self._reader = reader
        self._clock = clock
        self._slot_map: dict[tuple[int, int], ExpertSlotIndex] = {
            (s.layer, s.expert): s for s in index.slots
        }
        self._cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._requests = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._read_ops = 0
        self._bytes_read = 0
        self._miss_latencies_ms: list[float] = []

    def _read_exact(self, offset: int, length: int) -> bytes:
        raw = bytes(self._reader(offset, length))
        if len(raw) != length:
            raise ValueError(
                f"OPFS/storage short read at offset {offset}: expected {length} bytes, got {len(raw)}"
            )
        self._read_ops += 1
        self._bytes_read += length
        return raw

    def fetch(self, layer: int, expert: int) -> bytes:
        """Fetch concatenated `(w1, w2, w3)` bytes for `(layer, expert)` via LRU cache."""
        key = (int(layer), int(expert))
        slot = self._slot_map.get(key)
        if slot is None:
            raise KeyError(f"Expert slot {key} not present in ExpertIndex")
        self._requests += 1
        cached = self._cache.get(key)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(key)
            return cached

        self._misses += 1
        t0 = self._clock()
        chunks: list[bytes] = []
        for span in (slot.w1, slot.w2, slot.w3):
            chunks.append(self._read_exact(span.offset, span.bytes))
            if span.scales_bytes > 0:
                chunks.append(self._read_exact(span.scales_offset, span.scales_bytes))
        payload = b"".join(chunks)
        elapsed_ms = max(0.0, (self._clock() - t0) * 1000.0)
        self._miss_latencies_ms.append(elapsed_ms)

        if len(self._cache) >= self.capacity_slots:
            self._cache.popitem(last=False)
            self._evictions += 1
        self._cache[key] = payload
        return payload

    def benchmark_trace(self, trace: Sequence[tuple[int, int]]) -> ExpertCacheTelemetry:
        """Replay a sequence of `(layer, expert)` routing requests and return telemetry."""
        for layer, expert in trace:
            self.fetch(layer, expert)
        return self.telemetry()

    def telemetry(self) -> ExpertCacheTelemetry:
        lats = sorted(self._miss_latencies_ms)
        total_ms = sum(lats)
        mean_ms = (total_ms / len(lats)) if lats else 0.0
        bw_mb_s = (
            (self._bytes_read / (1024.0 * 1024.0)) / (total_ms / 1000.0)
            if total_ms > 0.0
            else 0.0
        )
        return ExpertCacheTelemetry(
            capacity_slots=self.capacity_slots,
            cached_slots=len(self._cache),
            requests=self._requests,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            read_ops=self._read_ops,
            bytes_read=self._bytes_read,
            total_miss_latency_ms=total_ms,
            mean_miss_latency_ms=mean_ms,
            p50_miss_latency_ms=_percentile(lats, 0.50),
            p95_miss_latency_ms=_percentile(lats, 0.95),
            max_miss_latency_ms=lats[-1] if lats else 0.0,
            effective_bandwidth_mb_s=bw_mb_s,
        )

    def reset_metrics(self) -> None:
        self._requests = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._read_ops = 0
        self._bytes_read = 0
        self._miss_latencies_ms.clear()

    def clear(self) -> None:
        """Release all cached expert buffers and reset telemetry counters."""
        self._cache.clear()
        self.reset_metrics()
