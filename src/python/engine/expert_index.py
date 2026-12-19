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
from typing import Any, Final, cast

from engine.dtypes import KINDS
from engine.layout import placed

MOE_EXPERT_TENSORS: Final[tuple[str, str, str]] = ("moe_w1", "moe_w2", "moe_w3")
MOE_EXPERT_BIAS_TENSORS: Final[tuple[str, str, str]] = ("moe_b1", "moe_b2", "moe_b3")
SLOT_ALIGNMENT_BYTES: Final[int] = 64

_SPAN_KEYS: Final[frozenset[str]] = frozenset({"offset", "bytes", "scales_offset", "scales_bytes", "kind", "group"})
_SLOT_KEYS: Final[frozenset[str]] = frozenset({"layer", "expert", "w1", "w2", "w3"})
_INDEX_KEYS: Final[frozenset[str]] = frozenset(
    {
        "n_layers",
        "experts",
        "expert_dim",
        "dim",
        "resident_bytes",
        "expert_bytes",
        "total_bytes",
        "slot_bytes",
        "slots",
    }
)

__all__ = [
    "MOE_EXPERT_BIAS_TENSORS",
    "MOE_EXPERT_TENSORS",
    "SLOT_ALIGNMENT_BYTES",
    "ExpertCache",
    "ExpertCacheTelemetry",
    "ExpertIndex",
    "ExpertSlotIndex",
    "ExpertSpan",
    "build_expert_index",
    "deserialize_expert_index",
    "serialize_expert_index",
]


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_finite_float(value: Any, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    return fval


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ExpertSpan:
    offset: int
    bytes: int
    scales_offset: int
    scales_bytes: int
    kind: str
    group: int

    def __post_init__(self) -> None:
        _require_int(self.offset, "offset", min_value=0)
        _require_int(self.bytes, "bytes", min_value=0)
        _require_int(self.scales_offset, "scales_offset", min_value=0)
        _require_int(self.scales_bytes, "scales_bytes", min_value=0)
        _require_non_empty_str(self.kind, "kind")
        _require_int(self.group, "group", min_value=0)


@dataclass(frozen=True)
class ExpertSlotIndex:
    layer: int
    expert: int
    w1: ExpertSpan
    w2: ExpertSpan
    w3: ExpertSpan
    b1: ExpertSpan | None = None
    b2: ExpertSpan | None = None
    b3: ExpertSpan | None = None

    def __post_init__(self) -> None:
        _require_int(self.layer, "layer", min_value=0)
        _require_int(self.expert, "expert", min_value=0)
        for field_name, span in (("w1", self.w1), ("w2", self.w2), ("w3", self.w3)):
            if not isinstance(cast(object, span), ExpertSpan):
                raise TypeError(f"{field_name} must be ExpertSpan, got {type(span).__name__}")
        for field_name, opt_span in (("b1", self.b1), ("b2", self.b2), ("b3", self.b3)):
            if opt_span is not None and not isinstance(cast(object, opt_span), ExpertSpan):
                raise TypeError(f"{field_name} must be ExpertSpan or None, got {type(opt_span).__name__}")

    @property
    def total_bytes(self) -> int:
        total = (
            self.w1.bytes
            + self.w1.scales_bytes
            + self.w2.bytes
            + self.w2.scales_bytes
            + self.w3.bytes
            + self.w3.scales_bytes
        )
        for opt_span in (self.b1, self.b2, self.b3):
            if opt_span is not None:
                total += opt_span.bytes + opt_span.scales_bytes
        return total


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

    def __post_init__(self) -> None:
        _require_int(self.n_layers, "n_layers", min_value=1)
        _require_int(self.experts, "experts", min_value=1)
        _require_int(self.expert_dim, "expert_dim", min_value=1)
        _require_int(self.dim, "dim", min_value=1)
        _require_int(self.resident_bytes, "resident_bytes", min_value=0)
        _require_int(self.expert_bytes, "expert_bytes", min_value=0)
        _require_int(self.total_bytes, "total_bytes", min_value=0)
        _require_int(self.slot_bytes, "slot_bytes", min_value=0)

        if self.resident_bytes + self.expert_bytes > self.total_bytes:
            raise ValueError(
                f"resident_bytes ({self.resident_bytes}) + expert_bytes ({self.expert_bytes}) "
                f"exceeds total_bytes ({self.total_bytes})"
            )

        if not isinstance(cast(object, self.slots), tuple):
            raise TypeError(f"slots must be tuple[ExpertSlotIndex, ...], got {type(self.slots).__name__}")
        if not self.slots:
            raise ValueError("ExpertIndex.slots must not be empty")

        seen_keys: set[tuple[int, int]] = set()
        for slot in self.slots:
            if not isinstance(cast(object, slot), ExpertSlotIndex):
                raise TypeError(f"slots entries must be ExpertSlotIndex, got {type(slot).__name__}")
            if not (0 <= slot.layer < self.n_layers):
                raise ValueError(f"slot.layer {slot.layer} out of range [0, {self.n_layers})")
            if not (0 <= slot.expert < self.experts):
                raise ValueError(f"slot.expert {slot.expert} out of range [0, {self.experts})")
            key = (slot.layer, slot.expert)
            if key in seen_keys:
                raise ValueError(f"Duplicate expert slot {key} in ExpertIndex.slots")
            seen_keys.add(key)
            if slot.total_bytes > self.slot_bytes:
                raise ValueError(
                    f"Expert slot {key} total_bytes ({slot.total_bytes}) exceeds slot_bytes ({self.slot_bytes})"
                )
            slot_spans = [("w1", slot.w1), ("w2", slot.w2), ("w3", slot.w3)]
            for b_name, b_span in (("b1", slot.b1), ("b2", slot.b2), ("b3", slot.b3)):
                if b_span is not None:
                    slot_spans.append((b_name, b_span))
            for tensor_name, span in slot_spans:
                if span.offset + span.bytes > self.total_bytes:
                    raise ValueError(
                        f"Expert slot {key} {tensor_name} span [{span.offset}, {span.offset + span.bytes}) "
                        f"exceeds total_bytes ({self.total_bytes})"
                    )
                if span.scales_bytes > 0 and span.scales_offset + span.scales_bytes > self.total_bytes:
                    raise ValueError(
                        f"Expert slot {key} {tensor_name} scales span "
                        f"[{span.scales_offset}, {span.scales_offset + span.scales_bytes}) "
                        f"exceeds total_bytes ({self.total_bytes})"
                    )


def _span_for(place: Any, layer: int, expert: int, experts: int) -> ExpertSpan:
    _require_int(layer, "layer", min_value=0)
    _require_int(experts, "experts", min_value=1)
    _require_int(expert, "expert", min_value=0, max_value=experts - 1)

    if place.layers:
        if layer >= len(place.layers):
            raise ValueError(f"layer {layer} out of range for placed layers ({len(place.layers)})")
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
        if layer >= n_layers:
            raise ValueError(f"layer {layer} out of range for tensor shape layers ({n_layers})")
        idx = layer * experts + expert
        denom = n_layers * experts

    if kind_name not in KINDS:
        raise ValueError(f"Unknown quantization kind {kind_name!r} for {place.row.name!r}")
    _require_int(base_offset, "base_offset", min_value=0)
    _require_int(sub_size, "sub_size", min_value=0)

    kind = KINDS[kind_name]
    if len(place.row.shape) == 3:
        elems = place.row.shape[-1]
        if elems <= 0:
            raise ValueError(f"Invalid vector dimension ({elems},) for {place.row.name!r}")
    else:
        rows, cols = place.row.shape[-2], place.row.shape[-1]
        if rows <= 0 or cols <= 0:
            raise ValueError(f"Invalid matrix dimensions ({rows}, {cols}) for {place.row.name!r}")
        elems = rows * cols

    if kind.group:
        _require_int(base_scales, "base_scales", min_value=base_offset)
        total_val_bytes = base_scales - base_offset
        total_scale_bytes = (base_offset + sub_size) - base_scales
        if total_val_bytes < 0 or total_scale_bytes < 0:
            raise ValueError(
                f"Corrupted grouped layout for {place.row.name!r}: "
                f"offset={base_offset}, scales={base_scales}, size={sub_size}"
            )
        if total_val_bytes % denom != 0 or total_scale_bytes % denom != 0:
            raise ValueError(
                f"Grouped tensor bytes not evenly divisible by {denom} for {place.row.name!r}: "
                f"val_bytes={total_val_bytes}, scale_bytes={total_scale_bytes}"
            )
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

    elem_bytes = elems * kind.itemsize
    end_offset = base_offset + (idx + 1) * elem_bytes
    if end_offset > base_offset + sub_size:
        raise ValueError(
            f"Computed span end {end_offset} exceeds placed tensor boundary {base_offset + sub_size} "
            f"for {place.row.name!r}"
        )
    return ExpertSpan(
        offset=base_offset + idx * elem_bytes,
        bytes=elem_bytes,
        scales_offset=0,
        scales_bytes=0,
        kind=kind_name,
        group=0,
    )


def build_expert_index(rows: Sequence[Any], dtype: str) -> ExpertIndex:
    """Build an ExpertIndex from placed checkpoint rows for a Sparse MoE model."""
    raw_rows: object = cast(object, rows)
    if isinstance(raw_rows, (str, bytes, bytearray)) or not isinstance(raw_rows, Sequence):
        raise TypeError(f"rows must be a sequence of checkpoint rows, got {type(rows).__name__}")
    if not rows:
        raise ValueError("build_expert_index requires non-empty checkpoint rows.")
    _require_non_empty_str(dtype, "dtype")

    places = placed(list(rows), dtype)
    by_name = {p.row.name: p for p in places if p.kind is not None}
    for req in MOE_EXPERT_TENSORS:
        if req not in by_name:
            raise ValueError(f"build_expert_index requires MoE tensor {req!r} in checkpoint rows.")

    w1_p, w2_p, w3_p = by_name["moe_w1"], by_name["moe_w2"], by_name["moe_w3"]
    for name, p in (("moe_w1", w1_p), ("moe_w2", w2_p), ("moe_w3", w3_p)):
        if len(p.row.shape) != 4:
            raise ValueError(
                f"Expected 4D {name} shape (layers, experts, rows, cols), got {p.row.shape}"
            )
        if any(isinstance(cast(object, d), bool) or not isinstance(cast(object, d), int) or d <= 0 for d in p.row.shape):
            raise ValueError(f"Expected positive integer dimensions for {name}, got {p.row.shape}")

    n_layers, experts, expert_dim, dim = w1_p.row.shape
    expected_w2 = (n_layers, experts, dim, expert_dim)
    expected_w3 = (n_layers, experts, expert_dim, dim)
    if tuple(w2_p.row.shape) != expected_w2:
        raise ValueError(f"moe_w2 shape {w2_p.row.shape} does not match expected {expected_w2}")
    if tuple(w3_p.row.shape) != expected_w3:
        raise ValueError(f"moe_w3 shape {w3_p.row.shape} does not match expected {expected_w3}")

    bias_present = [name for name in MOE_EXPERT_BIAS_TENSORS if name in by_name]
    if bias_present and len(bias_present) != len(MOE_EXPERT_BIAS_TENSORS):
        missing_bias = [name for name in MOE_EXPERT_BIAS_TENSORS if name not in by_name]
        raise ValueError(f"Incomplete MoE expert bias tensors in checkpoint rows: missing {missing_bias}")
    has_bias = len(bias_present) == len(MOE_EXPERT_BIAS_TENSORS)
    b1_p = b2_p = b3_p = None
    if has_bias:
        b1_p, b2_p, b3_p = by_name["moe_b1"], by_name["moe_b2"], by_name["moe_b3"]
        expected_b1 = (n_layers, experts, expert_dim)
        expected_b2 = (n_layers, experts, dim)
        expected_b3 = (n_layers, experts, expert_dim)
        if tuple(b1_p.row.shape) != expected_b1:
            raise ValueError(f"moe_b1 shape {b1_p.row.shape} does not match expected {expected_b1}")
        if tuple(b2_p.row.shape) != expected_b2:
            raise ValueError(f"moe_b2 shape {b2_p.row.shape} does not match expected {expected_b2}")
        if tuple(b3_p.row.shape) != expected_b3:
            raise ValueError(f"moe_b3 shape {b3_p.row.shape} does not match expected {expected_b3}")

    total_bytes = places[-1].offset + places[-1].size if places else 28
    indexed_names = MOE_EXPERT_TENSORS + (MOE_EXPERT_BIAS_TENSORS if has_bias else ())
    expert_bytes = sum(by_name[name].size for name in indexed_names)
    resident_bytes = total_bytes - expert_bytes
    if resident_bytes < 0:
        raise ValueError(
            f"Computed negative resident_bytes ({resident_bytes}): total_bytes={total_bytes}, expert_bytes={expert_bytes}"
        )

    slots = [
        ExpertSlotIndex(
            layer=layer_idx,
            expert=expert_idx,
            w1=_span_for(w1_p, layer_idx, expert_idx, experts),
            w2=_span_for(w2_p, layer_idx, expert_idx, experts),
            w3=_span_for(w3_p, layer_idx, expert_idx, experts),
            b1=_span_for(b1_p, layer_idx, expert_idx, experts) if b1_p is not None else None,
            b2=_span_for(b2_p, layer_idx, expert_idx, experts) if b2_p is not None else None,
            b3=_span_for(b3_p, layer_idx, expert_idx, experts) if b3_p is not None else None,
        )
        for layer_idx in range(n_layers)
        for expert_idx in range(experts)
    ]
    slot_bytes = max((s.total_bytes for s in slots), default=0)
    # 64-byte aligned slot size for SIMD/Wasm linear memory pools
    aligned_slot_bytes = int(math.ceil(slot_bytes / SLOT_ALIGNMENT_BYTES) * SLOT_ALIGNMENT_BYTES)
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
    if not isinstance(cast(object, index), ExpertIndex):
        raise TypeError(f"index must be ExpertIndex, got {type(index).__name__}")
    payload = asdict(index)
    for slot in payload["slots"]:
        for key in ("b1", "b2", "b3"):
            if slot.get(key) is None:
                slot.pop(key, None)
    return json.dumps(payload, separators=(",", ":"))


def _parse_span_dict(raw_span: Any, label: str) -> ExpertSpan:
    if not isinstance(raw_span, dict):
        raise ValueError(f"{label} must be a JSON object, got {type(raw_span).__name__}")
    span_map = cast(dict[str, Any], raw_span)
    keys: set[str] = set(span_map.keys())
    if frozenset(keys) != _SPAN_KEYS:
        missing = sorted(_SPAN_KEYS - keys)
        extra = sorted(keys - _SPAN_KEYS)
        raise ValueError(f"{label} keys mismatch: missing={missing}, extra={extra}")
    return ExpertSpan(
        offset=_require_int(span_map["offset"], f"{label}.offset", min_value=0),
        bytes=_require_int(span_map["bytes"], f"{label}.bytes", min_value=0),
        scales_offset=_require_int(span_map["scales_offset"], f"{label}.scales_offset", min_value=0),
        scales_bytes=_require_int(span_map["scales_bytes"], f"{label}.scales_bytes", min_value=0),
        kind=_require_non_empty_str(span_map["kind"], f"{label}.kind"),
        group=_require_int(span_map["group"], f"{label}.group", min_value=0),
    )


def deserialize_expert_index(raw: str) -> ExpertIndex:
    """Deserialize ExpertIndex JSON back into typed dataclasses."""
    if not isinstance(cast(object, raw), str):
        raise TypeError(f"raw must be str, got {type(raw).__name__}")
    if not raw.strip():
        raise ValueError("raw ExpertIndex JSON must not be empty")

    data_obj: Any = json.loads(raw)
    if not isinstance(data_obj, dict):
        raise ValueError(f"ExpertIndex JSON root must be an object, got {type(data_obj).__name__}")
    data = cast(dict[str, Any], data_obj)
    missing_top = sorted(_INDEX_KEYS - set(data.keys()))
    if missing_top:
        raise ValueError(f"ExpertIndex JSON missing required keys: {missing_top}")

    raw_slots_obj: Any = data["slots"]
    if not isinstance(raw_slots_obj, list):
        raise ValueError(f"ExpertIndex JSON 'slots' must be a list, got {type(raw_slots_obj).__name__}")
    raw_slots = cast(list[Any], raw_slots_obj)

    parsed_slots: list[ExpertSlotIndex] = []
    for i, entry_obj in enumerate(raw_slots):
        if not isinstance(entry_obj, dict):
            raise ValueError(f"slots[{i}] must be a JSON object, got {type(entry_obj).__name__}")
        entry = cast(dict[str, Any], entry_obj)
        missing_slot = sorted(_SLOT_KEYS - set(entry.keys()))
        if missing_slot:
            raise ValueError(f"slots[{i}] missing required keys: {missing_slot}")
        parsed_slots.append(
            ExpertSlotIndex(
                layer=_require_int(entry["layer"], f"slots[{i}].layer", min_value=0),
                expert=_require_int(entry["expert"], f"slots[{i}].expert", min_value=0),
                w1=_parse_span_dict(entry["w1"], f"slots[{i}].w1"),
                w2=_parse_span_dict(entry["w2"], f"slots[{i}].w2"),
                w3=_parse_span_dict(entry["w3"], f"slots[{i}].w3"),
                b1=_parse_span_dict(entry["b1"], f"slots[{i}].b1") if entry.get("b1") is not None else None,
                b2=_parse_span_dict(entry["b2"], f"slots[{i}].b2") if entry.get("b2") is not None else None,
                b3=_parse_span_dict(entry["b3"], f"slots[{i}].b3") if entry.get("b3") is not None else None,
            )
        )

    return ExpertIndex(
        n_layers=_require_int(data["n_layers"], "n_layers", min_value=1),
        experts=_require_int(data["experts"], "experts", min_value=1),
        expert_dim=_require_int(data["expert_dim"], "expert_dim", min_value=1),
        dim=_require_int(data["dim"], "dim", min_value=1),
        resident_bytes=_require_int(data["resident_bytes"], "resident_bytes", min_value=0),
        expert_bytes=_require_int(data["expert_bytes"], "expert_bytes", min_value=0),
        total_bytes=_require_int(data["total_bytes"], "total_bytes", min_value=0),
        slot_bytes=_require_int(data["slot_bytes"], "slot_bytes", min_value=0),
        slots=tuple(parsed_slots),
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

    def __post_init__(self) -> None:
        _require_int(self.capacity_slots, "capacity_slots", min_value=1)
        _require_int(self.cached_slots, "cached_slots", min_value=0, max_value=self.capacity_slots)
        _require_int(self.requests, "requests", min_value=0)
        _require_int(self.hits, "hits", min_value=0)
        _require_int(self.misses, "misses", min_value=0)
        _require_int(self.evictions, "evictions", min_value=0)
        _require_int(self.read_ops, "read_ops", min_value=0)
        _require_int(self.bytes_read, "bytes_read", min_value=0)
        _require_finite_float(self.total_miss_latency_ms, "total_miss_latency_ms", min_value=0.0)
        _require_finite_float(self.mean_miss_latency_ms, "mean_miss_latency_ms", min_value=0.0)
        _require_finite_float(self.p50_miss_latency_ms, "p50_miss_latency_ms", min_value=0.0)
        _require_finite_float(self.p95_miss_latency_ms, "p95_miss_latency_ms", min_value=0.0)
        _require_finite_float(self.max_miss_latency_ms, "max_miss_latency_ms", min_value=0.0)
        _require_finite_float(self.effective_bandwidth_mb_s, "effective_bandwidth_mb_s", min_value=0.0)

    @property
    def hit_rate(self) -> float:
        return (self.hits / self.requests) if self.requests > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["hit_rate"] = round(self.hit_rate, 6)
        return out


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    q_val = _require_finite_float(q, "q")
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q_val)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


class ExpertCache:
    """Fixed-slot LRU cache for MoE experts backed by a random-access byte reader (e.g. OPFS)."""

    def __init__(
        self,
        index: ExpertIndex,
        capacity_slots: int,
        reader: Callable[[int, int], bytes | bytearray | memoryview],
        *,
        clock: Callable[[], float] = time.perf_counter,
        max_memory_bytes: int | None = None,
    ) -> None:
        if not isinstance(cast(object, index), ExpertIndex):
            raise TypeError(f"index must be ExpertIndex, got {type(index).__name__}")
        cap = _require_int(capacity_slots, "capacity_slots", min_value=1)
        if not callable(reader):
            raise TypeError(f"reader must be callable, got {type(reader).__name__}")
        if not callable(clock):
            raise TypeError(f"clock must be callable, got {type(clock).__name__}")

        self.max_memory_bytes: int | None = None
        if max_memory_bytes is not None:
            limit = _require_int(max_memory_bytes, "max_memory_bytes", min_value=1)
            required_pool = cap * index.slot_bytes
            if required_pool > limit:
                raise ValueError(
                    f"Cache pool size ({cap} slots * {index.slot_bytes} bytes = {required_pool} bytes) "
                    f"exceeds max_memory_bytes ({limit})"
                )
            self.max_memory_bytes = limit

        self.index: ExpertIndex = index
        self.capacity_slots: int = cap
        self._reader: Callable[[int, int], bytes | bytearray | memoryview] = reader
        self._clock: Callable[[], float] = clock
        self._slot_map: dict[tuple[int, int], ExpertSlotIndex] = {
            (s.layer, s.expert): s for s in index.slots
        }
        self._cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._requests: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._read_ops: int = 0
        self._bytes_read: int = 0
        self._miss_latencies_ms: list[float] = []

    def _read_exact(self, offset: int, length: int) -> bytes:
        off = _require_int(offset, "offset", min_value=0)
        size = _require_int(length, "length", min_value=0)
        if off + size > self.index.total_bytes:
            raise ValueError(
                f"Storage read [{off}, {off + size}) exceeds ExpertIndex.total_bytes ({self.index.total_bytes})"
            )
        buf = self._reader(off, size)
        if not isinstance(cast(object, buf), (bytes, bytearray, memoryview)):
            raise TypeError(
                f"OPFS/storage reader must return bytes-like object, got {type(buf).__name__}"
            )
        raw = bytes(buf)
        if len(raw) != size:
            raise ValueError(
                f"OPFS/storage short read at offset {off}: expected {size} bytes, got {len(raw)}"
            )
        self._read_ops += 1
        self._bytes_read += size
        return raw

    def fetch(self, layer: int, expert: int) -> bytes:
        """Fetch concatenated `(w1, w2, w3)` bytes for `(layer, expert)` via LRU cache."""
        layer_id = _require_int(layer, "layer")
        expert_id = _require_int(expert, "expert")
        key = (layer_id, expert_id)
        if not (0 <= layer_id < self.index.n_layers) or not (0 <= expert_id < self.index.experts):
            raise KeyError(
                f"Expert slot {key} out of range for ExpertIndex "
                f"(layers=[0, {self.index.n_layers}), experts=[0, {self.index.experts}))"
            )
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
        t0 = _require_finite_float(self._clock(), "clock()")
        chunks: list[bytes] = []
        fetch_spans = [slot.w1, slot.w2, slot.w3]
        fetch_spans.extend(s for s in (slot.b1, slot.b2, slot.b3) if s is not None)
        for span in fetch_spans:
            chunks.append(self._read_exact(span.offset, span.bytes))
            if span.scales_bytes > 0:
                chunks.append(self._read_exact(span.scales_offset, span.scales_bytes))
        payload = b"".join(chunks)
        if self.index.slot_bytes > 0 and len(payload) > self.index.slot_bytes:
            raise ValueError(
                f"Expert slot {key} payload size ({len(payload)}) exceeds slot_bytes ({self.index.slot_bytes})"
            )
        t1 = _require_finite_float(self._clock(), "clock()")
        elapsed_ms = max(0.0, (t1 - t0) * 1000.0)
        self._miss_latencies_ms.append(elapsed_ms)

        if len(self._cache) >= self.capacity_slots:
            self._cache.popitem(last=False)
            self._evictions += 1
        self._cache[key] = payload
        return payload

    def benchmark_trace(self, trace: Sequence[tuple[int, int]]) -> ExpertCacheTelemetry:
        """Replay a sequence of `(layer, expert)` routing requests and return telemetry."""
        raw_trace: object = cast(object, trace)
        if isinstance(raw_trace, (str, bytes, bytearray)) or not isinstance(raw_trace, Sequence):
            raise TypeError(f"trace must be a sequence of (layer, expert) pairs, got {type(trace).__name__}")
        for idx, item in enumerate(trace):
            raw_item: object = cast(object, item)
            if isinstance(raw_item, (str, bytes, bytearray)) or not isinstance(raw_item, Sequence) or len(item) != 2:
                raise ValueError(f"trace[{idx}] must be a (layer, expert) pair, got {item!r}")
            layer, expert = item[0], item[1]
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
