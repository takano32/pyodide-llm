"""Resilience, boundary, memory-limit, and malformed-input unit tests for src/python/engine/expert_index.py (T1620)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from engine import expert_index as mod
from engine.expert_index import (
    MOE_EXPERT_TENSORS,
    SLOT_ALIGNMENT_BYTES,
    ExpertCache,
    ExpertCacheTelemetry,
    ExpertIndex,
    ExpertSlotIndex,
    ExpertSpan,
    _percentile,
    build_expert_index,
    deserialize_expert_index,
    serialize_expert_index,
)
from engine.layout import Row


def _moe_rows(n_layers: int = 2, experts: int = 4, dim: int = 64, expert_dim: int = 128) -> list[Row]:
    return [
        Row(name="token_embedding_table", role="embedding", shape=(128, dim), per=None, kind=None),
        Row(name="moe_w1", role="matrix", shape=(n_layers, experts, expert_dim, dim), per="every", kind=None),
        Row(name="moe_w2", role="matrix", shape=(n_layers, experts, dim, expert_dim), per="every", kind=None),
        Row(name="moe_w3", role="matrix", shape=(n_layers, experts, expert_dim, dim), per="every", kind=None),
    ]


def _make_span(
    offset: int = 0,
    size: int = 64,
    scales_offset: int = 0,
    scales_bytes: int = 0,
    kind: str = "float32",
    group: int = 0,
) -> ExpertSpan:
    return ExpertSpan(
        offset=offset,
        bytes=size,
        scales_offset=scales_offset,
        scales_bytes=scales_bytes,
        kind=kind,
        group=group,
    )


def _make_valid_index(n_layers: int = 1, experts: int = 2) -> ExpertIndex:
    return build_expert_index(_moe_rows(n_layers=n_layers, experts=experts, dim=64, expert_dim=64), dtype="float32")


class _StepClock:
    def __init__(self, step_s: float = 0.001) -> None:
        self._now = 0.0
        self._step = step_s

    def __call__(self) -> float:
        val = self._now
        self._now += self._step
        return val


class TestPublicAPIContract:
    def test_dunder_all_exports_resolve_and_have_no_private_leaks(self) -> None:
        assert isinstance(mod.__all__, list)
        assert len(mod.__all__) == len(set(mod.__all__))
        for name in mod.__all__:
            assert not name.startswith("_")
            assert hasattr(mod, name)
        assert MOE_EXPERT_TENSORS == ("moe_w1", "moe_w2", "moe_w3")
        assert SLOT_ALIGNMENT_BYTES == 64


class TestDataclassGuards:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"offset": -1},
            {"bytes": -4},
            {"scales_offset": -1},
            {"scales_bytes": -8},
            {"group": -1},
            {"kind": ""},
            {"kind": "   "},
        ],
    )
    def test_expert_span_rejects_negative_or_empty_fields(self, kwargs: dict[str, Any]) -> None:
        base: dict[str, Any] = {
            "offset": 0,
            "bytes": 64,
            "scales_offset": 0,
            "scales_bytes": 0,
            "kind": "float32",
            "group": 0,
        }
        base.update(kwargs)
        with pytest.raises(ValueError):
            ExpertSpan(**base)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"offset": True},
            {"bytes": 1.5},
            {"scales_offset": "0"},
            {"scales_bytes": False},
            {"group": None},
            {"kind": 123},
        ],
    )
    def test_expert_span_rejects_invalid_types(self, kwargs: dict[str, Any]) -> None:
        base: dict[str, Any] = {
            "offset": 0,
            "bytes": 64,
            "scales_offset": 0,
            "scales_bytes": 0,
            "kind": "float32",
            "group": 0,
        }
        base.update(kwargs)
        with pytest.raises(TypeError):
            ExpertSpan(**base)

    def test_expert_slot_index_guards(self) -> None:
        s = _make_span()
        with pytest.raises(ValueError, match="layer"):
            ExpertSlotIndex(layer=-1, expert=0, w1=s, w2=s, w3=s)
        with pytest.raises(ValueError, match="expert"):
            ExpertSlotIndex(layer=0, expert=-1, w1=s, w2=s, w3=s)
        with pytest.raises(TypeError, match="layer"):
            ExpertSlotIndex(layer=True, expert=0, w1=s, w2=s, w3=s)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="w2"):
            ExpertSlotIndex(layer=0, expert=0, w1=s, w2="bad", w3=s)  # type: ignore[arg-type]

    def test_expert_index_rejects_empty_slots_and_invalid_dimensions(self) -> None:
        s = _make_span(0, 64)
        slot0 = ExpertSlotIndex(layer=0, expert=0, w1=s, w2=s, w3=s)

        with pytest.raises(ValueError, match="slots must not be empty"):
            ExpertIndex(1, 1, 64, 64, 0, 192, 192, 192, ())

        with pytest.raises(TypeError, match="slots must be tuple"):
            ExpertIndex(1, 1, 64, 64, 0, 192, 192, 192, [slot0])  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="n_layers"):
            ExpertIndex(0, 1, 64, 64, 0, 192, 192, 192, (slot0,))

        with pytest.raises(ValueError, match="experts"):
            ExpertIndex(1, 0, 64, 64, 0, 192, 192, 192, (slot0,))

        with pytest.raises(ValueError, match="exceeds total_bytes"):
            ExpertIndex(1, 1, 64, 64, 100, 100, 199, 192, (slot0,))

    def test_expert_index_rejects_out_of_range_duplicate_and_overflowing_slots(self) -> None:
        s_ok = _make_span(0, 64)
        s_over = _make_span(160, 64)  # ends at 224 > 200
        s_scale_over = _make_span(0, 64, scales_offset=180, scales_bytes=32, kind="int8", group=32)

        slot0 = ExpertSlotIndex(layer=0, expert=0, w1=s_ok, w2=s_ok, w3=s_ok)
        slot_bad_layer = ExpertSlotIndex(layer=1, expert=0, w1=s_ok, w2=s_ok, w3=s_ok)
        slot_bad_expert = ExpertSlotIndex(layer=0, expert=2, w1=s_ok, w2=s_ok, w3=s_ok)
        slot_over = ExpertSlotIndex(layer=0, expert=0, w1=s_over, w2=s_ok, w3=s_ok)
        slot_scale_over = ExpertSlotIndex(layer=0, expert=0, w1=s_scale_over, w2=s_ok, w3=s_ok)

        with pytest.raises(ValueError, match="slot.layer 1 out of range"):
            ExpertIndex(1, 2, 64, 64, 0, 192, 200, 256, (slot_bad_layer,))

        with pytest.raises(ValueError, match="slot.expert 2 out of range"):
            ExpertIndex(1, 2, 64, 64, 0, 192, 200, 256, (slot_bad_expert,))

        with pytest.raises(ValueError, match="Duplicate expert slot"):
            ExpertIndex(1, 2, 64, 64, 0, 192, 200, 256, (slot0, slot0))

        with pytest.raises(ValueError, match="exceeds slot_bytes"):
            ExpertIndex(1, 1, 64, 64, 0, 192, 200, 128, (slot0,))

        with pytest.raises(ValueError, match="exceeds total_bytes"):
            ExpertIndex(1, 1, 64, 64, 0, 192, 200, 256, (slot_over,))

        with pytest.raises(ValueError, match="scales span"):
            ExpertIndex(1, 1, 64, 64, 0, 192, 200, 256, (slot_scale_over,))

    def test_telemetry_guards_reject_negative_overflow_and_nan(self) -> None:
        base: dict[str, Any] = {
            "capacity_slots": 2,
            "cached_slots": 1,
            "requests": 2,
            "hits": 1,
            "misses": 1,
            "evictions": 0,
            "read_ops": 3,
            "bytes_read": 192,
            "total_miss_latency_ms": 1.0,
            "mean_miss_latency_ms": 1.0,
            "p50_miss_latency_ms": 1.0,
            "p95_miss_latency_ms": 1.0,
            "max_miss_latency_ms": 1.0,
            "effective_bandwidth_mb_s": 0.18,
        }
        assert ExpertCacheTelemetry(**base).hit_rate == pytest.approx(0.5)

        with pytest.raises(ValueError, match="cached_slots"):
            ExpertCacheTelemetry(**{**base, "cached_slots": 3})
        with pytest.raises(ValueError, match="requests"):
            ExpertCacheTelemetry(**{**base, "requests": -1})
        with pytest.raises(ValueError, match="finite"):
            ExpertCacheTelemetry(**{**base, "mean_miss_latency_ms": math.nan})
        with pytest.raises(ValueError, match="finite"):
            ExpertCacheTelemetry(**{**base, "effective_bandwidth_mb_s": math.inf})


class TestBuildExpertIndexGuards:
    @pytest.mark.parametrize("dtype", ["float32", "int8", "int6", "ternary"])
    def test_minimal_single_layer_single_expert_boundary(self, dtype: str) -> None:
        index = build_expert_index(_moe_rows(n_layers=1, experts=1, dim=64, expert_dim=64), dtype)
        assert index.n_layers == 1
        assert index.experts == 1
        assert len(index.slots) == 1
        assert index.slot_bytes % SLOT_ALIGNMENT_BYTES == 0
        assert index.slot_bytes >= index.slots[0].total_bytes
        assert index.resident_bytes + index.expert_bytes == index.total_bytes

    def test_rejects_empty_or_non_sequence_rows_and_bad_dtype(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            build_expert_index([], "float32")
        with pytest.raises(TypeError, match="rows must be a sequence"):
            build_expert_index(None, "float32")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="rows must be a sequence"):
            build_expert_index("moe_w1", "float32")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dtype"):
            build_expert_index(_moe_rows(), "   ")
        with pytest.raises(TypeError, match="dtype"):
            build_expert_index(_moe_rows(), 32)  # type: ignore[arg-type]

    @pytest.mark.parametrize("missing_tensor", MOE_EXPERT_TENSORS)
    def test_rejects_missing_required_moe_tensor(self, missing_tensor: str) -> None:
        rows = [r for r in _moe_rows() if r.name != missing_tensor]
        with pytest.raises(ValueError, match=missing_tensor):
            build_expert_index(rows, "float32")

    def test_rejects_non_4d_or_mismatched_moe_tensor_shapes(self) -> None:
        bad_rank = [
            Row(name="moe_w1", role="matrix", shape=(2, 128, 64), per="every", kind=None),
            Row(name="moe_w2", role="matrix", shape=(2, 4, 64, 128), per="every", kind=None),
            Row(name="moe_w3", role="matrix", shape=(2, 4, 128, 64), per="every", kind=None),
        ]
        with pytest.raises(ValueError, match="Expected 4D moe_w1"):
            build_expert_index(bad_rank, "float32")

        mismatch_w2 = [
            Row(name="moe_w1", role="matrix", shape=(2, 4, 128, 64), per="every", kind=None),
            Row(name="moe_w2", role="matrix", shape=(2, 8, 64, 128), per="every", kind=None),
            Row(name="moe_w3", role="matrix", shape=(2, 4, 128, 64), per="every", kind=None),
        ]
        with pytest.raises(ValueError, match="moe_w2 shape"):
            build_expert_index(mismatch_w2, "float32")

        mismatch_w3 = [
            Row(name="moe_w1", role="matrix", shape=(2, 4, 128, 64), per="every", kind=None),
            Row(name="moe_w2", role="matrix", shape=(2, 4, 64, 128), per="every", kind=None),
            Row(name="moe_w3", role="matrix", shape=(2, 4, 64, 128), per="every", kind=None),
        ]
        with pytest.raises(ValueError, match="moe_w3 shape"):
            build_expert_index(mismatch_w3, "float32")


class TestSerializationResilience:
    def test_serialize_rejects_non_expert_index(self) -> None:
        with pytest.raises(TypeError, match="ExpertIndex"):
            serialize_expert_index({"n_layers": 1})  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_raw", [None, 123, b"{}", []])
    def test_deserialize_rejects_non_string(self, bad_raw: Any) -> None:
        with pytest.raises(TypeError, match="raw must be str"):
            deserialize_expert_index(bad_raw)

    @pytest.mark.parametrize("bad_json", ["", "   ", "{not json", "[]", "123", '"hello"'])
    def test_deserialize_rejects_empty_or_non_object_json(self, bad_json: str) -> None:
        with pytest.raises(ValueError):
            deserialize_expert_index(bad_json)

    def test_deserialize_rejects_corrupted_or_tampered_payloads(self) -> None:
        valid = _make_valid_index()
        payload = json.loads(serialize_expert_index(valid))

        # Missing top-level key
        missing_key = dict(payload)
        missing_key.pop("slot_bytes")
        with pytest.raises(ValueError, match="missing required keys"):
            deserialize_expert_index(json.dumps(missing_key))

        # Empty slots
        empty_slots = {**payload, "slots": []}
        with pytest.raises(ValueError, match="slots must not be empty"):
            deserialize_expert_index(json.dumps(empty_slots))

        # Negative span offset
        neg_offset = json.loads(serialize_expert_index(valid))
        neg_offset["slots"][0]["w1"]["offset"] = -64
        with pytest.raises(ValueError, match="offset"):
            deserialize_expert_index(json.dumps(neg_offset))

        # Boolean masquerading as int in JSON
        bool_field = json.loads(serialize_expert_index(valid))
        bool_field["slots"][0]["w1"]["bytes"] = True
        with pytest.raises(TypeError, match="must be int"):
            deserialize_expert_index(json.dumps(bool_field))

        # Extra unexpected key in span
        extra_key = json.loads(serialize_expert_index(valid))
        extra_key["slots"][0]["w1"]["unexpected"] = 1
        with pytest.raises(ValueError, match="keys mismatch"):
            deserialize_expert_index(json.dumps(extra_key))

        # Out-of-bounds span exceeding total_bytes
        oob_span = json.loads(serialize_expert_index(valid))
        oob_span["slots"][0]["w3"]["offset"] = oob_span["total_bytes"]
        with pytest.raises(ValueError, match="exceeds total_bytes"):
            deserialize_expert_index(json.dumps(oob_span))

        # Out-of-range expert id in JSON
        oob_expert = json.loads(serialize_expert_index(valid))
        oob_expert["slots"][0]["expert"] = oob_expert["experts"]
        with pytest.raises(ValueError, match="slot.expert"):
            deserialize_expert_index(json.dumps(oob_expert))


class TestExpertCacheGuardsAndMemoryBoundaries:
    def test_init_guards_and_max_memory_bytes_boundary(self) -> None:
        index = _make_valid_index(n_layers=1, experts=4)
        noop = lambda _o, n: b"\x00" * n

        with pytest.raises(TypeError, match="index must be ExpertIndex"):
            ExpertCache("bad", 1, noop)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="capacity_slots"):
            ExpertCache(index, 0, noop)
        with pytest.raises(ValueError, match="capacity_slots"):
            ExpertCache(index, -2, noop)
        with pytest.raises(TypeError, match="capacity_slots"):
            ExpertCache(index, True, noop)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="reader must be callable"):
            ExpertCache(index, 1, None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="clock must be callable"):
            ExpertCache(index, 1, noop, clock=123)  # type: ignore[arg-type]

        # Exact memory boundary succeeds; 1 byte under fails
        exact_limit = 2 * index.slot_bytes
        cache = ExpertCache(index, capacity_slots=2, reader=noop, max_memory_bytes=exact_limit)
        assert cache.max_memory_bytes == exact_limit

        with pytest.raises(ValueError, match="exceeds max_memory_bytes"):
            ExpertCache(index, capacity_slots=2, reader=noop, max_memory_bytes=exact_limit - 1)
        with pytest.raises(ValueError, match="max_memory_bytes"):
            ExpertCache(index, capacity_slots=1, reader=noop, max_memory_bytes=0)
        with pytest.raises(TypeError, match="max_memory_bytes"):
            ExpertCache(index, capacity_slots=1, reader=noop, max_memory_bytes=True)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("layer", "expert"),
        [(-1, 0), (0, -1), (-1, -1), (2, 0), (0, 4), (99, 99)],
    )
    def test_fetch_out_of_range_ids_raise_key_error(self, layer: int, expert: int) -> None:
        index = _make_valid_index(n_layers=2, experts=4)
        cache = ExpertCache(index, capacity_slots=2, reader=lambda _o, n: b"\x00" * n)
        with pytest.raises(KeyError, match="out of range"):
            cache.fetch(layer, expert)
        assert cache.telemetry().requests == 0

    @pytest.mark.parametrize(
        ("layer", "expert"),
        [(True, 0), (0, False), (0.0, 0), ("0", 0), (None, 0), (0, "1")],
    )
    def test_fetch_non_int_ids_raise_type_error(self, layer: Any, expert: Any) -> None:
        index = _make_valid_index(n_layers=1, experts=2)
        cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, n: b"\x00" * n)
        with pytest.raises(TypeError):
            cache.fetch(layer, expert)

    def test_fetch_sparse_index_missing_slot_raises_key_error(self) -> None:
        full = _make_valid_index(n_layers=1, experts=2)
        # Keep only slot (0, 0); (0, 1) is in range [0, 2) but absent from routing table
        sparse = ExpertIndex(
            n_layers=full.n_layers,
            experts=full.experts,
            expert_dim=full.expert_dim,
            dim=full.dim,
            resident_bytes=full.resident_bytes,
            expert_bytes=full.expert_bytes,
            total_bytes=full.total_bytes,
            slot_bytes=full.slot_bytes,
            slots=(full.slots[0],),
        )
        cache = ExpertCache(sparse, capacity_slots=1, reader=lambda _o, n: b"\x00" * n)
        assert len(cache.fetch(0, 0)) == full.slots[0].total_bytes
        with pytest.raises(KeyError, match="not present"):
            cache.fetch(0, 1)

    def test_reader_boundary_and_return_type_guards(self) -> None:
        index = _make_valid_index(n_layers=1, experts=2)

        # Short read
        short_cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, n: b"\x00" * (n - 1))
        with pytest.raises(ValueError, match="short read"):
            short_cache.fetch(0, 0)

        # Over-read
        over_cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, n: b"\x00" * (n + 1))
        with pytest.raises(ValueError, match="short read"):
            over_cache.fetch(0, 0)

        # Invalid return type
        bad_type_cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, _n: "not bytes")  # type: ignore[arg-type, return-value]
        with pytest.raises(TypeError, match="bytes-like"):
            bad_type_cache.fetch(0, 0)

        # memoryview and bytearray accepted cleanly
        buf = bytearray(index.total_bytes)
        mv_cache = ExpertCache(index, capacity_slots=1, reader=lambda o, n: memoryview(buf)[o : o + n])
        out = mv_cache.fetch(0, 0)
        assert isinstance(out, bytes)
        assert len(out) == index.slots[0].total_bytes

        # Direct _read_exact memory boundary guards
        with pytest.raises(ValueError, match="offset"):
            mv_cache._read_exact(-1, 4)
        with pytest.raises(ValueError, match="length"):
            mv_cache._read_exact(0, -1)
        with pytest.raises(ValueError, match="exceeds ExpertIndex.total_bytes"):
            mv_cache._read_exact(index.total_bytes - 4, 8)

    def test_clock_anomalies_and_non_monotonic_clamping(self) -> None:
        index = _make_valid_index(n_layers=1, experts=2)

        # Non-finite clock rejected
        nan_cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, n: b"\x00" * n, clock=lambda: math.nan)
        with pytest.raises(ValueError, match="finite"):
            nan_cache.fetch(0, 0)

        # Backward clock clamped to 0.0ms without NaN or ZeroDivisionError
        times = iter([10.0, 9.5])
        back_cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, n: b"\x00" * n, clock=lambda: next(times))
        back_cache.fetch(0, 0)
        stats = back_cache.telemetry()
        assert stats.total_miss_latency_ms == 0.0
        assert stats.mean_miss_latency_ms == 0.0
        assert stats.effective_bandwidth_mb_s == 0.0

    def test_benchmark_trace_empty_and_malformed_inputs(self) -> None:
        index = _make_valid_index(n_layers=1, experts=3)
        cache = ExpertCache(index, capacity_slots=2, reader=lambda _o, n: b"\x00" * n, clock=_StepClock())

        empty_stats = cache.benchmark_trace([])
        assert empty_stats.requests == 0
        assert empty_stats.hit_rate == 0.0
        assert empty_stats.effective_bandwidth_mb_s == 0.0

        with pytest.raises(TypeError, match="trace must be a sequence"):
            cache.benchmark_trace(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="trace must be a sequence"):
            cache.benchmark_trace("01")  # type: ignore[arg-type]

        for bad_item in [(0,), (0, 1, 2), "01", 42]:
            with pytest.raises(ValueError, match=r"trace\[0\]"):
                cache.benchmark_trace([bad_item])  # type: ignore[list-item]

    def test_reset_metrics_preserves_cache_while_clear_evicts_all(self) -> None:
        index = _make_valid_index(n_layers=1, experts=3)
        cache = ExpertCache(index, capacity_slots=2, reader=lambda _o, n: b"\x01" * n, clock=_StepClock())

        cache.fetch(0, 0)
        cache.fetch(0, 1)
        assert cache.telemetry().misses == 2
        assert cache.telemetry().cached_slots == 2

        cache.reset_metrics()
        after_reset = cache.telemetry()
        assert after_reset.cached_slots == 2
        assert after_reset.requests == 0
        assert after_reset.bytes_read == 0

        # Cached slot (0, 0) is still warm after reset_metrics()
        cache.fetch(0, 0)
        assert cache.telemetry().hits == 1
        assert cache.telemetry().misses == 0

        cache.clear()
        after_clear = cache.telemetry()
        assert after_clear.cached_slots == 0
        assert after_clear.requests == 0

        # Now (0, 0) must miss
        cache.fetch(0, 0)
        assert cache.telemetry().misses == 1


class TestPercentileHelper:
    def test_percentile_boundaries_and_invalid_q(self) -> None:
        assert _percentile([], 0.5) == 0.0
        assert _percentile([4.2], 0.95) == pytest.approx(4.2)
        assert _percentile([1.0, 2.0, 3.0, 4.0], 0.0) == pytest.approx(1.0)
        assert _percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
        assert _percentile([1.0, 2.0, 3.0, 4.0], 1.0) == pytest.approx(4.0)
        # Clamping outside [0, 1]
        assert _percentile([1.0, 5.0], -1.0) == pytest.approx(1.0)
        assert _percentile([1.0, 5.0], 2.0) == pytest.approx(5.0)
        with pytest.raises(ValueError, match="finite"):
            _percentile([1.0, 2.0], math.nan)
        with pytest.raises(TypeError, match="real number"):
            _percentile([1.0, 2.0], True)  # type: ignore[arg-type]
