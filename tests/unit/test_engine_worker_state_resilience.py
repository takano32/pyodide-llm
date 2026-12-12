# tests/unit/test_engine_worker_state_resilience.py (T1686): resilience & boundary tests for engine.worker_state.
from __future__ import annotations

import math

import pytest
from engine.worker_state import (
    HF_FAST_BYTES_PER_SECOND,
    HF_PART_BYTES,
    HF_SMALL_PART_BYTES,
    KvSnapshotBudget,
    LoadLifecycle,
    plan_range_chunks,
    worth_retrying_status,
)


def test_worth_retrying_status_normal_and_invalid() -> None:
    for retryable in (408, 429, 500, 502, 503, 504, 599):
        assert worth_retrying_status(retryable) is True
    for non_retryable in (0, 200, 206, 400, 401, 403, 404, 499, 600):
        assert worth_retrying_status(non_retryable) is False

    for bad in (-1, True, False, 503.0, "503", None):
        with pytest.raises(ValueError, match="status"):
            worth_retrying_status(bad)  # type: ignore[arg-type]


def test_plan_range_chunks_normal_edges_and_guards() -> None:
    # Empty / exhausted ranges
    assert plan_range_chunks(0) == []
    assert plan_range_chunks(100, start_offset=100) == []
    assert plan_range_chunks(100, start_offset=200) == []

    # Slow vs fast threshold boundary
    size = HF_PART_BYTES + 1024
    slow = plan_range_chunks(size, bytes_per_second=HF_FAST_BYTES_PER_SECOND - 1.0)
    assert slow == [
        (0, HF_SMALL_PART_BYTES),
        (HF_SMALL_PART_BYTES, 2 * HF_SMALL_PART_BYTES),
        (2 * HF_SMALL_PART_BYTES, size),
    ]
    fast = plan_range_chunks(size, bytes_per_second=HF_FAST_BYTES_PER_SECOND)
    assert fast == [(0, HF_PART_BYTES), (HF_PART_BYTES, size)]

    # Resumed download with start_offset
    resumed = plan_range_chunks(HF_SMALL_PART_BYTES + 500, start_offset=500, bytes_per_second=0.0)
    assert resumed == [(500, HF_SMALL_PART_BYTES + 500)]

    # Invalid total_bytes / start_offset / bytes_per_second
    for bad_int in (-1, True, False, 10.5, "100", None):
        with pytest.raises(ValueError, match="total_bytes"):
            plan_range_chunks(bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="start_offset"):
            plan_range_chunks(100, start_offset=bad_int)  # type: ignore[arg-type]

    for bad_bps in (-0.1, math.nan, math.inf, -math.inf, True, "fast", None):
        with pytest.raises(ValueError, match="bytes_per_second"):
            plan_range_chunks(100, bytes_per_second=bad_bps)  # type: ignore[arg-type]

    # Memory / chunk count ceiling guard
    with pytest.raises(ValueError, match="exceeding maximum"):
        plan_range_chunks(10**18, bytes_per_second=0.0)


def test_load_lifecycle_transitions_and_guards() -> None:
    lc = LoadLifecycle()
    assert lc.epoch == 0
    assert lc.state == "idle"
    assert lc.active_model_id is None

    ep1 = lc.begin_load("model-a")
    assert ep1 == 1
    assert lc.state == "loading"
    assert lc.active_model_id == "model-a"

    # Cannot generate while still loading
    assert lc.mark_generating(ep1) is False

    # Ready -> generating -> finish_generating
    assert lc.mark_ready(ep1) is True
    assert lc.state == "ready"
    assert lc.mark_generating(ep1) is True
    assert lc.state == "generating"
    assert lc.finish_generating(ep1) is True
    assert lc.state == "ready"

    # Stale epoch checks
    assert lc.mark_ready(0) is False
    assert lc.mark_generating(0) is False
    assert lc.finish_generating(0) is False

    # Cancel during generating returns to ready; cancel during loading returns to idle
    assert lc.mark_generating(ep1) is True
    ep_cancel_gen = lc.cancel()
    assert ep_cancel_gen == 2
    assert lc.state == "ready"

    ep_load2 = lc.begin_load("model-b")
    assert ep_load2 == 3
    ep_cancel_load = lc.cancel()
    assert ep_cancel_load == 4
    assert lc.state == "idle"

    # Timings clamping & non-finite guard
    lc.record_timing("download", -5.0)
    assert lc.timings_ms["download"] == 0.0
    lc.record_timing("init", 42.5)
    assert lc.timings_ms["init"] == 42.5

    for bad_ms in (math.nan, math.inf, -math.inf, True, "12", None):
        with pytest.raises(ValueError, match="ms"):
            lc.record_timing("download", bad_ms)  # type: ignore[arg-type]

    for bad_str in ("", "   ", 123, None):
        with pytest.raises(ValueError, match="model_id"):
            lc.begin_load(bad_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="phase"):
            lc.record_timing(bad_str, 1.0)  # type: ignore[arg-type]

    for bad_epoch in (-1, True, False, 1.5, "1", None):
        with pytest.raises(ValueError, match="epoch"):
            lc.mark_ready(bad_epoch)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="epoch"):
            lc.mark_generating(bad_epoch)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="epoch"):
            lc.finish_generating(bad_epoch)  # type: ignore[arg-type]

    # __post_init__ guards
    with pytest.raises(ValueError, match="epoch"):
        LoadLifecycle(epoch=-1)
    with pytest.raises(ValueError, match="state"):
        LoadLifecycle(state="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="active_model_id"):
        LoadLifecycle(active_model_id="   ")
    with pytest.raises(ValueError, match="timings_ms"):
        LoadLifecycle(timings_ms={"load": math.nan})
    with pytest.raises(ValueError, match="timings_ms"):
        LoadLifecycle(timings_ms={"load": -1.0})


def test_kv_snapshot_budget_lru_eviction_and_guards() -> None:
    kv = KvSnapshotBudget(max_bytes=100)
    assert kv.total_bytes() == 0

    # Zero, negative, or oversized admissions are no-ops
    assert kv.admit("zero", 0) == []
    assert kv.admit("neg", -10) == []
    assert kv.admit("huge", 101) == []
    assert kv.total_bytes() == 0

    # Normal admission and LRU refresh on re-admit
    assert kv.admit("a", 40) == []
    assert kv.admit("b", 40) == []
    # Re-admitting "a" moves it to newest, so "b" is evicted first
    assert kv.admit("a", 40) == []
    assert kv.admit("c", 50) == ["b"]
    assert list(kv.entries.keys()) == ["a", "c"]
    assert kv.total_bytes() == 90

    # Oversized admission does not evict existing entries
    assert kv.admit("too-big", 101) == []
    assert list(kv.entries.keys()) == ["a", "c"]

    # Zero-byte budget allows creation and rejects all positive admissions
    zero_kv = KvSnapshotBudget(max_bytes=0)
    assert zero_kv.admit("x", 1) == []
    assert zero_kv.total_bytes() == 0

    # Invalid inputs on admit
    for bad_key in ("", "  ", 42, None):
        with pytest.raises(ValueError, match="key"):
            kv.admit(bad_key, 10)  # type: ignore[arg-type]

    for bad_size in (True, False, 10.5, "10", None):
        with pytest.raises(ValueError, match="size_bytes"):
            kv.admit("x", bad_size)  # type: ignore[arg-type]

    # __post_init__ boundary and invariant guards
    for bad_max in (-1, True, False, 10.5, "100"):
        with pytest.raises(ValueError, match="max_bytes"):
            KvSnapshotBudget(max_bytes=bad_max)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="exceeds max_bytes"):
        KvSnapshotBudget(max_bytes=50, entries={"a": 30, "b": 30})

    with pytest.raises(ValueError, match="entries"):
        KvSnapshotBudget(max_bytes=50, entries={"a": 0})
