"""Unit tests for T3160.2.1 consolidated memory/OPFS/MoE-prefetch planner.

Strictly in-process (ZERO subprocess calls).
"""

from __future__ import annotations

import math

import pytest
from engine import SUBMODULES, load_submodule
from engine.memory_opfs_plan import (
    CONTROL_BYTES,
    PAGE_BYTES,
    WASM32_HEAP_LIMIT_2G,
    WASM32_HEAP_LIMIT_4G,
    WASM64_HEAP_LIMIT,
    EvictionCandidate,
    KvQ8Thresholds,
    MemoryLeakTracker,
    MoEActiveExpertOpfsPlanner,
    align_bytes,
    automatic_dtype,
    check_wasm32_heap_fit,
    check_wasm64_memory_pressure,
    classify_checkpoint_header,
    estimate_opfs_space,
    format_bytes_human,
    hybrid_kv_memory_bytes,
    kv_bytes_for_mode,
    moe_offload_resident_bytes,
    needs_wide,
    past_wide,
    plan_memory_grow_fallback,
    predict_active_experts,
    select_lru_evictions,
    should_use_kv_q8_0,
    validate_partial_progress,
)


def test_engine_submodule_registration() -> None:
    assert "memory_opfs_plan" in SUBMODULES
    mod = load_submodule("memory_opfs_plan")
    assert mod.MoEActiveExpertOpfsPlanner is MoEActiveExpertOpfsPlanner


def test_memory_alignment_and_wide_bounds() -> None:
    assert align_bytes(0) == 0
    assert align_bytes(1) == 64
    assert align_bytes(64) == 64
    assert align_bytes(65) == 128
    assert align_bytes(100, 128) == 128

    assert not needs_wide(1024, 2048)
    assert needs_wide(WASM32_HEAP_LIMIT_4G, 0)
    assert needs_wide(WASM32_HEAP_LIMIT_4G - CONTROL_BYTES, 1)
    assert not past_wide(WASM32_HEAP_LIMIT_4G, 1024)
    assert past_wide(WASM64_HEAP_LIMIT, 0)
    assert needs_wide(-1, 0)
    assert past_wide(0, -1)

    assert automatic_dtype(1024, 1024, wide=False) == "int8"
    assert automatic_dtype(WASM32_HEAP_LIMIT_4G, 1024, wide=False) == "int6"
    assert automatic_dtype(WASM32_HEAP_LIMIT_4G, 1024, wide=True) == "int8"


def test_moe_offload_resident_bytes() -> None:
    assert moe_offload_resident_bytes(1000, 600, 128) == 528
    assert moe_offload_resident_bytes(1000, 2000, 128) == 128
    assert moe_offload_resident_bytes(1000, -50, -10) == 1000


def test_plan_memory_grow_fallback() -> None:
    plan = plan_memory_grow_fallback(
        current_threads=4,
        current_pages=1024,
        requested_pages=512,
        max_pages=1400,
        wide=False,
    )
    assert plan.can_reduce_threads is True
    assert plan.next_threads == 2
    assert plan.exceeds_maximum is True
    assert "wasm32" in plan.notice
    assert "4 -> 2" in plan.notice

    single = plan_memory_grow_fallback(
        current_threads=1,
        current_pages=2048,
        requested_pages=256,
        wide=True,
    )
    assert single.can_reduce_threads is False
    assert single.next_threads == 1
    assert "wasm64" in single.notice
    assert single.current_mib == round((2048 * PAGE_BYTES) / (1024 * 1024), 1)


def test_kv_bytes_and_hybrid_breakdown() -> None:
    fp32 = kv_bytes_for_mode(12, 4, 64, 1024, "fp32")
    fp16 = kv_bytes_for_mode(12, 4, 64, 1024, "fp16")
    q8 = kv_bytes_for_mode(12, 4, 64, 1024, "q8_0")
    assert fp32 == 2 * fp16
    assert q8 < fp16
    assert q8 == 2 * 12 * 4 * 1024 * 68

    bd = hybrid_kv_memory_bytes(
        layer_kinds=("attention", "ssm", "attention", "conv"),
        n_kv_heads=2,
        head_size=64,
        seq_len=2048,
        mode="fp16",
        layer_windows=(0, 0, 512, 0),
        recurrent_state_bytes=4096,
    )
    assert bd.total_layers == 4
    assert bd.attending_layers == 2
    assert bd.constant_memory_layers == 2
    assert bd.recurrent_state_bytes == 4096
    per_layer_tok = 2 * 2 * 64 * 2
    assert bd.kv_bytes == per_layer_tok * (2048 + 512)
    assert bd.kv_bytes_per_token == per_layer_tok
    assert bd.total_bytes == bd.kv_bytes + 4096

    with pytest.raises(ValueError, match="layer_windows"):
        hybrid_kv_memory_bytes(
            layer_kinds=("attention",),
            n_kv_heads=2,
            head_size=64,
            seq_len=128,
            mode="fp16",
            layer_windows=(0, 0),
        )


def test_should_use_kv_q8_0_policy() -> None:
    forced = should_use_kv_q8_0(
        n_layers=8, n_kv_heads=2, head_size=64, seq_len=512, force_kv_mode="q8_0"
    )
    assert forced.use_q8 is True
    assert forced.reason == "forced-q8_0"

    forced_fp16 = should_use_kv_q8_0(
        n_layers=8, n_kv_heads=2, head_size=64, seq_len=8192, force_kv_mode="fp16"
    )
    assert forced_fp16.use_q8 is False
    assert forced_fp16.mode == "fp16"

    bad_head = should_use_kv_q8_0(
        n_layers=8, n_kv_heads=2, head_size=48, seq_len=8192
    )
    assert bad_head.use_q8 is False
    assert "head-size-not-block32" in bad_head.reason

    low_buf = should_use_kv_q8_0(
        n_layers=8, n_kv_heads=2, head_size=64, seq_len=512, max_buffer_size=512 * 1024 * 1024
    )
    assert low_buf.use_q8 is True
    assert "low-max-buffer" in low_buf.reason

    low_ram = should_use_kv_q8_0(
        n_layers=8, n_kv_heads=2, head_size=64, seq_len=512, device_memory_gib=4.0
    )
    assert low_ram.use_q8 is True
    assert "low-device-memory" in low_ram.reason

    long_ctx = should_use_kv_q8_0(
        n_layers=4, n_kv_heads=2, head_size=64, seq_len=4096, device_memory_gib=16.0
    )
    assert long_ctx.use_q8 is True
    assert "long-context" in long_ctx.reason

    ok = should_use_kv_q8_0(
        n_layers=4,
        n_kv_heads=2,
        head_size=64,
        seq_len=512,
        device_memory_gib=16.0,
        thresholds=KvQ8Thresholds(high_fp16_kv_bytes=1024 * 1024 * 1024),
    )
    assert ok.use_q8 is False
    assert ok.reason == "within-fp16-budget"


def test_wasm32_and_wasm64_fit_and_pressure() -> None:
    ok32 = check_wasm32_heap_fit(500 * 1024 * 1024, 200 * 1024 * 1024, limit_bytes=WASM32_HEAP_LIMIT_2G)
    assert ok32.status == "ok" and ok32.fits and ok32.message is None

    near32 = check_wasm32_heap_fit(
        WASM32_HEAP_LIMIT_2G - 64 * 1024 * 1024, 0, limit_bytes=WASM32_HEAP_LIMIT_2G
    )
    assert near32.status == "near_limit" and near32.fits and near32.message is not None

    over32 = check_wasm32_heap_fit(WASM32_HEAP_LIMIT_2G + 1024, 0, limit_bytes=WASM32_HEAP_LIMIT_2G)
    assert over32.status == "exceeds_limit" and not over32.fits and over32.message is not None

    safe64 = check_wasm64_memory_pressure(2 * 1024**3, 1 * 1024**3, device_memory_gib=16.0)
    assert safe64.level == "safe" and safe64.message is None

    warn64 = check_wasm64_memory_pressure(6 * 1024**3, 0, device_memory_gib=8.0)
    assert warn64.level == "warn"

    crit64 = check_wasm64_memory_pressure(7 * 1024**3, 0, device_memory_gib=8.0)
    assert crit64.level == "critical"

    over64 = check_wasm64_memory_pressure(WASM64_HEAP_LIMIT + 1024, 0, device_memory_gib=64.0)
    assert over64.level == "exceeds_limit"

    unreported_high = check_wasm64_memory_pressure(5 * 1024**3, 0)
    assert unreported_high.level == "warn"


def test_memory_leak_tracker() -> None:
    tracker = MemoryLeakTracker()
    tracker.allocate("m1", "wasm", 100)
    tracker.allocate("g1", "gpu", 200)
    tracker.allocate("m1", "wasm", 150)  # violation: realloc without release
    snap = tracker.snapshot()
    assert snap.live_count == 2
    assert snap.live_bytes == 350
    assert snap.peak_bytes == 350
    assert snap.released_before_realloc_violations == 1
    assert snap.by_kind == {"wasm": 1, "sab": 0, "gpu": 1}

    assert tracker.release("m1") is True
    assert tracker.release("missing") is False
    assert tracker.release("g1") is True
    assert tracker.snapshot().live_bytes == 0


def test_opfs_quota_lru_resume_and_header_checks() -> None:
    assert format_bytes_human(512 * 1024) == "1 MiB"
    assert format_bytes_human(2 * 1024**3) == "2.00 GiB"

    unbounded = estimate_opfs_space(100, quota_bytes=None)
    assert unbounded.sufficient and math.isinf(unbounded.available)

    short = estimate_opfs_space(
        500 * 1024 * 1024,
        quota_bytes=1000 * 1024 * 1024,
        usage_bytes=700 * 1024 * 1024,
        headroom_bytes=64 * 1024 * 1024,
    )
    assert not short.sufficient
    assert short.deficit == 264 * 1024 * 1024
    assert short.message is not None and "OPFS storage short" in short.message

    candidates = (
        EvictionCandidate("oldest", 200, 100),
        EvictionCandidate("pinned", 500, 50),
        EvictionCandidate("middle", 300, 200),
        EvictionCandidate("newest", 400, 300),
    )
    plan = select_lru_evictions(candidates, 450, protect=("pinned",))
    assert [c.name for c in plan.evict] == ["oldest", "middle"]
    assert plan.reclaimed_bytes == 500
    assert plan.sufficient_after_eviction is True

    assert validate_partial_progress(begin=0, done=5, total=10, total_bytes=1000, model_file_size=500) is True
    assert validate_partial_progress(begin=0, done=11, total=10, total_bytes=1000, model_file_size=500) is False
    assert validate_partial_progress(begin=0, done=5, total=10, total_bytes=1000, model_file_size=1500) is False

    gguf_head = b"GGUF" + (3).to_bytes(4, "little") + b"\x01" * 16
    assert classify_checkpoint_header(gguf_head, 1024, 1024) == (True, None, "gguf")
    bad_gguf = b"GGUF" + (99).to_bytes(4, "little") + b"\x01" * 16
    ok_bad, reason_bad, fmt_bad = classify_checkpoint_header(bad_gguf, 1024, 1024)
    assert not ok_bad and fmt_bad == "gguf" and reason_bad == "invalid_gguf_version:99"
    assert classify_checkpoint_header(b"\x00" * 32, 1024, 1024)[1] == "zero_filled_header"


def test_predict_active_experts_tiebreak_determinism() -> None:
    logits = [0.5, 1.5, 1.5, 0.2, 2.0, 1.5]
    top = predict_active_experts(logits, top_k=3)
    assert top == ((4, 2.0), (1, 1.5), (2, 1.5))
    assert predict_active_experts([], top_k=2) == ()


def test_moe_active_expert_prefetch_hit_rate_and_memory_ceiling() -> None:
    slab = 100
    planner = MoEActiveExpertOpfsPlanner(budget_bytes=400)

    # Layer 0 uses experts 0 and 1, pinned during layer-0 forward
    assert planner.access(0, 0, slab, pinned=True) is False
    assert planner.access(0, 1, slab, pinned=True) is False
    assert planner.used_bytes == 200
    assert planner.pinned_bytes == 200

    # Prefetch schedule for layer 1 predicted from layer 0 router logits: top-3 = (2, 3, 4)
    # Budget is 400, 200 is pinned -> only 2 slabs (200 B) fit; 3rd must be dropped over budget
    schedule = planner.plan_prefetch(
        target_layer=1,
        router_logits=[0.1, 0.2, 5.0, 4.0, 3.0, 0.0],
        top_k=3,
        default_slab_bytes=slab,
        predicted_by_layer=0,
    )
    assert [(i.layer_idx, i.expert_idx) for i in schedule.scheduled] == [(1, 2), (1, 3)]
    assert schedule.dropped_over_budget == ((1, 4),)
    assert schedule.scheduled_bytes == 200
    assert schedule.projected_used_bytes == 400
    assert schedule.projected_used_bytes <= planner.budget_bytes
    # Non-mutating check
    assert planner.contains(1, 2) is False

    # Commit prefetch and verify strict budget ceiling
    planner.commit_prefetch(schedule)
    assert planner.used_bytes == 400
    assert planner.contains(1, 2) is True
    assert planner.contains(1, 3) is True

    # Layer 0 finishes -> unpin; layer 1 accesses (1, 2) and (1, 3) -> 2 prefetch hits!
    assert planner.unpin_layer(0) == 2
    assert planner.pinned_bytes == 0
    assert planner.access(1, 2, slab) is True
    assert planner.access(1, 3, slab) is True

    # Layer 2 prefetches (2, 0) and (2, 1), evicting LRU layer-0 slabs (0, 0) and (0, 1)
    sched2 = planner.plan_prefetch(
        target_layer=2,
        router_logits=[9.0, 8.0, 0.0, 0.0],
        top_k=2,
        default_slab_bytes=slab,
    )
    assert set(sched2.evict_before_fetch) == {(0, 0), (0, 1)}
    evicted = planner.commit_prefetch(sched2)
    assert set(evicted) == {(0, 0), (0, 1)}
    assert planner.used_bytes <= planner.budget_bytes

    # Layer 2 accesses (2, 0) -> prefetch hit; (2, 1) left unused and evicted by layer 3
    assert planner.access(2, 0, slab) is True
    assert planner.access(3, 5, slab) is False
    assert planner.access(3, 6, slab) is False
    assert planner.access(3, 7, slab) is False
    assert planner.used_bytes <= planner.budget_bytes

    tel = planner.telemetry()
    assert tel.hits == 3
    assert tel.misses == 5
    assert tel.prefetch_hits == 3
    assert tel.prefetch_misses == 1  # (2, 1) evicted before any hit
    assert tel.evictions == 5
    assert tel.used_bytes == 400
    assert tel.budget_bytes == 400
    assert pytest.approx(tel.hit_rate, rel=1e-6) == 3 / 8
    assert pytest.approx(tel.prefetch_hit_rate, rel=1e-6) == 3 / 4

    planner.reset()
    assert planner.used_bytes == 0
    assert planner.telemetry().hits == 0


def test_moe_planner_over_budget_and_pinned_errors() -> None:
    planner = MoEActiveExpertOpfsPlanner(budget_bytes=150)
    with pytest.raises(MemoryError, match="exceeds cache budget"):
        planner.admit(0, 0, 200)

    planner.admit(0, 0, 100, pinned=True)
    with pytest.raises(MemoryError, match="pinned/active usage"):
        planner.admit(0, 1, 100)
