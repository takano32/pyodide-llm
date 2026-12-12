"""Unit tests for T1410 GitHub Actions cache pruning planner."""

from __future__ import annotations

from scripts.prune_ci_caches import CacheEntry, format_prune_plan_markdown, plan_cache_pruning

MIB = 1024 * 1024


def test_prunes_obsolete_models_v1_v2_and_legacy_entries() -> None:
    entries = [
        CacheEntry(1, "models-v1-Linux-abc", 400 * MIB, "2026-10-01T00:00:00Z", "2026-10-01T00:00:00Z"),
        CacheEntry(2, "models-v2-Linux-def", 500 * MIB, "2026-11-01T00:00:00Z", "2026-11-01T00:00:00Z"),
        CacheEntry(3, "models-Linux-old", 300 * MIB, "2026-09-01T00:00:00Z", "2026-09-01T00:00:00Z"),
        CacheEntry(4, "models-v3-Linux-cur", 450 * MIB, "2026-12-10T00:00:00Z", "2026-12-10T00:00:00Z"),
        CacheEntry(5, "kernels-Linux-cur", 2 * MIB, "2026-12-10T00:00:00Z", "2026-12-10T00:00:00Z"),
    ]
    plan = plan_cache_pruning(entries)
    assert [e.cache_id for e in plan.to_delete] == [1, 2, 3]
    assert [e.cache_id for e in plan.to_keep] == [5, 4] or {e.cache_id for e in plan.to_keep} == {4, 5}
    assert plan.reclaimed_bytes == 1200 * MIB
    assert plan.total_after_bytes == 452 * MIB


def test_evicts_oldest_active_entries_above_soft_cap_preserving_newest_per_family() -> None:
    entries = [
        CacheEntry(10, "models-v3-Linux-old1", 3000 * MIB, "2026-12-01T00:00:00Z", "2026-12-01T00:00:00Z"),
        CacheEntry(11, "models-v3-Linux-old2", 3000 * MIB, "2026-12-05T00:00:00Z", "2026-12-05T00:00:00Z"),
        CacheEntry(12, "models-v3-Linux-new", 3000 * MIB, "2026-12-12T00:00:00Z", "2026-12-12T00:00:00Z"),
        CacheEntry(20, "naga-cli-Linux-31.0.1", 100 * MIB, "2026-11-20T00:00:00Z", "2026-11-20T00:00:00Z"),
    ]
    plan = plan_cache_pruning(entries, soft_cap_bytes=4000 * MIB, min_keep_per_family=1)
    assert {e.cache_id for e in plan.to_delete} == {10, 11}
    assert {e.cache_id for e in plan.to_keep} == {12, 20}
    md = format_prune_plan_markdown(plan, applied=False)
    assert "DRY-RUN" in md
    assert "models-v3-Linux-old1" in md
