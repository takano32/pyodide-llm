"""T971 verification: storage_plan, worker_state, and worker_rpc Python SSOT."""
from __future__ import annotations

from engine.storage_plan import (
    UPDATED_MESSAGE,
    classify_failure,
    classify_model_source_kind,
    find_expired_partials,
    is_of_this_build,
    plan_kept_placement,
)
from engine.worker_state import (
    HF_PART_BYTES,
    HF_SMALL_PART_BYTES,
    KvSnapshotBudget,
    LoadLifecycle,
    plan_range_chunks,
    worth_retrying_status,
)
from engine.worker_rpc import WorkerRpcController


def test_t971_1_storage_placement_expiry_and_failure() -> None:
    assert "Reload the page" in UPDATED_MESSAGE
    assert is_of_this_build("https://example.com/_astro/app.123.js", "https://example.com") is True
    assert is_of_this_build("https://other.com/_astro/app.123.js", "https://example.com") is False

    assert classify_failure(status=503)["retryable"] is True
    assert classify_failure(status=404)["kind"] == "refused"
    assert classify_failure(message="WebAssembly out of memory")["kind"] == "memory"

    fit = plan_kept_placement(model_bytes=100, opfs_available=True, cache_available=True, quota_remaining=200)
    assert fit.backend == "opfs" and fit.evict_keys == ()

    evict = plan_kept_placement(
        model_bytes=150,
        opfs_available=True,
        cache_available=True,
        quota_remaining=50,
        existing_entries=[
            {"key": "old", "bytes": 120, "last_used_ms": 10},
            {"key": "new", "bytes": 80, "last_used_ms": 20},
        ],
    )
    assert evict.backend == "opfs" and evict.evict_keys == ("old",)

    expired = find_expired_partials([{"key": "a", "updated_ms": 100}, {"key": "b", "updated_ms": 900}], now_ms=1000, ttl_ms=500)
    assert expired == ["a"]
    assert classify_model_source_kind({"hf": {"repo": "org/m"}}) == "huggingface"
    assert classify_model_source_kind({"translation": True}) == "translation"


def test_t971_2_worker_state_ranges_lifecycle_and_kv_budget() -> None:
    assert worth_retrying_status(502) is True
    assert worth_retrying_status(404) is False

    slow_chunks = plan_range_chunks(20 * 1024 * 1024, bytes_per_second=1e6)
    assert slow_chunks[0] == (0, HF_SMALL_PART_BYTES)
    fast_chunks = plan_range_chunks(20 * 1024 * 1024, bytes_per_second=10e6)
    assert fast_chunks[0] == (0, HF_PART_BYTES)

    lc = LoadLifecycle()
    ep1 = lc.begin_load("m1")
    ep2 = lc.begin_load("m2")
    assert lc.mark_ready(ep1) is False
    assert lc.mark_ready(ep2) is True
    lc.record_timing("download", 123.4)
    assert lc.timings_ms["download"] == 123.4

    kv = KvSnapshotBudget(max_bytes=100)
    assert kv.admit("s1", 60) == []
    assert kv.admit("s2", 60) == ["s1"]
    assert kv.total_bytes() == 60


def test_t971_3_worker_rpc_controller() -> None:
    rpc = WorkerRpcController()
    assert rpc.dispatch({"type": "bogus"})["type"] == "error"
    assert rpc.dispatch({"type": "generate"})["type"] == "error"

    def on_load(msg, epoch):
        rpc.lifecycle.mark_ready(epoch)
        return {"type": "ready", "load": epoch}

    def on_gen(msg, epoch):
        return {"type": "done", "epoch": epoch, "prompt": msg.get("prompt")}

    rpc.register("load", on_load)
    rpc.register("generate", on_gen)
    assert rpc.dispatch({"type": "load", "model": {"id": "tiny"}})["type"] == "ready"
    res = rpc.dispatch({"type": "generate", "prompt": "hi"})
    assert res["type"] == "done" and res["prompt"] == "hi"
    assert rpc.dispatch({"type": "stop"})["type"] == "stopped"
