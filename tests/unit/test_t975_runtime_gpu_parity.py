"""T975.2: Unified pytest suite for runtime, worker, and GPU planning/contract invariants."""
from __future__ import annotations

from engine.forward_plan import plan_gpu_fit, plan_memory_footprint, plan_thread_splits
from engine.gpu_plan import select_gpu_pipelines
from engine.gpu_tape import build_token_step_tape
from engine.storage_plan import plan_kept_placement
from engine.worker_rpc import WorkerRpcController


def test_t975_2_end_to_end_runtime_worker_gpu_planning_pipeline() -> None:
    header = [512, 1024, 4, 8, 4, 32000, 1024]
    mem = plan_memory_footprint(header, half_kv=True)
    fit = plan_gpu_fit(
        100_000_000,
        mem["kv_total_bytes"],
        max_buffer_size=512_000_000,
        max_storage_binding=128_000_000,
        vram_budget=400_000_000,
    )
    assert fit["fits_alone"] is True

    splits = plan_thread_splits(header[0], threads=4, align=16)
    assert sum(b - a for a, b in splits) == header[0]

    placement = plan_kept_placement(
        model_bytes=100_000_000,
        opfs_available=True,
        cache_available=True,
        quota_remaining=500_000_000,
    )
    assert placement.backend == "opfs"

    pipes = select_gpu_pipelines(dp4a=True, subgroups=True)
    tape = build_token_step_tape(
        layers=header[2],
        dim=header[0],
        hidden_dim=header[1],
        heads=header[3],
        kv_heads=header[4],
        head_dim=header[0] // header[3],
        vocab=header[5],
        dp4a=True,
    )
    assert "fused_dp4a_matvec" in pipes["pipelines"]
    assert tape["op_count"] > 10

    rpc = WorkerRpcController()
    rpc.register("load", lambda _m, ep: {"type": "ready", "ok": rpc.lifecycle.mark_ready(ep)})
    assert rpc.dispatch({"type": "load", "model": {"id": "smoke"}})["ok"] is True
