"""tests/unit/test_engine_forward_plan_resilience.py (T1623): Resilience & boundary tests for engine.forward_plan."""

from __future__ import annotations

from typing import Any

import pytest
from engine.forward_plan import (
    ALIGN_BYTES,
    GPU_RECOVERY_MAX_RETRIES,
    MAX_PLAN_LAYERS,
    MAX_PLAN_SEQ_LEN,
    MIN_HYBRID_STORAGE_BINDING_BYTES,
    GpuRecoveryPlanner,
    architecture_of,
    plan_gpu_fit,
    plan_memory_footprint,
    plan_thread_splits,
    sizes_of_form,
)

VALID_HEADER = (512, 1024, 8, 8, 4, 32000, 2048)


def test_architecture_of_valid_fallback_and_malformed() -> None:
    llama = architecture_of("llama")
    assert llama["rope"] is True
    assert llama["gatedFfn"] is True
    # Unknown non-empty string falls back to llama descriptor
    assert architecture_of("unknown-arch-name") == llama

    for bad_arch in ("", "   ", None, 123):
        with pytest.raises(ValueError, match="arch"):
            architecture_of(bad_arch)  # type: ignore[arg-type]


def test_sizes_of_form_valid_untied_moe_and_double() -> None:
    untied = (512, 1024, 8, 8, 4, -32000, 2048)
    sz = sizes_of_form(untied, {"arch": "llama", "double": [0, 1], "moe": {"expert_dim": 2500, "shared_dim": 1500}})
    assert sz["vocab"] == 32000
    assert sz["hidden"] == 2500
    assert sz["head_dim"] == 64
    assert sz["kv_dim"] == 256


@pytest.mark.parametrize(
    ("header", "form", "match"),
    [
        (None, None, "7-int sequence"),
        ("1234567", None, "7-int sequence"),
        ([512, 1024, 8], None, "Expected 7-int header"),
        ([0, 1024, 8, 8, 4, 32000, 2048], None, "dim"),
        ([-512, 1024, 8, 8, 4, 32000, 2048], None, "dim"),
        ([True, 1024, 8, 8, 4, 32000, 2048], None, "bool"),
        ([512, 0, 8, 8, 4, 32000, 2048], None, "hidden_dim"),
        ([512, 1024, 0, 8, 4, 32000, 2048], None, "n_layers"),
        ([512, 1024, MAX_PLAN_LAYERS + 1, 8, 4, 32000, 2048], None, "n_layers"),
        ([512, 1024, 8, 0, 4, 32000, 2048], None, "n_heads"),
        ([512, 1024, 8, 8, 0, 32000, 2048], None, "n_kv_heads"),
        ([512, 1024, 8, 8, 4, 0, 2048], None, "vocab"),
        ([512, 1024, 8, 8, 4, 32000, 0], None, "seq_len"),
        ([512, 1024, 8, 8, 4, 32000, MAX_PLAN_SEQ_LEN + 1], None, "seq_len"),
        ([4, 1024, 8, 8, 4, 32000, 2048], None, "Derived head_dim"),
        ([512, 1024, 8, 8, 4, 32000, float("nan")], None, "integer"),
        (VALID_HEADER, "not-a-dict", "mapping"),
        (VALID_HEADER, {"arch": ""}, "form.arch"),
        (VALID_HEADER, {"head_dim": 0}, "head_dim"),
        (VALID_HEADER, {"head_dim": True}, "head_dim"),
        (VALID_HEADER, {"moe": "invalid"}, "form.moe"),
        (VALID_HEADER, {"moe": {"expert_dim": -1}}, "expert_dim"),
    ],
)
def test_sizes_of_form_rejects_malformed_and_out_of_bounds_inputs(header: Any, form: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sizes_of_form(header, form)


def test_plan_memory_footprint_valid_and_guards() -> None:
    f16 = plan_memory_footprint(VALID_HEADER, half_kv=True, max_seq_len=1024)
    f32 = plan_memory_footprint(VALID_HEADER, half_kv=False, max_seq_len=1024)
    assert f32["kv_total_bytes"] == 2 * f16["kv_total_bytes"]
    assert f16["scratch_bytes"] % ALIGN_BYTES == 0
    assert f16["total_runtime_bytes"] == f16["kv_total_bytes"] + f16["scratch_bytes"]

    with pytest.raises(ValueError, match="half_kv"):
        plan_memory_footprint(VALID_HEADER, half_kv=1)  # type: ignore[arg-type]

    for bad_seq in (0, -16, True, MAX_PLAN_SEQ_LEN + 1, float("inf")):
        with pytest.raises(ValueError, match="max_seq_len"):
            plan_memory_footprint(VALID_HEADER, max_seq_len=bad_seq)  # type: ignore[arg-type]


def test_plan_thread_splits_boundaries_and_guards() -> None:
    assert plan_thread_splits(0, 4) == []
    assert plan_thread_splits(-10, 4) == []
    assert plan_thread_splits(10, 0) == []
    assert plan_thread_splits(10, -2) == []
    assert plan_thread_splits(3, 8, align=4) == [(0, 3)]

    splits = plan_thread_splits(100, 4, align=8)
    assert splits[0][0] == 0
    assert splits[-1][1] == 100
    assert all(b > a for a, b in splits)
    assert all(splits[i][1] == splits[i + 1][0] for i in range(len(splits) - 1))

    for bad_align in (0, -4, True, 2.5):
        with pytest.raises(ValueError, match="align"):
            plan_thread_splits(100, 4, align=bad_align)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="rows"):
        plan_thread_splits(True, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threads"):
        plan_thread_splits(100, False)  # type: ignore[arg-type]


def test_plan_gpu_fit_modes_and_negative_guards() -> None:
    # No WebGPU limits -> cpu
    assert plan_gpu_fit(100, 50, max_buffer_size=0, max_storage_binding=100, vram_budget=1000)["mode"] == "cpu"
    assert plan_gpu_fit(100, 50, max_buffer_size=1000, max_storage_binding=0, vram_budget=1000)["mode"] == "cpu"
    assert plan_gpu_fit(100, 50, max_buffer_size=1000, max_storage_binding=100, vram_budget=0)["mode"] == "cpu"

    # Fits alone
    alone = plan_gpu_fit(500, 200, max_buffer_size=500, max_storage_binding=128, vram_budget=700)
    assert alone == {"mode": "gpu-alone", "fits_alone": True, "reason": "fits_vram_budget"}

    # Hybrid fallback when model exceeds vram_budget but kv fits and storage binding >= 16 MiB
    hybrid = plan_gpu_fit(
        900,
        200,
        max_buffer_size=1000,
        max_storage_binding=MIN_HYBRID_STORAGE_BINDING_BYTES,
        vram_budget=500,
    )
    assert hybrid == {"mode": "gpu-hybrid", "fits_alone": False, "reason": "exceeds_alone_budget"}

    # Insufficient VRAM even for hybrid
    cpu = plan_gpu_fit(
        900,
        600,
        max_buffer_size=1000,
        max_storage_binding=MIN_HYBRID_STORAGE_BINDING_BYTES,
        vram_budget=500,
    )
    assert cpu == {"mode": "cpu", "fits_alone": False, "reason": "insufficient_vram"}

    # Negative or bool memory sizes are rejected
    with pytest.raises(ValueError, match="model_bytes"):
        plan_gpu_fit(-1, 0, max_buffer_size=1000, max_storage_binding=1000, vram_budget=1000)
    with pytest.raises(ValueError, match="kv_bytes"):
        plan_gpu_fit(100, -1, max_buffer_size=1000, max_storage_binding=1000, vram_budget=1000)
    with pytest.raises(ValueError, match="vram_budget"):
        plan_gpu_fit(100, 100, max_buffer_size=1000, max_storage_binding=1000, vram_budget=True)  # type: ignore[arg-type]


def test_gpu_recovery_planner_transitions_reset_and_guards() -> None:
    planner = GpuRecoveryPlanner()
    assert planner.max_retries == GPU_RECOVERY_MAX_RETRIES
    assert planner.on_device_lost("oom") == {"action": "retry-gpu", "retries": 1, "reason": "oom"}
    assert planner.on_device_lost("reset") == {"action": "retry-gpu", "retries": 2, "reason": "reset"}
    assert planner.on_device_lost("fatal") == {"action": "fallback-cpu", "retries": 2, "reason": "fatal"}
    assert planner.fell_back_to_cpu is True

    planner.reset()
    assert planner.retries == 0
    assert planner.fell_back_to_cpu is False
    assert planner.on_device_lost("after-reset")["action"] == "retry-gpu"

    # Zero max_retries falls back immediately
    zero = GpuRecoveryPlanner(max_retries=0)
    assert zero.on_device_lost("oom")["action"] == "fallback-cpu"

    with pytest.raises(ValueError, match="max_retries"):
        GpuRecoveryPlanner(max_retries=-1)
    with pytest.raises(ValueError, match="retries"):
        GpuRecoveryPlanner(retries=-1)
    with pytest.raises(ValueError, match="fell_back_to_cpu"):
        GpuRecoveryPlanner(fell_back_to_cpu=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reason"):
        planner.on_device_lost(123)  # type: ignore[arg-type]
