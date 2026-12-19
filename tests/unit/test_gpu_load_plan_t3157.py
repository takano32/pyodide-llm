"""In-process unit & regression tests for engine.gpu_load_plan (T3157.3.1)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from engine.gpu_load_plan import (
    DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
    DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
    MAX_STAGING_BUCKET_BYTES,
    MIN_STAGING_BUCKET_BYTES,
    MOE_INDIRECT_DOWN_ACCUM_OFFSET,
    MOE_INDIRECT_GATE_UP_OFFSET,
    BindGroupEntryKey,
    JoinedMatrixSpec,
    PackingUploadSpec,
    bind_group_cache_key,
    bind_group_eviction_keys,
    compute_cache_hit_rate,
    format_gpu_scope_error,
    parse_workgroup_size,
    plan_block_buffers,
    plan_buffer_shards,
    plan_dynamic_uniform_slab_layout,
    plan_extension_dispatch_tape,
    plan_gpu_extensions,
    plan_joined_matrix_layout,
    plan_model_placement,
    plan_moe_dispatch_grid,
    plan_moe_layer_dispatch_tape,
    plan_moe_scratch_layout,
    plan_packing_upload_slice,
    resolve_moe_offset_alignments,
    select_moe_dispatch_mode,
    staging_bucket_size,
    staging_pool_eviction_decision,
    validate_moe_config,
    validate_workgroup_size_limits,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MiB = 1024 * 1024


def test_gpu_load_plan_placement_reexport() -> None:
    cpu = plan_model_placement(
        weight_bytes=100 * MiB,
        kv_bytes=10 * MiB,
        device_memory_gib=8.0,
        has_webgpu=False,
    )
    assert cpu["backend"] == "cpu"
    assert cpu["reason"] == "no_webgpu"

    gpu_alone = plan_model_placement(
        weight_bytes=512 * MiB,
        kv_bytes=64 * MiB,
        device_memory_gib=4.0,
        has_webgpu=True,
    )
    assert gpu_alone["backend"] == "webgpu"
    assert gpu_alone["gpu_alone"] is True


def test_plan_gpu_extensions_flags_and_lazy_chunk() -> None:
    empty = plan_gpu_extensions()
    assert empty["any_enabled"] is False
    assert empty["need_extended_chunk"] is False

    ergo = plan_gpu_extensions(moe_router="sigmoid")
    assert ergo["want_ergo_residual"] is True
    assert ergo["want_mxfp4"] is True
    assert ergo["any_enabled"] is True
    assert ergo["need_extended_chunk"] is False

    ext = plan_gpu_extensions(kinds=["mamba2", "rwkv7"])
    assert ext["want_mamba2"] is True
    assert ext["want_extended"] is True
    assert ext["need_extended_chunk"] is True


def test_plan_block_buffers_layout_and_alignment() -> None:
    plan = plan_block_buffers(
        batch=16,
        dim=256,
        heads=8,
        kv_heads=2,
        widest_head=32,
        hidden=1024,
        layers=4,
        attending_layers=3,
        angle_heads=(32, 16),
        has_local_angles=True,
        gated=True,
        parallel=True,
        direct=False,
        state_bytes=512,
        per_layer_width=64,
        min_storage_offset_alignment=256,
    )
    assert plan["x_bytes"] == 16 * 256 * 4
    assert plan["up_bytes"] == 16 * 1024 * 4
    assert plan["ffn_input_bytes"] == 16 * 256 * 4
    assert plan["angles_local_bytes"] == 16 * 16 * 4
    assert plan["readback_bytes"] == 2 * 3 * 16 * 64 * 2 + 512
    assert (plan["per_layer_stride"] * 64 * 4) % 256 == 0
    assert plan["per_layer_inputs_bytes"] == 4 * plan["per_layer_stride"] * 64 * 4
    assert plan["total_activation_bytes"] > plan["readback_bytes"]

    with pytest.raises(ValueError, match="divisible"):
        plan_block_buffers(
            batch=1,
            dim=30,
            heads=1,
            kv_heads=1,
            widest_head=30,
            hidden=30,
            layers=1,
            attending_layers=1,
            group_size=32,
        )


def test_plan_buffer_shards_invariants() -> None:
    assert plan_buffer_shards(
        rows=32000,
        row_bytes=2048,
        max_storage_buffer_binding_size=128 * MiB,
        max_buffer_size=256 * MiB,
    ) == [(0, 32000)]

    shards = plan_buffer_shards(
        rows=151_936,
        row_bytes=4096,
        max_storage_buffer_binding_size=128 * MiB,
        max_buffer_size=683 * MiB,
        min_storage_buffer_offset_alignment=256,
    )
    assert len(shards) >= 5
    expected_first = 0
    for first, count in shards:
        assert first == expected_first
        assert first % 64 == 0
        assert count * 4096 <= 128 * MiB
        expected_first += count
    assert expected_first == 151_936

    with pytest.raises(ValueError, match="more than a buffer"):
        plan_buffer_shards(
            rows=128,
            row_bytes=MiB,
            max_storage_buffer_binding_size=16 * MiB,
            max_buffer_size=16 * MiB,
        )


def test_plan_packing_upload_slice_parity() -> None:
    int8 = PackingUploadSpec("int8", gpu_row_bytes=256, stored_num=1, stored_den=1, scales_per_row=8, stored_scale_bytes=4)
    assert plan_packing_upload_slice(int8, first=4, rows=8, values_at=1000, scales_at=5000) == {
        "gpu_value_bytes": 8 * 256,
        "gpu_scale_bytes": 8 * 8 * 4,
        "stored_values_offset": 1000 + 4 * 256,
        "stored_values_bytes": 8 * 256,
        "stored_scales_offset": 5000 + 4 * 8 * 4,
        "stored_scales_bytes": 8 * 8 * 4,
    }

    binary = PackingUploadSpec("binary", gpu_row_bytes=64, stored_num=1, stored_den=2, scales_per_row=2, stored_scale_bytes=2)
    b_slice = plan_packing_upload_slice(binary, first=4, rows=8, values_at=1000, scales_at=5000)
    assert b_slice["gpu_value_bytes"] == 8 * 64
    assert b_slice["stored_values_bytes"] == 8 * 32
    assert b_slice["gpu_scale_bytes"] == 8 * 2 * 4
    assert b_slice["stored_scales_bytes"] == 8 * 2 * 2

    q4k = PackingUploadSpec("Q4_K", gpu_row_bytes=144, stored_num=1, stored_den=1, scales_per_row=0, stored_scale_bytes=0)
    q_slice = plan_packing_upload_slice(q4k, first=2, rows=4, values_at=1000, scales_at=0)
    assert q_slice["gpu_value_bytes"] == 4 * 144
    assert q_slice["gpu_scale_bytes"] == 0
    assert q_slice["stored_scales_bytes"] == 0


def test_plan_joined_matrix_layout() -> None:
    ok_layout = plan_joined_matrix_layout(
        {
            "qkv": [
                JoinedMatrixSpec("wq", rows=64, packing="int8", value_bytes=4096, scale_bytes=256),
                JoinedMatrixSpec("wk", rows=64, packing="int8", value_bytes=2048, scale_bytes=256),
                JoinedMatrixSpec("wv", rows=64, packing="int8", value_bytes=2048, scale_bytes=256),
            ]
        },
        max_buffer_bytes=16384,
        min_storage_buffer_offset_alignment=256,
    )
    assert ok_layout["ok"] is True
    assert ok_layout["homes"]["wq"] == ("qkv", 0, 0)
    assert ok_layout["homes"]["wk"] == ("qkv", 4096, 256)
    assert ok_layout["sizes"]["qkv"] == (8192, 768)

    bad_align = plan_joined_matrix_layout(
        {
            "qkv": [
                JoinedMatrixSpec("wq", rows=64, packing="int8", value_bytes=300, scale_bytes=0),
                JoinedMatrixSpec("wk", rows=64, packing="int8", value_bytes=300, scale_bytes=0),
            ]
        },
        max_buffer_bytes=16384,
        min_storage_buffer_offset_alignment=256,
    )
    assert bad_align["ok"] is False
    assert "binds a buffer" in bad_align.get("reason", "")

    bad_pack = plan_joined_matrix_layout(
        {
            "qkv": [
                JoinedMatrixSpec("wq", rows=64, packing="int8", value_bytes=512, scale_bytes=0),
                JoinedMatrixSpec("wk", rows=64, packing="Q4_K", value_bytes=512, scale_bytes=0),
            ]
        },
        max_buffer_bytes=16384,
    )
    assert bad_pack["ok"] is False


def test_moe_planning_validation_and_dispatch_tape() -> None:
    validate_moe_config(experts=8, top_k=2, expert_dim=256, dim=128, batch=4, swiglu_limit=7.0, swiglu_alpha=1.702)
    with pytest.raises(ValueError, match="exceeds experts"):
        validate_moe_config(experts=4, top_k=5, expert_dim=64, dim=64, batch=1)
    with pytest.raises(ValueError, match="finite"):
        validate_moe_config(experts=4, top_k=2, expert_dim=64, dim=64, batch=1, routed_scaling_factor=math.inf)

    scratch = plan_moe_scratch_layout(experts=8, top_k=2, expert_dim=256, dim=128, batch=4, shared=1, shared_dim=64)
    assert scratch["empty_bias_bytes"] == 32
    assert scratch["topk_bytes"] == 32
    assert scratch["hidden_bytes"] == 4 * 2 * 256 * 4
    assert scratch["out_bytes"] == 4 * 128 * 4
    assert scratch["shared_hidden_bytes"] == 4 * 64 * 4

    grid = plan_moe_dispatch_grid(experts=8, top_k=2, expert_dim=130, dim=65, batch=4, tokens=3)
    assert grid == {"router": (3, 1), "gate_up": (3, 6), "down_accum": (2, 3)}

    assert resolve_moe_offset_alignments(min_uniform_buffer_offset_alignment=64, min_storage_buffer_offset_alignment=300) == (
        64,
        DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
    )
    slab = plan_dynamic_uniform_slab_layout([32, 48, 12], min_alignment=DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT)
    assert slab == {"stride": 256, "offsets": [0, 256, 512], "total_bytes": 768}

    assert select_moe_dispatch_mode(prefer_indirect=True, has_indirect_fn=True, has_indirect_args_pass=True, has_indirect_buffer=True) == ("indirect", None)
    assert select_moe_dispatch_mode(prefer_indirect=False) == ("direct", "indirect_disabled")
    assert select_moe_dispatch_mode(has_indirect_fn=False) == ("direct", "indirect_unsupported")
    assert select_moe_dispatch_mode(has_indirect_args_pass=False) == ("direct", "missing_indirect_args_pass")
    assert select_moe_dispatch_mode(has_indirect_buffer=False) == ("direct", "missing_indirect_buffer")

    tape_ind = plan_moe_layer_dispatch_tape(
        layer=2,
        tokens=2,
        experts=8,
        top_k=2,
        expert_dim=128,
        dim=128,
        batch=4,
        shared=1,
        shared_dim=64,
        prefer_indirect=True,
        has_indirect_fn=True,
        dynamic_offsets=[512],
    )
    assert [op.op for op in tape_ind] == [
        "moe_router",
        "moe_indirect_args",
        "moe_gate_up",
        "moe_down_accum",
        "moe_shared_gate_up",
        "moe_shared_down_accum",
    ]
    assert tape_ind[2].indirect is True
    assert tape_ind[2].indirect_offset == MOE_INDIRECT_GATE_UP_OFFSET
    assert tape_ind[3].indirect is True
    assert tape_ind[3].indirect_offset == MOE_INDIRECT_DOWN_ACCUM_OFFSET


def test_extension_dispatch_tape_ordering() -> None:
    ops = plan_extension_dispatch_tape(
        layer=1,
        dim=256,
        heads=8,
        head_size=64,
        pos=127,
        sparse_block_size=32,
        sparse_index_heads=4,
        has_sparse_indexer_weights=True,
        gated_streams=4,
        has_hyper_connections=True,
        ngram_ple_dim=256,
        has_ergo_residual=True,
        kv_q8_attn=True,
        kv_q4_attn=True,
        kv_q4_quantize=True,
        kv_heads=2,
    )
    assert [op.op for op in ops] == [
        "sparse_indexer_project",
        "sparse_block_indexer",
        "sparse_flash_attn",
        "kv_q8_attn",
        "kv_q4_quantize",
        "kv_q4_attn",
        "gated_residual_mix",
        "hyper_connection_mix",
        "hyper_connection_combine",
        "ngram_ple_step",
        "ergo_per_dim_residual",
    ]
    assert ops[0].wg_x == 5
    assert ops[1].wg_x == 1
    assert ops[2].wg_y == 8


def test_pipeline_cache_policy_keys_eviction_and_limits() -> None:
    assert staging_bucket_size(1) == MIN_STAGING_BUCKET_BYTES
    assert staging_bucket_size(257) == 512
    assert staging_bucket_size(1000) == 1024
    assert staging_bucket_size(MAX_STAGING_BUCKET_BYTES + 512) >= MAX_STAGING_BUCKET_BYTES

    assert staging_pool_eviction_decision(capacity=256, bucket_len=0, pooled_bytes=0) == {"keep": True, "reason": "pooled"}
    assert staging_pool_eviction_decision(capacity=256, bucket_len=0, pooled_bytes=0, reusable=False)["reason"] == "non_reusable"
    assert staging_pool_eviction_decision(capacity=512, bucket_len=0, pooled_bytes=0, max_total_bytes=256)["reason"] == "exceeds_max_total"
    assert staging_pool_eviction_decision(capacity=256, bucket_len=2, pooled_bytes=0, max_per_bucket=2)["reason"] == "bucket_full"
    assert staging_pool_eviction_decision(capacity=256, bucket_len=0, pooled_bytes=512, max_total_bytes=512)["reason"] == "pool_full"

    k1 = bind_group_cache_key(1, [BindGroupEntryKey(0, 10, 0, 256)])
    k2 = bind_group_cache_key(1, [BindGroupEntryKey(0, 10, 256, 256)])
    assert k1 == "p1@g0|0:10@0:256"
    assert k1 != k2

    assert bind_group_eviction_keys(["a", "b"], max_entries=3) == []
    assert bind_group_eviction_keys(["a", "b"], max_entries=2) == ["a"]
    assert bind_group_eviction_keys(["a", "b", "c"], max_entries=2) == ["a", "b"]

    assert compute_cache_hit_rate(0, 0) == 0.0
    assert compute_cache_hit_rate(3, 1) == pytest.approx(0.75)

    wgsl = """
    // @workgroup_size(999)
    override WG_X: u32 = 64u;
    @compute @workgroup_size(WG_X, 2, 1)
    fn main() {}
    """
    assert parse_workgroup_size(wgsl) == {"x": 64, "y": 2, "z": 1, "invocations": 128}
    assert parse_workgroup_size(wgsl, {"WG_X": 32}) == {"x": 32, "y": 2, "z": 1, "invocations": 64}
    with pytest.raises(ValueError, match="maxComputeWorkgroupSizeX"):
        validate_workgroup_size_limits(wgsl, {"maxComputeWorkgroupSizeX": 32}, label="demo")
    with pytest.raises(ValueError, match="maxComputeInvocationsPerWorkgroup"):
        validate_workgroup_size_limits(wgsl, {"maxComputeInvocationsPerWorkgroup": 64}, label="demo")

    assert format_gpu_scope_error("op", None, None) is None
    assert format_gpu_scope_error("op", "bad bind", "no mem") == "op: [WebGPU validation]: bad bind; [WebGPU out-of-memory]: no mem"


def test_gpu_load_plan_static_hygiene() -> None:
    src = (REPO_ROOT / "src" / "python" / "engine" / "gpu_load_plan.py").read_text(encoding="utf-8")
    assert "# pyright: ignore" not in src
    assert "# noqa" not in src
    assert "\nassert " not in src
