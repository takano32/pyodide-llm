"""T3160.1.2: Tests for dynamic buffer offsets and indirect MoE dispatch in engine.gpu_tape."""
from __future__ import annotations

import json

import pytest
from engine.gpu_tape import (
    DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
    DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
    MOE_INDIRECT_DOWN_ACCUM_OFFSET,
    MOE_INDIRECT_GATE_UP_OFFSET,
    DispatchOp,
    align_buffer_offset,
    build_layer_tape,
    build_token_step_tape,
    plan_moe_dispatch_mode,
)


def test_align_buffer_offset_defaults_and_custom_power_of_two() -> None:
    assert DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT == 256
    assert DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT == 256
    assert align_buffer_offset(0) == 0
    assert align_buffer_offset(1) == 256
    assert align_buffer_offset(48) == 256
    assert align_buffer_offset(256) == 256
    assert align_buffer_offset(257) == 512
    assert align_buffer_offset(48, 64) == 64
    assert align_buffer_offset(65, 64) == 128
    with pytest.raises(ValueError, match="power of two"):
        align_buffer_offset(48, 100)


def test_plan_moe_dispatch_mode_and_fallbacks() -> None:
    indirect = plan_moe_dispatch_mode(8, prefer_indirect=True, indirect_supported=True, dynamic_offsets_supported=True)
    assert indirect["mode"] == "indirect"
    assert indirect["use_indirect"] is True
    assert indirect["use_dynamic_offsets"] is True
    assert indirect["uniform_offset_alignment"] == 256
    assert indirect["storage_offset_alignment"] == 256
    assert "fallback_reason" not in indirect

    unsupported = plan_moe_dispatch_mode(8, prefer_indirect=True, indirect_supported=False, dynamic_offsets_supported=False)
    assert unsupported["mode"] == "direct"
    assert unsupported["use_indirect"] is False
    assert unsupported["use_dynamic_offsets"] is False
    assert unsupported.get("fallback_reason") == "indirect_unsupported"

    disabled = plan_moe_dispatch_mode(8, prefer_indirect=False, indirect_supported=True, dynamic_offsets_supported=True)
    assert disabled["mode"] == "direct"
    assert disabled.get("fallback_reason") == "indirect_disabled"

    dense = plan_moe_dispatch_mode(0, prefer_indirect=True, indirect_supported=True)
    assert dense["mode"] == "direct"
    assert dense.get("fallback_reason") == "dense_layer"


def test_build_layer_tape_indirect_moe_and_dynamic_offsets() -> None:
    ops = build_layer_tape(
        layer=2,
        dim=256,
        hidden_dim=512,
        heads=4,
        kv_heads=2,
        head_dim=64,
        moe_experts=8,
        dynamic_offsets=True,
        indirect_moe=True,
        indirect_supported=True,
        dynamic_offsets_supported=True,
    )
    names = [o.op for o in ops]
    assert names == [
        "attn_norm",
        "qkv_proj",
        "rope",
        "attention",
        "o_proj",
        "ffn_norm",
        "moe_route",
        "moe_indirect_args",
        "moe_gate_up",
        "moe_ffn",
    ]
    for op in ops:
        assert op.has_dynamic_offset is True
        assert op.dynamic_offsets == [512]
        assert op.dynamic_offsets[0] % 256 == 0

    gate_up = next(o for o in ops if o.op == "moe_gate_up")
    down_accum = next(o for o in ops if o.op == "moe_ffn")
    assert gate_up.indirect is True
    assert gate_up.indirect_offset == MOE_INDIRECT_GATE_UP_OFFSET
    assert down_accum.indirect is True
    assert down_accum.indirect_offset == MOE_INDIRECT_DOWN_ACCUM_OFFSET


def test_build_token_step_tape_fallback_when_unsupported() -> None:
    tape = build_token_step_tape(
        layers=2,
        dim=128,
        hidden_dim=256,
        heads=4,
        kv_heads=2,
        head_dim=32,
        vocab=512,
        moe_experts=4,
        dynamic_offsets=True,
        indirect_moe=True,
        indirect_supported=False,
        dynamic_offsets_supported=False,
    )
    assert tape["layers"] == 2
    assert not any(o["op"] == "moe_indirect_args" for o in tape["ops"])
    assert not any(o["indirect"] for o in tape["ops"])
    assert not any(o["has_dynamic_offset"] for o in tape["ops"])
    assert json.loads(json.dumps(tape)) == tape


def test_dispatch_op_alignment_validation() -> None:
    with pytest.raises(ValueError, match="indirect_offset must be 4-byte aligned"):
        DispatchOp("moe_ffn", "moe_expert_down_accum", "ssss_u", 1, indirect=True, indirect_offset=2)
    with pytest.raises(ValueError, match="dynamic_offsets\\[0\\] must be 4-byte aligned"):
        DispatchOp("moe_route", "moe_router_topk", "sss_u", 1, has_dynamic_offset=True, dynamic_offsets=[10])
