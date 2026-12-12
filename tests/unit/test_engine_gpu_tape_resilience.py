"""T1629: Resilience, type-guard, and WebGPU boundary tests for engine.gpu_tape."""
from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError, asdict
from typing import Any

import numpy as np
import pytest
from engine.gpu_tape import (
    MAX_LAYERS,
    MAX_MOE_EXPERTS,
    MAX_WORKGROUPS_PER_DIMENSION,
    WORKGROUP_SIZE,
    DispatchOp,
    _ceil_div,
    build_layer_tape,
    build_token_step_tape,
)


def _valid_layer_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "layer": 0,
        "dim": 512,
        "hidden_dim": 1024,
        "heads": 8,
        "kv_heads": 4,
        "head_dim": 64,
    }
    base.update(overrides)
    return base


def _valid_token_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "layers": 2,
        "dim": 512,
        "hidden_dim": 1024,
        "heads": 8,
        "kv_heads": 4,
        "head_dim": 64,
        "vocab": 32_000,
    }
    base.update(overrides)
    return base


class TestNormalPaths:
    def test_dense_layer_tape_standard_and_dp4a(self) -> None:
        ops = build_layer_tape(**_valid_layer_kwargs(layer=3, dp4a=False))
        assert [o.op for o in ops] == [
            "attn_norm",
            "qkv_proj",
            "rope",
            "attention",
            "o_proj",
            "ffn_norm",
            "ffn_gate_up",
            "ffn_act",
            "ffn_down",
        ]
        assert all(o.layer == 3 for o in ops)
        assert ops[1].pipeline == "fused_matvec"
        # qkv_elements = 512 + 2 * 4 * 64 = 1024 -> 1024 / 64 = 16
        assert ops[1].wg_x == 16
        assert ops[2].wg_x == 8
        assert ops[3].wg_x == 8
        assert ops[4].wg_x == 8
        assert ops[6].wg_x == 16
        assert ops[7].wg_x == 16
        assert ops[8].wg_x == 8

        ops_dp4a = build_layer_tape(**_valid_layer_kwargs(layer=0, dp4a=True))
        for idx in (1, 4, 6, 8):
            assert ops_dp4a[idx].pipeline == "fused_dp4a_matvec"

    def test_moe_and_conv_layer_variants(self) -> None:
        moe_ops = build_layer_tape(**_valid_layer_kwargs(moe_experts=8))
        assert [o.op for o in moe_ops] == [
            "attn_norm",
            "qkv_proj",
            "rope",
            "attention",
            "o_proj",
            "ffn_norm",
            "moe_route",
            "moe_ffn",
        ]
        assert moe_ops[-2].pipeline == "moe_router_topk"
        assert moe_ops[-1].pipeline == "moe_expert_down_accum"

        conv_ops = build_layer_tape(**_valid_layer_kwargs(conv_layer=True))
        assert [o.op for o in conv_ops] == [
            "attn_norm",
            "short_conv",
            "ffn_norm",
            "ffn_gate_up",
            "ffn_act",
            "ffn_down",
        ]

        conv_moe_ops = build_layer_tape(**_valid_layer_kwargs(conv_layer=True, moe_experts=4))
        assert [o.op for o in conv_moe_ops] == [
            "attn_norm",
            "short_conv",
            "ffn_norm",
            "moe_route",
            "moe_ffn",
        ]

    def test_non_multiple_dimensions_and_decoupled_head_dim(self) -> None:
        # Gemma-2 / Qwen-3 style: heads * head_dim != dim, plus odd dims
        ops = build_layer_tape(
            layer=0,
            dim=65,
            hidden_dim=129,
            heads=8,
            kv_heads=2,
            head_dim=128,
        )
        by_op = {o.op: o for o in ops}
        assert by_op["o_proj"].wg_x == 2
        assert by_op["ffn_gate_up"].wg_x == 3
        # qkv = 65 + 2 * 2 * 128 = 577 -> ceil(577 / 64) = 10
        assert by_op["qkv_proj"].wg_x == 10

    def test_token_step_tape_determinism_and_json_roundtrip(self) -> None:
        tape1 = build_token_step_tape(**_valid_token_kwargs(vocab=128_256))
        tape2 = build_token_step_tape(**_valid_token_kwargs(vocab=128_256))
        assert tape1 == tape2
        assert tape1["version"] == 1
        assert tape1["layers"] == 2
        assert tape1["op_count"] == len(tape1["ops"]) == 1 + 2 * 9 + 3
        assert tape1["ops"][0]["layer"] == -1
        assert tape1["ops"][-1]["op"] == "sample"
        assert tape1["ops"][-2]["wg_x"] == math.ceil(128_256 / WORKGROUP_SIZE)
        # Fully JSON-serializable
        encoded = json.dumps(tape1)
        assert json.loads(encoded) == tape1

    def test_numpy_integer_inputs_coerced_to_native_int(self) -> None:
        tape = build_token_step_tape(
            layers=np.int32(2),  # type: ignore[arg-type]
            dim=np.int64(256),  # type: ignore[arg-type]
            hidden_dim=np.int64(512),  # type: ignore[arg-type]
            heads=np.int32(4),  # type: ignore[arg-type]
            kv_heads=np.int32(2),  # type: ignore[arg-type]
            head_dim=np.int32(64),  # type: ignore[arg-type]
            vocab=np.int64(1024),  # type: ignore[arg-type]
        )
        assert type(tape["layers"]) is int
        assert all(type(op["wg_x"]) is int and type(op["layer"]) is int for op in tape["ops"])
        json.dumps(tape)

    def test_dispatch_op_to_dict_matches_asdict(self) -> None:
        op = DispatchOp("embed", "embed", "ss_u", 8, 2, 1, -1)
        assert op.to_dict() == asdict(op)


class TestDispatchOpGuards:
    def test_dispatch_op_is_frozen(self) -> None:
        op = DispatchOp("embed", "embed", "ss_u", 1)
        with pytest.raises(FrozenInstanceError):
            op.wg_x = 2  # type: ignore[misc]

    @pytest.mark.parametrize("field", ["op", "pipeline", "layout_key"])
    @pytest.mark.parametrize("bad_str", ["", "   ", "\t\n"])
    def test_rejects_empty_or_whitespace_strings(self, field: str, bad_str: str) -> None:
        kwargs: dict[str, Any] = {"op": "embed", "pipeline": "embed", "layout_key": "ss_u", "wg_x": 1}
        kwargs[field] = bad_str
        with pytest.raises(ValueError, match="non-empty"):
            DispatchOp(**kwargs)

    @pytest.mark.parametrize("field", ["op", "pipeline", "layout_key"])
    @pytest.mark.parametrize("bad_val", [None, 123, b"embed", ["embed"]])
    def test_rejects_non_string_identifiers(self, field: str, bad_val: Any) -> None:
        kwargs: dict[str, Any] = {"op": "embed", "pipeline": "embed", "layout_key": "ss_u", "wg_x": 1}
        kwargs[field] = bad_val
        with pytest.raises(TypeError, match="must be a str"):
            DispatchOp(**kwargs)

    @pytest.mark.parametrize("field", ["wg_x", "wg_y", "wg_z"])
    @pytest.mark.parametrize("bad_wg", [0, -1, -100, MAX_WORKGROUPS_PER_DIMENSION + 1])
    def test_rejects_out_of_range_workgroups(self, field: str, bad_wg: int) -> None:
        kwargs: dict[str, Any] = {"op": "embed", "pipeline": "embed", "layout_key": "ss_u", "wg_x": 1}
        kwargs[field] = bad_wg
        with pytest.raises(ValueError):
            DispatchOp(**kwargs)

    @pytest.mark.parametrize("bad_layer", [-2, -100, MAX_LAYERS])
    def test_rejects_out_of_range_layer(self, bad_layer: int) -> None:
        with pytest.raises(ValueError):
            DispatchOp("embed", "embed", "ss_u", 1, layer=bad_layer)

    @pytest.mark.parametrize("bad_nonfinite", [float("nan"), float("inf"), float("-inf"), np.float64("nan")])
    def test_rejects_nonfinite_workgroup(self, bad_nonfinite: Any) -> None:
        with pytest.raises(ValueError, match="finite"):
            DispatchOp("embed", "embed", "ss_u", bad_nonfinite)

    @pytest.mark.parametrize("bad_type", [True, False, 1.0, 1.5, "1", None])
    def test_rejects_wrong_type_workgroup(self, bad_type: Any) -> None:
        with pytest.raises(TypeError, match="must be an int"):
            DispatchOp("embed", "embed", "ss_u", bad_type)


class TestAbnormalInputsAndBoundaries:
    @pytest.mark.parametrize("param", ["dim", "hidden_dim", "heads", "kv_heads", "head_dim"])
    @pytest.mark.parametrize("bad_val", [0, -1, -64])
    def test_layer_tape_rejects_non_positive_dims(self, param: str, bad_val: int) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            build_layer_tape(**_valid_layer_kwargs(**{param: bad_val}))

    @pytest.mark.parametrize("bad_layer", [-1, -5, MAX_LAYERS])
    def test_layer_tape_rejects_invalid_layer_index(self, bad_layer: int) -> None:
        with pytest.raises(ValueError):
            build_layer_tape(**_valid_layer_kwargs(layer=bad_layer))

    @pytest.mark.parametrize("bad_experts", [-1, MAX_MOE_EXPERTS + 1])
    def test_layer_tape_rejects_invalid_moe_experts(self, bad_experts: int) -> None:
        with pytest.raises(ValueError):
            build_layer_tape(**_valid_layer_kwargs(moe_experts=bad_experts))

    def test_layer_tape_rejects_invalid_gqa_head_ratios(self) -> None:
        with pytest.raises(ValueError, match="kv_heads"):
            build_layer_tape(**_valid_layer_kwargs(heads=4, kv_heads=8))
        with pytest.raises(ValueError, match="divisible"):
            build_layer_tape(**_valid_layer_kwargs(heads=8, kv_heads=3))

    @pytest.mark.parametrize("param", ["layer", "dim", "hidden_dim", "heads", "kv_heads", "head_dim", "moe_experts"])
    @pytest.mark.parametrize("bad_val", [True, False, 4.0, "4", None])
    def test_layer_tape_rejects_wrong_int_types(self, param: str, bad_val: Any) -> None:
        with pytest.raises(TypeError, match="must be an int"):
            build_layer_tape(**_valid_layer_kwargs(**{param: bad_val}))

    @pytest.mark.parametrize("param", ["layer", "dim", "hidden_dim", "heads", "kv_heads", "head_dim", "moe_experts"])
    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), np.float32("inf")])
    def test_layer_tape_rejects_nan_inf(self, param: str, bad_val: Any) -> None:
        with pytest.raises(ValueError, match="finite"):
            build_layer_tape(**_valid_layer_kwargs(**{param: bad_val}))

    @pytest.mark.parametrize("flag", ["dp4a", "conv_layer"])
    @pytest.mark.parametrize("bad_flag", [0, 1, "false", "true", None])
    def test_layer_tape_rejects_non_bool_flags(self, flag: str, bad_flag: Any) -> None:
        with pytest.raises(TypeError, match="must be a bool"):
            build_layer_tape(**_valid_layer_kwargs(**{flag: bad_flag}))

    @pytest.mark.parametrize("param", ["layers", "vocab"])
    @pytest.mark.parametrize("bad_val", [0, -1, -10])
    def test_token_step_tape_rejects_non_positive_layers_and_vocab(self, param: str, bad_val: int) -> None:
        with pytest.raises(ValueError, match=">= 1"):
            build_token_step_tape(**_valid_token_kwargs(**{param: bad_val}))

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_token_step_tape_rejects_nan_inf_vocab_and_layers(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            build_token_step_tape(**_valid_token_kwargs(vocab=bad_val))
        with pytest.raises(ValueError, match="finite"):
            build_token_step_tape(**_valid_token_kwargs(layers=bad_val))

    def test_webgpu_workgroup_upper_boundaries(self) -> None:
        max_elems = MAX_WORKGROUPS_PER_DIMENSION * WORKGROUP_SIZE

        # Exact max vocab succeeds
        tape = build_token_step_tape(**_valid_token_kwargs(layers=1, vocab=max_elems))
        assert tape["ops"][-2]["wg_x"] == MAX_WORKGROUPS_PER_DIMENSION

        # 1 element over max vocab fails
        with pytest.raises(ValueError, match="exceeding WebGPU limit"):
            build_token_step_tape(**_valid_token_kwargs(layers=1, vocab=max_elems + 1))

        # 1 element over max hidden_dim fails
        with pytest.raises(ValueError, match="exceeding WebGPU limit"):
            build_layer_tape(**_valid_layer_kwargs(hidden_dim=max_elems + 1))

        # qkv_proj overflow: dim + 2 * kv_heads * head_dim exceeds max_elems
        with pytest.raises(ValueError, match="qkv_proj"):
            build_layer_tape(
                layer=0,
                dim=max_elems,
                hidden_dim=64,
                heads=1,
                kv_heads=1,
                head_dim=1,
            )

        # heads > MAX_WORKGROUPS_PER_DIMENSION fails
        with pytest.raises(ValueError, match="<= 65535"):
            build_layer_tape(**_valid_layer_kwargs(heads=MAX_WORKGROUPS_PER_DIMENSION + 1, kv_heads=1))

    def test_layer_count_upper_boundary(self) -> None:
        tape = build_token_step_tape(**_valid_token_kwargs(layers=MAX_LAYERS))
        assert tape["layers"] == MAX_LAYERS
        assert tape["op_count"] == 1 + MAX_LAYERS * 9 + 3

        with pytest.raises(ValueError, match=f"<= {MAX_LAYERS}"):
            build_token_step_tape(**_valid_token_kwargs(layers=MAX_LAYERS + 1))

    def test_ceil_div_boundaries(self) -> None:
        assert _ceil_div(1, 64) == 1
        assert _ceil_div(64, 64) == 1
        assert _ceil_div(65, 64) == 2
        with pytest.raises(ValueError):
            _ceil_div(0, 64)
        with pytest.raises(ValueError):
            _ceil_div(64, 0)
        with pytest.raises(ValueError):
            _ceil_div(-1, 64)
        with pytest.raises(TypeError):
            _ceil_div(True, 64)  # type: ignore[arg-type]
