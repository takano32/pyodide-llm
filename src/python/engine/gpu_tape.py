"""T972.3: Deterministic Python WebGPU dispatch tape generator for thin TS replay.

Builds layer-wise and single-token compute dispatch tapes (pipeline key,
bind-group layout key, workgroup dimensions) so TS only replays WebGPU
`setPipeline` / `setBindGroup` / `dispatchWorkgroups` commands.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import TypedDict

WORKGROUP_SIZE: int = 64
MAX_WORKGROUPS_PER_DIMENSION: int = 65_535
MAX_LAYERS: int = 1_024
MAX_MOE_EXPERTS: int = 4_096
MAX_TAPE_OPS: int = 16_384

__all__ = [
    "DispatchOp",
    "DispatchOpDict",
    "MAX_LAYERS",
    "MAX_MOE_EXPERTS",
    "MAX_TAPE_OPS",
    "MAX_WORKGROUPS_PER_DIMENSION",
    "TokenStepTape",
    "WORKGROUP_SIZE",
    "build_layer_tape",
    "build_token_step_tape",
]


class DispatchOpDict(TypedDict):
    op: str
    pipeline: str
    layout_key: str
    wg_x: int
    wg_y: int
    wg_z: int
    layer: int


class TokenStepTape(TypedDict):
    version: int
    layers: int
    op_count: int
    ops: list[DispatchOpDict]


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not bool")
    if isinstance(value, numbers.Integral):
        iv = int(value)
    elif isinstance(value, numbers.Real):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be a finite integer, got {value!r}")
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    else:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {iv}")
    return iv


def _ceil_div(n: int, d: int) -> int:
    num = _require_int(n, "n", min_value=1)
    den = _require_int(d, "d", min_value=1)
    return (num + den - 1) // den


def _workgroups_1d(elements: int, name: str) -> int:
    wg = _ceil_div(elements, WORKGROUP_SIZE)
    if wg > MAX_WORKGROUPS_PER_DIMENSION:
        raise ValueError(
            f"{name} requires {wg} workgroups, exceeding WebGPU limit "
            f"{MAX_WORKGROUPS_PER_DIMENSION} (elements={elements}, "
            f"workgroup_size={WORKGROUP_SIZE})"
        )
    return wg


@dataclass(frozen=True)
class DispatchOp:
    op: str
    pipeline: str
    layout_key: str
    wg_x: int
    wg_y: int = 1
    wg_z: int = 1
    layer: int = -1

    def __post_init__(self) -> None:
        _require_non_empty_str(self.op, "op")
        _require_non_empty_str(self.pipeline, "pipeline")
        _require_non_empty_str(self.layout_key, "layout_key")
        wg_x = _require_int(self.wg_x, "wg_x", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
        wg_y = _require_int(self.wg_y, "wg_y", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
        wg_z = _require_int(self.wg_z, "wg_z", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
        layer = _require_int(self.layer, "layer", min_value=-1, max_value=MAX_LAYERS - 1)
        object.__setattr__(self, "wg_x", wg_x)
        object.__setattr__(self, "wg_y", wg_y)
        object.__setattr__(self, "wg_z", wg_z)
        object.__setattr__(self, "layer", layer)

    def to_dict(self) -> DispatchOpDict:
        return {
            "op": self.op,
            "pipeline": self.pipeline,
            "layout_key": self.layout_key,
            "wg_x": self.wg_x,
            "wg_y": self.wg_y,
            "wg_z": self.wg_z,
            "layer": self.layer,
        }


def build_layer_tape(
    *,
    layer: int,
    dim: int,
    hidden_dim: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    dp4a: bool = False,
    moe_experts: int = 0,
    conv_layer: bool = False,
) -> list[DispatchOp]:
    """Generate the ordered WebGPU compute dispatch ops for one transformer layer."""
    layer_idx = _require_int(layer, "layer", min_value=0, max_value=MAX_LAYERS - 1)
    dim_val = _require_int(dim, "dim", min_value=1)
    hidden_val = _require_int(hidden_dim, "hidden_dim", min_value=1)
    heads_val = _require_int(heads, "heads", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
    kv_heads_val = _require_int(kv_heads, "kv_heads", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
    head_dim_val = _require_int(head_dim, "head_dim", min_value=1)
    use_dp4a = _require_bool(dp4a, "dp4a")
    experts_val = _require_int(moe_experts, "moe_experts", min_value=0, max_value=MAX_MOE_EXPERTS)
    use_conv = _require_bool(conv_layer, "conv_layer")

    if kv_heads_val > heads_val:
        raise ValueError(f"kv_heads ({kv_heads_val}) must be <= heads ({heads_val})")
    if not use_conv and heads_val % kv_heads_val != 0:
        raise ValueError(f"heads ({heads_val}) must be divisible by kv_heads ({kv_heads_val})")

    dim_wg = _workgroups_1d(dim_val, "dim")
    matvec_pipe = "fused_dp4a_matvec" if use_dp4a else "fused_matvec"
    ops: list[DispatchOp] = [
        DispatchOp("attn_norm", "rmsnorm", "ss_u", 1, 1, 1, layer_idx),
    ]
    if use_conv:
        ops.append(DispatchOp("short_conv", "short_conv", "sss_u", dim_wg, 1, 1, layer_idx))
    else:
        qkv_elements = dim_val + 2 * kv_heads_val * head_dim_val
        qkv_wg = _workgroups_1d(qkv_elements, "qkv_proj")
        ops.append(DispatchOp("qkv_proj", matvec_pipe, "sss_u", qkv_wg, 1, 1, layer_idx))
        ops.append(DispatchOp("rope", "token_rope", "ss_u", heads_val, 1, 1, layer_idx))
        ops.append(DispatchOp("attention", "flash_vec", "ssss_u", heads_val, 1, 1, layer_idx))
        ops.append(DispatchOp("o_proj", matvec_pipe, "sss_u", dim_wg, 1, 1, layer_idx))
    ops.append(DispatchOp("ffn_norm", "rmsnorm_add", "sss_u", 1, 1, 1, layer_idx))
    if experts_val > 0:
        ops.append(DispatchOp("moe_route", "moe_router_topk", "sss_u", 1, 1, 1, layer_idx))
        ops.append(DispatchOp("moe_ffn", "moe_expert_down_accum", "ssss_u", dim_wg, 1, 1, layer_idx))
    else:
        hidden_wg = _workgroups_1d(hidden_val, "hidden_dim")
        ops.append(DispatchOp("ffn_gate_up", matvec_pipe, "sss_u", hidden_wg, 1, 1, layer_idx))
        ops.append(DispatchOp("ffn_act", "swiglu", "sss_u", hidden_wg, 1, 1, layer_idx))
        ops.append(DispatchOp("ffn_down", matvec_pipe, "sss_u", dim_wg, 1, 1, layer_idx))
    return ops


def build_token_step_tape(
    *,
    layers: int,
    dim: int,
    hidden_dim: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    vocab: int,
    dp4a: bool = False,
    moe_experts: int = 0,
) -> TokenStepTape:
    """Generate a full single-token decode dispatch tape ready for thin TS replay."""
    layers_val = _require_int(layers, "layers", min_value=1, max_value=MAX_LAYERS)
    dim_val = _require_int(dim, "dim", min_value=1)
    hidden_val = _require_int(hidden_dim, "hidden_dim", min_value=1)
    heads_val = _require_int(heads, "heads", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
    kv_heads_val = _require_int(kv_heads, "kv_heads", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
    head_dim_val = _require_int(head_dim, "head_dim", min_value=1)
    vocab_val = _require_int(vocab, "vocab", min_value=1)
    use_dp4a = _require_bool(dp4a, "dp4a")
    experts_val = _require_int(moe_experts, "moe_experts", min_value=0, max_value=MAX_MOE_EXPERTS)

    embed_wg = _workgroups_1d(dim_val, "embed")
    lm_head_wg = _workgroups_1d(vocab_val, "lm_head")

    ops: list[DispatchOp] = [
        DispatchOp("embed", "embed", "ss_u", embed_wg),
    ]
    for layer in range(layers_val):
        ops.extend(
            build_layer_tape(
                layer=layer,
                dim=dim_val,
                hidden_dim=hidden_val,
                heads=heads_val,
                kv_heads=kv_heads_val,
                head_dim=head_dim_val,
                dp4a=use_dp4a,
                moe_experts=experts_val,
            )
        )
    ops.append(DispatchOp("final_norm", "rmsnorm", "ss_u", 1))
    ops.append(DispatchOp("lm_head", "fused_dp4a_matvec" if use_dp4a else "fused_matvec", "sss_u", lm_head_wg))
    ops.append(DispatchOp("sample", "sample", "sss_u", 1))

    if len(ops) > MAX_TAPE_OPS:
        raise ValueError(f"Generated tape has {len(ops)} ops, exceeding limit {MAX_TAPE_OPS}")

    return {
        "version": 1,
        "layers": layers_val,
        "op_count": len(ops),
        "ops": [op.to_dict() for op in ops],
    }
