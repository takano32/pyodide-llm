"""T972.3: Deterministic Python WebGPU dispatch tape generator for thin TS replay.

Builds layer-wise and single-token compute dispatch tapes (pipeline key,
bind-group layout key, workgroup dimensions) so TS only replays WebGPU
`setPipeline` / `setBindGroup` / `dispatchWorkgroups` commands.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True)
class DispatchOp:
    op: str
    pipeline: str
    layout_key: str
    wg_x: int
    wg_y: int = 1
    wg_z: int = 1
    layer: int = -1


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
    matvec_pipe = "fused_dp4a_matvec" if dp4a else "fused_matvec"
    ops: list[DispatchOp] = [
        DispatchOp("attn_norm", "rmsnorm", "ss_u", 1, 1, 1, layer),
    ]
    if conv_layer:
        ops.append(DispatchOp("short_conv", "short_conv", "sss_u", _ceil_div(dim, 64), 1, 1, layer))
    else:
        ops.append(DispatchOp("qkv_proj", matvec_pipe, "sss_u", _ceil_div(dim + 2 * kv_heads * head_dim, 64), 1, 1, layer))
        ops.append(DispatchOp("rope", "token_rope", "ss_u", heads, 1, 1, layer))
        ops.append(DispatchOp("attention", "flash_vec", "ssss_u", heads, 1, 1, layer))
        ops.append(DispatchOp("o_proj", matvec_pipe, "sss_u", _ceil_div(dim, 64), 1, 1, layer))
    ops.append(DispatchOp("ffn_norm", "rmsnorm_add", "sss_u", 1, 1, 1, layer))
    if moe_experts > 0:
        ops.append(DispatchOp("moe_route", "moe_router_topk", "sss_u", 1, 1, 1, layer))
        ops.append(DispatchOp("moe_ffn", "moe_expert_down_accum", "ssss_u", _ceil_div(dim, 64), 1, 1, layer))
    else:
        ops.append(DispatchOp("ffn_gate_up", matvec_pipe, "sss_u", _ceil_div(hidden_dim, 64), 1, 1, layer))
        ops.append(DispatchOp("ffn_act", "swiglu", "sss_u", _ceil_div(hidden_dim, 64), 1, 1, layer))
        ops.append(DispatchOp("ffn_down", matvec_pipe, "sss_u", _ceil_div(dim, 64), 1, 1, layer))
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
) -> dict[str, Any]:
    """Generate a full single-token decode dispatch tape ready for thin TS replay."""
    ops: list[DispatchOp] = [
        DispatchOp("embed", "embed", "ss_u", _ceil_div(dim, 64)),
    ]
    for layer in range(layers):
        ops.extend(
            build_layer_tape(
                layer=layer,
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                dp4a=dp4a,
                moe_experts=moe_experts,
            )
        )
    ops.append(DispatchOp("final_norm", "rmsnorm", "ss_u", 1))
    ops.append(DispatchOp("lm_head", "fused_dp4a_matvec" if dp4a else "fused_matvec", "sss_u", _ceil_div(vocab, 64)))
    ops.append(DispatchOp("sample", "sample", "sss_u", 1))
    return {
        "version": 1,
        "layers": layers,
        "op_count": len(ops),
        "ops": [asdict(op) for op in ops],
    }
