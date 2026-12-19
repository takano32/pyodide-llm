"""T972.3: Deterministic Python WebGPU dispatch tape generator for thin TS replay.

Builds layer-wise and single-token compute dispatch tapes (pipeline key,
bind-group layout key, workgroup dimensions) so TS only replays WebGPU
`setPipeline` / `setBindGroup` / `dispatchWorkgroups` commands.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import NotRequired, TypedDict

WORKGROUP_SIZE: int = 64
MAX_WORKGROUPS_PER_DIMENSION: int = 65_535
MAX_LAYERS: int = 1_024
MAX_MOE_EXPERTS: int = 4_096
MAX_TAPE_OPS: int = 16_384
DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT: int = 256
DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT: int = 256
MOE_INDIRECT_GATE_UP_OFFSET: int = 0
MOE_INDIRECT_DOWN_ACCUM_OFFSET: int = 16
MOE_INDIRECT_BUFFER_BYTES: int = 32
DEFAULT_MOE_UNIFORM_BYTES: int = 48

__all__ = [
    "DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT",
    "DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT",
    "DEFAULT_MOE_UNIFORM_BYTES",
    "DispatchOp",
    "DispatchOpDict",
    "MAX_LAYERS",
    "MAX_MOE_EXPERTS",
    "MAX_TAPE_OPS",
    "MAX_WORKGROUPS_PER_DIMENSION",
    "MOE_INDIRECT_BUFFER_BYTES",
    "MOE_INDIRECT_DOWN_ACCUM_OFFSET",
    "MOE_INDIRECT_GATE_UP_OFFSET",
    "TokenStepTape",
    "WORKGROUP_SIZE",
    "align_buffer_offset",
    "build_layer_tape",
    "build_token_step_tape",
    "plan_moe_dispatch_mode",
]


class DispatchOpDict(TypedDict):
    op: str
    pipeline: str
    layout_key: str
    wg_x: int
    wg_y: int
    wg_z: int
    layer: int
    has_dynamic_offset: bool
    dynamic_offsets: list[int]
    indirect: bool
    indirect_offset: int


class MoeDispatchPlan(TypedDict):
    mode: str
    use_indirect: bool
    use_dynamic_offsets: bool
    uniform_offset_alignment: int
    storage_offset_alignment: int
    fallback_reason: NotRequired[str]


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


def align_buffer_offset(
    size_bytes: int,
    alignment: int = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
) -> int:
    """Round byte size up to a power-of-two WebGPU buffer offset alignment (default 256 B)."""
    size_val = _require_int(size_bytes, "size_bytes", min_value=0)
    align_val = _require_int(alignment, "alignment", min_value=1)
    if (align_val & (align_val - 1)) != 0:
        raise ValueError(f"alignment must be a power of two, got {align_val}")
    return ((size_val + align_val - 1) // align_val) * align_val


def plan_moe_dispatch_mode(
    moe_experts: int,
    *,
    prefer_indirect: bool = True,
    indirect_supported: bool = True,
    dynamic_offsets_supported: bool = True,
    min_uniform_offset_alignment: int = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
    min_storage_offset_alignment: int = DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
) -> MoeDispatchPlan:
    """Plan whether MoE dispatch uses indirect execution and dynamic offsets, with explicit fallback reason."""
    experts_val = _require_int(moe_experts, "moe_experts", min_value=0, max_value=MAX_MOE_EXPERTS)
    use_pref = _require_bool(prefer_indirect, "prefer_indirect")
    has_ind = _require_bool(indirect_supported, "indirect_supported")
    has_dyn = _require_bool(dynamic_offsets_supported, "dynamic_offsets_supported")
    u_align = align_buffer_offset(
        _require_int(min_uniform_offset_alignment, "min_uniform_offset_alignment", min_value=32),
        1,
    )
    if (u_align & (u_align - 1)) != 0:
        raise ValueError(f"min_uniform_offset_alignment must be a power of two, got {u_align}")
    s_align = align_buffer_offset(
        _require_int(min_storage_offset_alignment, "min_storage_offset_alignment", min_value=32),
        1,
    )
    if (s_align & (s_align - 1)) != 0:
        raise ValueError(f"min_storage_offset_alignment must be a power of two, got {s_align}")

    if experts_val == 0:
        return {
            "mode": "direct",
            "use_indirect": False,
            "use_dynamic_offsets": has_dyn,
            "uniform_offset_alignment": u_align,
            "storage_offset_alignment": s_align,
            "fallback_reason": "dense_layer",
        }
    if not use_pref:
        return {
            "mode": "direct",
            "use_indirect": False,
            "use_dynamic_offsets": has_dyn,
            "uniform_offset_alignment": u_align,
            "storage_offset_alignment": s_align,
            "fallback_reason": "indirect_disabled",
        }
    if not has_ind:
        return {
            "mode": "direct",
            "use_indirect": False,
            "use_dynamic_offsets": has_dyn,
            "uniform_offset_alignment": u_align,
            "storage_offset_alignment": s_align,
            "fallback_reason": "indirect_unsupported",
        }
    return {
        "mode": "indirect",
        "use_indirect": True,
        "use_dynamic_offsets": has_dyn,
        "uniform_offset_alignment": u_align,
        "storage_offset_alignment": s_align,
    }


def _empty_int_list() -> list[int]:
    return []


@dataclass(frozen=True)
class DispatchOp:
    op: str
    pipeline: str
    layout_key: str
    wg_x: int
    wg_y: int = 1
    wg_z: int = 1
    layer: int = -1
    has_dynamic_offset: bool = False
    dynamic_offsets: list[int] = field(default_factory=_empty_int_list)
    indirect: bool = False
    indirect_offset: int = 0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.op, "op")
        _require_non_empty_str(self.pipeline, "pipeline")
        _require_non_empty_str(self.layout_key, "layout_key")
        wg_x = _require_int(self.wg_x, "wg_x", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
        wg_y = _require_int(self.wg_y, "wg_y", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
        wg_z = _require_int(self.wg_z, "wg_z", min_value=1, max_value=MAX_WORKGROUPS_PER_DIMENSION)
        layer = _require_int(self.layer, "layer", min_value=-1, max_value=MAX_LAYERS - 1)
        has_dyn = _require_bool(self.has_dynamic_offset, "has_dynamic_offset")
        indirect = _require_bool(self.indirect, "indirect")
        ind_off = _require_int(self.indirect_offset, "indirect_offset", min_value=0)
        if ind_off % 4 != 0:
            raise ValueError(f"indirect_offset must be 4-byte aligned, got {ind_off}")
        dyn_offsets: list[int] = []
        for idx, raw_off in enumerate(self.dynamic_offsets):
            off = _require_int(raw_off, f"dynamic_offsets[{idx}]", min_value=0)
            if off % 4 != 0:
                raise ValueError(f"dynamic_offsets[{idx}] must be 4-byte aligned, got {off}")
            dyn_offsets.append(off)
        object.__setattr__(self, "wg_x", wg_x)
        object.__setattr__(self, "wg_y", wg_y)
        object.__setattr__(self, "wg_z", wg_z)
        object.__setattr__(self, "layer", layer)
        object.__setattr__(self, "has_dynamic_offset", has_dyn)
        object.__setattr__(self, "dynamic_offsets", dyn_offsets)
        object.__setattr__(self, "indirect", indirect)
        object.__setattr__(self, "indirect_offset", ind_off)

    def to_dict(self) -> DispatchOpDict:
        return {
            "op": self.op,
            "pipeline": self.pipeline,
            "layout_key": self.layout_key,
            "wg_x": self.wg_x,
            "wg_y": self.wg_y,
            "wg_z": self.wg_z,
            "layer": self.layer,
            "has_dynamic_offset": self.has_dynamic_offset,
            "dynamic_offsets": list(self.dynamic_offsets),
            "indirect": self.indirect,
            "indirect_offset": self.indirect_offset,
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
    dynamic_offsets: bool = False,
    indirect_moe: bool = False,
    indirect_supported: bool = True,
    dynamic_offsets_supported: bool = True,
    min_uniform_offset_alignment: int = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
    min_storage_offset_alignment: int = DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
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
    want_dyn = _require_bool(dynamic_offsets, "dynamic_offsets")
    want_ind = _require_bool(indirect_moe, "indirect_moe")
    has_ind = _require_bool(indirect_supported, "indirect_supported")
    has_dyn = _require_bool(dynamic_offsets_supported, "dynamic_offsets_supported")

    if kv_heads_val > heads_val:
        raise ValueError(f"kv_heads ({kv_heads_val}) must be <= heads ({heads_val})")
    if not use_conv and heads_val % kv_heads_val != 0:
        raise ValueError(f"heads ({heads_val}) must be divisible by kv_heads ({kv_heads_val})")

    u_stride = align_buffer_offset(DEFAULT_MOE_UNIFORM_BYTES, min_uniform_offset_alignment)
    _ = align_buffer_offset(DEFAULT_MOE_UNIFORM_BYTES, min_storage_offset_alignment)
    use_dyn = want_dyn and has_dyn
    dyn_off: list[int] = [layer_idx * u_stride] if use_dyn else []
    moe_plan = plan_moe_dispatch_mode(
        experts_val,
        prefer_indirect=want_ind,
        indirect_supported=has_ind,
        dynamic_offsets_supported=use_dyn,
        min_uniform_offset_alignment=min_uniform_offset_alignment,
        min_storage_offset_alignment=min_storage_offset_alignment,
    )

    dim_wg = _workgroups_1d(dim_val, "dim")
    matvec_pipe = "fused_dp4a_matvec" if use_dp4a else "fused_matvec"
    ops: list[DispatchOp] = [
        DispatchOp("attn_norm", "rmsnorm", "ss_u", 1, 1, 1, layer_idx, use_dyn, dyn_off),
    ]
    if use_conv:
        ops.append(DispatchOp("short_conv", "short_conv", "sss_u", dim_wg, 1, 1, layer_idx, use_dyn, dyn_off))
    else:
        qkv_elements = dim_val + 2 * kv_heads_val * head_dim_val
        qkv_wg = _workgroups_1d(qkv_elements, "qkv_proj")
        ops.append(DispatchOp("qkv_proj", matvec_pipe, "sss_u", qkv_wg, 1, 1, layer_idx, use_dyn, dyn_off))
        ops.append(DispatchOp("rope", "token_rope", "ss_u", heads_val, 1, 1, layer_idx, use_dyn, dyn_off))
        ops.append(DispatchOp("attention", "flash_vec", "ssss_u", heads_val, 1, 1, layer_idx, use_dyn, dyn_off))
        ops.append(DispatchOp("o_proj", matvec_pipe, "sss_u", dim_wg, 1, 1, layer_idx, use_dyn, dyn_off))
    ops.append(DispatchOp("ffn_norm", "rmsnorm_add", "sss_u", 1, 1, 1, layer_idx, use_dyn, dyn_off))
    if experts_val > 0:
        if moe_plan["use_indirect"]:
            ops.append(DispatchOp("moe_route", "moe_router_topk", "sss_u", 1, 1, 1, layer_idx, use_dyn, dyn_off))
            ops.append(DispatchOp("moe_indirect_args", "moe_indirect_args", "ss_u", 1, 1, 1, layer_idx, use_dyn, dyn_off))
            ops.append(
                DispatchOp(
                    "moe_gate_up",
                    "moe_expert_gate_up",
                    "sssss_u",
                    1,
                    1,
                    1,
                    layer_idx,
                    use_dyn,
                    dyn_off,
                    True,
                    MOE_INDIRECT_GATE_UP_OFFSET,
                )
            )
            ops.append(
                DispatchOp(
                    "moe_ffn",
                    "moe_expert_down_accum",
                    "ssss_u",
                    dim_wg,
                    1,
                    1,
                    layer_idx,
                    use_dyn,
                    dyn_off,
                    True,
                    MOE_INDIRECT_DOWN_ACCUM_OFFSET,
                )
            )
        else:
            ops.append(DispatchOp("moe_route", "moe_router_topk", "sss_u", 1, 1, 1, layer_idx, use_dyn, dyn_off))
            ops.append(DispatchOp("moe_ffn", "moe_expert_down_accum", "ssss_u", dim_wg, 1, 1, layer_idx, use_dyn, dyn_off))
    else:
        hidden_wg = _workgroups_1d(hidden_val, "hidden_dim")
        ops.append(DispatchOp("ffn_gate_up", matvec_pipe, "sss_u", hidden_wg, 1, 1, layer_idx, use_dyn, dyn_off))
        ops.append(DispatchOp("ffn_act", "swiglu", "sss_u", hidden_wg, 1, 1, layer_idx, use_dyn, dyn_off))
        ops.append(DispatchOp("ffn_down", matvec_pipe, "sss_u", dim_wg, 1, 1, layer_idx, use_dyn, dyn_off))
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
    dynamic_offsets: bool = False,
    indirect_moe: bool = False,
    indirect_supported: bool = True,
    dynamic_offsets_supported: bool = True,
    min_uniform_offset_alignment: int = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
    min_storage_offset_alignment: int = DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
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
                dynamic_offsets=dynamic_offsets,
                indirect_moe=indirect_moe,
                indirect_supported=indirect_supported,
                dynamic_offsets_supported=dynamic_offsets_supported,
                min_uniform_offset_alignment=min_uniform_offset_alignment,
                min_storage_offset_alignment=min_storage_offset_alignment,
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
