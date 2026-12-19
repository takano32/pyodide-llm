"""T3157.3.1: Canonical Python GPU load-placement, buffer-layout, dispatch-tape & cache policy SSOT.

Consolidates pure planning logic mirrored in:
  - src/runtime/gpu/extensions.ts (extension activation & dispatch descriptors)
  - src/runtime/gpu/block.ts (activation/scratch/readback buffer sizing & per-layer stride)
  - src/runtime/gpu/weights.ts (row sharding, packing upload slicing & joined-matrix layout)
  - src/runtime/gpu/moe.ts (MoE config validation, scratch layout, dispatch grid, uniform slabs & mode selection)
  - src/runtime/gpu/pipeline-cache.ts (staging buckets, bind-group keys, eviction policy, workgroup limits & scope error formatting)
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from engine.gpu_placement import plan_model_placement
from engine.gpu_tape import (
    DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
    DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
    MAX_WORKGROUPS_PER_DIMENSION,
    MOE_INDIRECT_DOWN_ACCUM_OFFSET,
    MOE_INDIRECT_GATE_UP_OFFSET,
    WORKGROUP_SIZE,
    DispatchOp,
    align_buffer_offset,
)

__all__ = [
    "DEFAULT_MAX_STAGING_POOL_BYTES",
    "DEFAULT_MAX_STAGING_PER_BUCKET",
    "MIN_STAGING_BUCKET_BYTES",
    "MAX_STAGING_BUCKET_BYTES",
    "MIN_STORAGE_BUFFER_BYTES",
    "MOE_GROUP_SIZE",
    "MAX_U32",
    "BindGroupEntryKey",
    "BlockBufferPlan",
    "ExtensionActivationPlan",
    "JoinedMatrixSpec",
    "JoinedMatrixLayout",
    "MoeDispatchGrid",
    "MoeScratchLayout",
    "PackingUploadSlice",
    "PackingUploadSpec",
    "StagingEvictionDecision",
    "UniformSlabLayout",
    "WorkgroupLimits",
    "WorkgroupSize",
    "bind_group_cache_key",
    "bind_group_eviction_keys",
    "compute_cache_hit_rate",
    "format_gpu_scope_error",
    "parse_workgroup_size",
    "plan_block_buffers",
    "plan_dynamic_uniform_slab_layout",
    "plan_extension_dispatch_tape",
    "plan_gpu_extensions",
    "plan_joined_matrix_layout",
    "plan_model_placement",
    "plan_moe_dispatch_grid",
    "plan_moe_layer_dispatch_tape",
    "plan_moe_scratch_layout",
    "plan_packing_upload_slice",
    "plan_buffer_shards",
    "resolve_moe_offset_alignments",
    "select_moe_dispatch_mode",
    "staging_bucket_size",
    "staging_pool_eviction_decision",
    "validate_moe_config",
    "validate_workgroup_size_limits",
]

MIN_STORAGE_BUFFER_BYTES: int = 16
MIN_STAGING_BUCKET_BYTES: int = 256
MAX_STAGING_BUCKET_BYTES: int = 0x4000_0000
DEFAULT_MAX_STAGING_PER_BUCKET: int = 2
DEFAULT_MAX_STAGING_POOL_BYTES: int = 32 * 1024 * 1024
MOE_GROUP_SIZE: int = 64
MAX_U32: int = 0xFFFF_FFFF

_WGSL_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_WGSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_WGSL_CONST_INT_RE = re.compile(
    r"\b(?:const|override)\s+([A-Za-z_]\w*)(?:\s*:\s*[ui]32)?\s*=\s*(\d+)[ui]?\s*;"
)
_WGSL_WORKGROUP_SIZE_RE = re.compile(r"@workgroup_size\(\s*([^)]+)\s*\)")
_WGSL_INT_LITERAL_RE = re.compile(r"^(\d+)[ui]?$")


def _require_pos_int(value: int, label: str) -> int:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"Invalid {label}: expected positive integer, got {value!r}.")
    return value


def _require_non_neg_int(value: int, label: str) -> int:
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"Invalid {label}: expected non-negative integer, got {value!r}.")
    return value


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _require_workgroups(count: int, label: str) -> int:
    if isinstance(count, bool) or count < 1 or count > MAX_WORKGROUPS_PER_DIMENSION:
        raise ValueError(
            f"{label} workgroups ({count}) out of WebGPU bounds [1, {MAX_WORKGROUPS_PER_DIMENSION}]."
        )
    return count


# ---------------------------------------------------------------------------
# 1. GPU extension activation & block buffer layout planning
# ---------------------------------------------------------------------------


class ExtensionActivationPlan(TypedDict):
    want_sparse_attn: bool
    want_gated_residual: bool
    want_ergo_residual: bool
    want_mxfp4: bool
    want_kv_q8: bool
    want_kv_q4: bool
    want_mla: bool
    want_llama4: bool
    want_mlx4: bool
    want_ngram_ple: bool
    want_mamba2: bool
    want_extended: bool
    any_enabled: bool
    need_extended_chunk: bool


def plan_gpu_extensions(
    *,
    has_sparse_attn: bool = False,
    has_gated_residual: bool = False,
    has_ngram_ple: bool = False,
    moe_router: str | None = None,
    moe_expert_norm: bool = False,
    families: Sequence[str] = (),
    kinds: Sequence[str] = (),
    kv_q8_attn: bool = False,
    kv_q4_attn: bool = False,
    mla_attn: bool = False,
    llama4_attn: bool = False,
    mlx4: bool = False,
    mamba2: bool = False,
    rwkv7: bool = False,
    extended: bool = False,
) -> ExtensionActivationPlan:
    """Determine which WebGPU extension pipelines and lazy chunks must be prepared."""
    want_ergo = moe_router == "sigmoid" or moe_expert_norm
    want_mxfp4 = ("mxfp4" in families) or want_ergo
    want_mamba2 = mamba2 or ("mamba2" in kinds)
    want_extended = extended or rwkv7 or ("rwkv7" in kinds)
    need_extended_chunk = mlx4 or mla_attn or llama4_attn or want_mamba2 or want_extended
    any_enabled = (
        has_sparse_attn
        or has_gated_residual
        or want_ergo
        or kv_q8_attn
        or kv_q4_attn
        or mla_attn
        or llama4_attn
        or mlx4
        or has_ngram_ple
        or want_mamba2
        or want_extended
    )
    return {
        "want_sparse_attn": has_sparse_attn,
        "want_gated_residual": has_gated_residual,
        "want_ergo_residual": want_ergo,
        "want_mxfp4": want_mxfp4,
        "want_kv_q8": kv_q8_attn,
        "want_kv_q4": kv_q4_attn,
        "want_mla": mla_attn,
        "want_llama4": llama4_attn,
        "want_mlx4": mlx4,
        "want_ngram_ple": has_ngram_ple,
        "want_mamba2": want_mamba2,
        "want_extended": want_extended,
        "any_enabled": any_enabled,
        "need_extended_chunk": need_extended_chunk,
    }


class BlockBufferPlan(TypedDict):
    x_bytes: int
    xb_bytes: int
    q_bytes: int
    k_bytes: int
    v_bytes: int
    gate_bytes: int
    up_bytes: int
    ffn_input_bytes: int
    xq_bytes: int
    xs_bytes: int
    angles_bytes: int
    angles_local_bytes: int
    readback_bytes: int
    per_layer_stride: int
    per_layer_inputs_bytes: int
    total_activation_bytes: int


def plan_block_buffers(
    *,
    batch: int,
    dim: int,
    heads: int,
    kv_heads: int,
    widest_head: int,
    hidden: int,
    layers: int,
    attending_layers: int,
    angle_heads: tuple[int, int] = (0, 0),
    has_local_angles: bool = False,
    gated: bool = True,
    parallel: bool = False,
    direct: bool = False,
    quantized_width: int | None = None,
    group_size: int = 32,
    state_bytes: int = 0,
    per_layer_width: int = 0,
    min_storage_offset_alignment: int = DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
) -> BlockBufferPlan:
    """Plan exact byte sizes for block activation, scratch, angle, and readback GPU buffers."""
    b = _require_pos_int(batch, "batch")
    d = _require_pos_int(dim, "dim")
    h = _require_pos_int(heads, "heads")
    kvh = _require_pos_int(kv_heads, "kv_heads")
    wh = _require_pos_int(widest_head, "widest_head")
    hid = _require_pos_int(hidden, "hidden")
    n_layers = _require_pos_int(layers, "layers")
    n_attn = _require_non_neg_int(attending_layers, "attending_layers")
    grp = _require_pos_int(group_size, "group_size")
    st_bytes = _require_non_neg_int(state_bytes, "state_bytes")
    pl_width = _require_non_neg_int(per_layer_width, "per_layer_width")
    align = _require_pos_int(min_storage_offset_alignment, "min_storage_offset_alignment")

    q_dim = h * wh
    kv_dim = kvh * wh
    q_width = max(d, q_dim, hid, pl_width) if quantized_width is None else _require_pos_int(quantized_width, "quantized_width")
    if q_width % grp != 0:
        raise ValueError(f"quantized_width ({q_width}) must be divisible by group_size ({grp}).")

    x_bytes = b * d * 4
    xb_bytes = b * max(d, q_dim) * 4
    q_bytes = b * q_dim * 4
    k_bytes = b * kv_dim * 4
    v_bytes = b * kv_dim * 4
    gate_bytes = b * hid * 4
    up_bytes = b * hid * 4 if gated else 0
    ffn_input_bytes = b * d * 4 if parallel else 0
    xq_bytes = b * q_width
    xs_bytes = b * (q_width // grp) * 4
    angles_bytes = b * _require_non_neg_int(angle_heads[0], "angle_heads[0]") * 4
    angles_local_bytes = b * _require_non_neg_int(angle_heads[1], "angle_heads[1]") * 4 if has_local_angles else 0
    readback_bytes = 2 * n_attn * b * kv_dim * 2 + (0 if direct else st_bytes)

    per_layer_stride = 0
    per_layer_inputs_bytes = 0
    if pl_width > 0:
        stride = b
        while (stride * pl_width * 4) % align != 0:
            stride += 1
        per_layer_stride = stride
        per_layer_inputs_bytes = n_layers * stride * pl_width * 4

    total = (
        x_bytes
        + xb_bytes
        + q_bytes
        + k_bytes
        + v_bytes
        + gate_bytes
        + up_bytes
        + ffn_input_bytes
        + xq_bytes
        + xs_bytes
        + angles_bytes
        + angles_local_bytes
        + readback_bytes
        + per_layer_inputs_bytes
    )
    return {
        "x_bytes": x_bytes,
        "xb_bytes": xb_bytes,
        "q_bytes": q_bytes,
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "gate_bytes": gate_bytes,
        "up_bytes": up_bytes,
        "ffn_input_bytes": ffn_input_bytes,
        "xq_bytes": xq_bytes,
        "xs_bytes": xs_bytes,
        "angles_bytes": angles_bytes,
        "angles_local_bytes": angles_local_bytes,
        "readback_bytes": readback_bytes,
        "per_layer_stride": per_layer_stride,
        "per_layer_inputs_bytes": per_layer_inputs_bytes,
        "total_activation_bytes": total,
    }


# ---------------------------------------------------------------------------
# 2. Weight packing, row sharding & joined-matrix layout planning
# ---------------------------------------------------------------------------


def plan_buffer_shards(
    *,
    rows: int,
    row_bytes: int,
    max_storage_buffer_binding_size: int,
    max_buffer_size: int,
    min_storage_buffer_offset_alignment: int = DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
    piece_bytes: int | None = None,
) -> list[tuple[int, int]]:
    """Pure row-sharding planner matching `planBufferShards` in `gpu/weights.ts`."""
    _require_pos_int(rows, "rows")
    _require_pos_int(row_bytes, "row_bytes")
    if min_storage_buffer_offset_alignment < 4 or min_storage_buffer_offset_alignment % 4 != 0:
        raise ValueError(
            f"piecesOf: invalid minStorageBufferOffsetAlignment ({min_storage_buffer_offset_alignment})"
        )
    limit = min(max_storage_buffer_binding_size, max_buffer_size)
    byte_cap = limit if piece_bytes is None else min(limit, piece_bytes)
    if byte_cap < 1:
        raise ValueError(f"piecesOf: invalid buffer byte limit ({byte_cap})")
    if rows * row_bytes <= byte_cap:
        return [(0, rows)]
    align = min_storage_buffer_offset_alignment // 4
    step = (byte_cap // row_bytes // align) * align
    if step <= 0:
        raise ValueError(
            f"{align} rows of {row_bytes} weights are more than a buffer of this GPU ({byte_cap} bytes)"
        )
    shards: list[tuple[int, int]] = []
    first = 0
    while first < rows:
        count = min(step, rows - first)
        shards.append((first, count))
        first += count
    return shards


@dataclass(frozen=True)
class PackingUploadSpec:
    """Descriptor for slicing a packing's stored checkpoint bytes into GPU buffers."""

    packing: str
    gpu_row_bytes: int
    stored_num: int
    stored_den: int
    scales_per_row: int
    stored_scale_bytes: int
    uses_codebook_grid: bool = False
    needs_widener: bool = False

    def __post_init__(self) -> None:
        if not self.packing.strip():
            raise ValueError("PackingUploadSpec.packing must be non-empty.")
        _require_pos_int(self.gpu_row_bytes, "gpu_row_bytes")
        _require_pos_int(self.stored_num, "stored_num")
        _require_pos_int(self.stored_den, "stored_den")
        _require_non_neg_int(self.scales_per_row, "scales_per_row")
        _require_non_neg_int(self.stored_scale_bytes, "stored_scale_bytes")


class PackingUploadSlice(TypedDict):
    gpu_value_bytes: int
    gpu_scale_bytes: int
    stored_values_offset: int
    stored_values_bytes: int
    stored_scales_offset: int
    stored_scales_bytes: int


def plan_packing_upload_slice(
    spec: PackingUploadSpec,
    *,
    first: int,
    rows: int,
    values_at: int,
    scales_at: int,
) -> PackingUploadSlice:
    """Compute exact stored vs GPU byte offsets and lengths for a row slice."""
    _require_non_neg_int(first, "first")
    _require_pos_int(rows, "rows")
    _require_non_neg_int(values_at, "values_at")
    _require_non_neg_int(scales_at, "scales_at")
    gpu_value_bytes = rows * spec.gpu_row_bytes
    gpu_scale_bytes = rows * spec.scales_per_row * 4
    stored_val_row = (spec.gpu_row_bytes * spec.stored_num) // spec.stored_den
    stored_values_offset = values_at + first * stored_val_row
    stored_values_bytes = rows * stored_val_row
    stored_scale_row = spec.scales_per_row * spec.stored_scale_bytes
    stored_scales_offset = scales_at + first * stored_scale_row
    stored_scales_bytes = rows * stored_scale_row
    return {
        "gpu_value_bytes": gpu_value_bytes,
        "gpu_scale_bytes": gpu_scale_bytes,
        "stored_values_offset": stored_values_offset,
        "stored_values_bytes": stored_values_bytes,
        "stored_scales_offset": stored_scales_offset,
        "stored_scales_bytes": stored_scales_bytes,
    }


@dataclass(frozen=True)
class JoinedMatrixSpec:
    """Metadata for a matrix being considered for joined GPU buffer packing."""

    name: str
    rows: int
    packing: str
    value_bytes: int
    scale_bytes: int
    pieces: int = 1


class JoinedMatrixLayout(TypedDict):
    ok: bool
    reason: NotRequired[str]
    homes: dict[str, tuple[str, int, int]]
    sizes: dict[str, tuple[int, int]]


def plan_joined_matrix_layout(
    groups: Mapping[str, Sequence[JoinedMatrixSpec]],
    *,
    max_buffer_bytes: int,
    min_storage_buffer_offset_alignment: int = DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT,
) -> JoinedMatrixLayout:
    """Plan aligned offsets for joined per-layer token matrices (qkv/qk/gateUp/wider)."""
    align = _require_pos_int(min_storage_buffer_offset_alignment, "min_storage_buffer_offset_alignment")
    if align < 4:
        return {"ok": False, "reason": "invalid minStorageBufferOffsetAlignment", "homes": {}, "sizes": {}}
    limit = _require_pos_int(max_buffer_bytes, "max_buffer_bytes")
    homes: dict[str, tuple[str, int, int]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for joined_name, specs in groups.items():
        if not specs:
            continue
        first_packing = specs[0].packing
        if first_packing == "layers" or any(s.packing != first_packing for s in specs):
            return {
                "ok": False,
                "reason": f"{joined_name} mixes incompatible packings",
                "homes": {},
                "sizes": {},
            }
        val_off = 0
        scl_off = 0
        for s in specs:
            if s.pieces > 1:
                return {
                    "ok": False,
                    "reason": f"{s.name} is past a buffer of this GPU",
                    "homes": {},
                    "sizes": {},
                }
            if val_off % align != 0 or scl_off % align != 0:
                return {
                    "ok": False,
                    "reason": f"{s.name} would not start where this GPU binds a buffer",
                    "homes": {},
                    "sizes": {},
                }
            homes[s.name] = (joined_name, val_off, scl_off)
            val_off += _require_non_neg_int(s.value_bytes, f"{s.name}.value_bytes")
            scl_off += _require_non_neg_int(s.scale_bytes, f"{s.name}.scale_bytes")
        if val_off > limit:
            names = " and ".join(s.name for s in specs)
            return {
                "ok": False,
                "reason": f"{names} together are past a buffer of this GPU",
                "homes": {},
                "sizes": {},
            }
        sizes[joined_name] = (val_off, scl_off)
    return {"ok": True, "homes": homes, "sizes": sizes}


# ---------------------------------------------------------------------------
# 3. Sparse MoE planning, validation & uniform slabs
# ---------------------------------------------------------------------------


def validate_moe_config(
    *,
    experts: int,
    top_k: int,
    expert_dim: int,
    dim: int,
    batch: int,
    routed_scaling_factor: float | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
) -> None:
    """Validate Sparse MoE dimensions and numerical parameters."""
    e = _require_pos_int(experts, "experts")
    k = _require_pos_int(top_k, "top_k")
    if k > e:
        raise ValueError(f"Invalid MoE top_k ({k}): exceeds experts ({e}).")
    _require_pos_int(expert_dim, "expert_dim")
    _require_pos_int(dim, "dim")
    _require_pos_int(batch, "batch")
    if routed_scaling_factor is not None and not math.isfinite(routed_scaling_factor):
        raise ValueError(f"Invalid MoE routed_scaling_factor: expected finite number, got {routed_scaling_factor!r}.")
    if swiglu_limit is not None and (not math.isfinite(swiglu_limit) or swiglu_limit <= 0.0):
        raise ValueError(f"Invalid MoE swiglu_limit: expected positive finite number, got {swiglu_limit!r}.")
    if swiglu_alpha is not None and (not math.isfinite(swiglu_alpha) or swiglu_alpha <= 0.0):
        raise ValueError(f"Invalid MoE swiglu_alpha: expected positive finite number, got {swiglu_alpha!r}.")


class MoeScratchLayout(TypedDict):
    empty_bias_bytes: int
    topk_bytes: int
    hidden_bytes: int
    out_bytes: int
    shared_hidden_bytes: int
    total_bytes: int


def plan_moe_scratch_layout(
    *,
    experts: int,
    top_k: int,
    expert_dim: int,
    dim: int,
    batch: int,
    shared: int = 0,
    shared_dim: int = 0,
) -> MoeScratchLayout:
    """Compute scratch buffer byte sizes for Sparse MoE GPU execution."""
    validate_moe_config(experts=experts, top_k=top_k, expert_dim=expert_dim, dim=dim, batch=batch)
    empty_bias_bytes = max(MIN_STORAGE_BUFFER_BYTES, experts * 4)
    topk_bytes = max(MIN_STORAGE_BUFFER_BYTES, batch * top_k * 4)
    hidden_bytes = max(MIN_STORAGE_BUFFER_BYTES, batch * top_k * expert_dim * 4)
    out_bytes = max(MIN_STORAGE_BUFFER_BYTES, batch * dim * 4)
    has_shared = _require_non_neg_int(shared, "shared") > 0 and _require_non_neg_int(shared_dim, "shared_dim") > 0
    shared_hidden_bytes = max(MIN_STORAGE_BUFFER_BYTES, batch * shared_dim * 4) if has_shared else 0
    total_bytes = topk_bytes * 2 + hidden_bytes + out_bytes
    return {
        "empty_bias_bytes": empty_bias_bytes,
        "topk_bytes": topk_bytes,
        "hidden_bytes": hidden_bytes,
        "out_bytes": out_bytes,
        "shared_hidden_bytes": shared_hidden_bytes,
        "total_bytes": total_bytes,
    }


class MoeDispatchGrid(TypedDict):
    router: tuple[int, int]
    gate_up: tuple[int, int]
    down_accum: tuple[int, int]


def plan_moe_dispatch_grid(
    *,
    experts: int,
    top_k: int,
    expert_dim: int,
    dim: int,
    batch: int,
    tokens: int,
) -> MoeDispatchGrid:
    """Compute and validate WebGPU compute dispatch grids for MoE passes."""
    validate_moe_config(experts=experts, top_k=top_k, expert_dim=expert_dim, dim=dim, batch=batch)
    tok = _require_pos_int(tokens, "tokens")
    if tok > batch:
        raise ValueError(f"moePasses tokens ({tok}) exceeds allocated batch ({batch}).")
    gate_up_x = _require_workgroups(_ceil_div(expert_dim, MOE_GROUP_SIZE), "MoE gateUp.x")
    gate_up_y = _require_workgroups(tok * top_k, "MoE gateUp.y")
    down_accum_x = _require_workgroups(_ceil_div(dim, MOE_GROUP_SIZE), "MoE downAccum.x")
    _require_workgroups(tok, "MoE router.x")
    _require_workgroups(tok, "MoE downAccum.y")
    return {
        "router": (tok, 1),
        "gate_up": (gate_up_x, gate_up_y),
        "down_accum": (down_accum_x, tok),
    }


def resolve_moe_offset_alignments(
    *,
    min_uniform_buffer_offset_alignment: int | None = None,
    min_storage_buffer_offset_alignment: int | None = None,
) -> tuple[int, int]:
    """Resolve valid power-of-two (>= 32) WebGPU dynamic buffer offset alignments."""

    def _valid(raw: int | None, fallback: int) -> int:
        if raw is not None and not isinstance(raw, bool) and raw >= 32 and _is_power_of_two(raw):
            return raw
        return fallback

    return (
        _valid(min_uniform_buffer_offset_alignment, DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT),
        _valid(min_storage_buffer_offset_alignment, DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT),
    )


class UniformSlabLayout(TypedDict):
    stride: int
    offsets: list[int]
    total_bytes: int


def plan_dynamic_uniform_slab_layout(
    entry_lengths: Sequence[int],
    *,
    min_alignment: int = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
) -> UniformSlabLayout:
    """Compute aligned stride, per-entry offsets, and total byte size for a dynamic uniform slab."""
    _require_pos_int(min_alignment, "min_alignment")
    if not _is_power_of_two(min_alignment):
        raise ValueError(f"Dynamic buffer offset alignment must be a power of two, got {min_alignment}.")
    if not entry_lengths:
        return {
            "stride": align_buffer_offset(MIN_STORAGE_BUFFER_BYTES, min_alignment),
            "offsets": [],
            "total_bytes": 0,
        }
    max_entry = max(_require_non_neg_int(n, "entry_length") for n in entry_lengths)
    stride = align_buffer_offset(max(MIN_STORAGE_BUFFER_BYTES, max_entry), min_alignment)
    offsets = [i * stride for i in range(len(entry_lengths))]
    return {
        "stride": stride,
        "offsets": offsets,
        "total_bytes": stride * len(entry_lengths),
    }


def select_moe_dispatch_mode(
    *,
    prefer_indirect: bool = True,
    has_indirect_fn: bool = True,
    has_indirect_args_pass: bool = True,
    has_indirect_buffer: bool = True,
) -> tuple[Literal["indirect", "direct"], str | None]:
    """Select MoE indirect vs direct dispatch mode with canonical fallback reason."""
    if prefer_indirect and has_indirect_fn and has_indirect_args_pass and has_indirect_buffer:
        return ("indirect", None)
    if not prefer_indirect:
        return ("direct", "indirect_disabled")
    if not has_indirect_fn:
        return ("direct", "indirect_unsupported")
    if not has_indirect_args_pass:
        return ("direct", "missing_indirect_args_pass")
    return ("direct", "missing_indirect_buffer")


# ---------------------------------------------------------------------------
# 4. Dispatch-tape descriptor generation for extensions & MoE layers
# ---------------------------------------------------------------------------


def plan_extension_dispatch_tape(
    *,
    layer: int,
    dim: int,
    heads: int,
    head_size: int,
    pos: int,
    sparse_block_size: int = 0,
    sparse_index_heads: int = 0,
    has_sparse_indexer_weights: bool = False,
    gated_streams: int = 0,
    has_hyper_connections: bool = False,
    ngram_ple_dim: int = 0,
    has_ergo_residual: bool = False,
    kv_q8_attn: bool = False,
    kv_q4_attn: bool = False,
    kv_q4_quantize: bool = False,
    kv_heads: int = 1,
) -> list[DispatchOp]:
    """Build ordered `DispatchOp` descriptors for enabled extension passes in a layer."""
    layer_idx = _require_non_neg_int(layer, "layer")
    d = _require_pos_int(dim, "dim")
    h = _require_pos_int(heads, "heads")
    hs = _require_pos_int(head_size, "head_size")
    p = _require_non_neg_int(pos, "pos")
    ops: list[DispatchOp] = []

    if sparse_block_size > 0:
        num_blocks = max(1, _ceil_div(p + 1, sparse_block_size))
        if has_sparse_indexer_weights:
            ih = _require_pos_int(sparse_index_heads, "sparse_index_heads")
            ops.append(DispatchOp("sparse_indexer_project", "sparse_indexer_project", "ssssss_u", ih + 1, 1, 1, layer_idx))
        ops.append(
            DispatchOp("sparse_block_indexer", "sparse_block_indexer", "sss_u", _ceil_div(num_blocks, WORKGROUP_SIZE), 1, 1, layer_idx)
        )
        ops.append(
            DispatchOp("sparse_flash_attn", "sparse_flash_attn", "sssss_u", _ceil_div(hs, WORKGROUP_SIZE), h, 1, layer_idx)
        )

    if kv_q8_attn:
        ops.append(DispatchOp("kv_q8_attn", "kv_q8_0_attn", "ssssss_u", _ceil_div(hs, WORKGROUP_SIZE), h, 1, layer_idx))

    if kv_q4_attn:
        if kv_q4_quantize:
            kvh = _require_pos_int(kv_heads, "kv_heads")
            total_blocks = kvh * max(1, hs >> 5)
            block_pairs = _ceil_div(total_blocks, 2)
            ops.append(
                DispatchOp("kv_q4_quantize", "kv_q4_0_quantize", "sss_u", _ceil_div(block_pairs, WORKGROUP_SIZE), 1, 1, layer_idx)
            )
        ops.append(DispatchOp("kv_q4_attn", "kv_q4_0_attn", "ssssss_u", _ceil_div(hs, WORKGROUP_SIZE), h, 1, layer_idx))

    if gated_streams > 0:
        gs = _require_pos_int(gated_streams, "gated_streams")
        ops.append(DispatchOp("gated_residual_mix", "gated_residual_mix", "sssss_u", _ceil_div(d, WORKGROUP_SIZE), gs, 1, layer_idx))
        if has_hyper_connections:
            ops.append(
                DispatchOp("hyper_connection_mix", "hyper_connection_mix", "ssssss_u", _ceil_div(max(d, gs), WORKGROUP_SIZE), 1, 1, layer_idx)
            )
            ops.append(
                DispatchOp("hyper_connection_combine", "hyper_connection_combine", "ssss_u", _ceil_div(d, WORKGROUP_SIZE), gs, 1, layer_idx)
            )

    if ngram_ple_dim > 0:
        ple = _require_pos_int(ngram_ple_dim, "ngram_ple_dim")
        ops.append(DispatchOp("ngram_ple_step", "ngram_ple_step", "sssssss_u", _ceil_div(ple, WORKGROUP_SIZE), 1, 1, layer_idx))

    if has_ergo_residual:
        ops.append(DispatchOp("ergo_per_dim_residual", "ergo_per_dim_residual", "ssss_u", 1, 1, 1, layer_idx))

    return ops


def plan_moe_layer_dispatch_tape(
    *,
    layer: int,
    tokens: int,
    experts: int,
    top_k: int,
    expert_dim: int,
    dim: int,
    batch: int,
    shared: int = 0,
    shared_dim: int = 0,
    prefer_indirect: bool = False,
    has_indirect_fn: bool = True,
    dynamic_offsets: Sequence[int] = (),
) -> list[DispatchOp]:
    """Build ordered `DispatchOp` descriptors for one layer's Sparse MoE FFN passes."""
    layer_idx = _require_non_neg_int(layer, "layer")
    grid = plan_moe_dispatch_grid(
        experts=experts,
        top_k=top_k,
        expert_dim=expert_dim,
        dim=dim,
        batch=batch,
        tokens=tokens,
    )
    router_layer_offset = layer_idx * experts * dim
    expert_layer_stride = experts * expert_dim * dim
    if router_layer_offset > MAX_U32:
        raise ValueError(f"MoE router layer offset ({router_layer_offset}) exceeds WebGPU u32 range.")
    if expert_layer_stride > MAX_U32:
        raise ValueError(f"MoE expert layer stride ({expert_layer_stride}) exceeds WebGPU u32 range.")

    dyn_list = list(dynamic_offsets)
    has_dyn = len(dyn_list) > 0
    mode, _ = select_moe_dispatch_mode(
        prefer_indirect=prefer_indirect,
        has_indirect_fn=has_indirect_fn,
        has_indirect_args_pass=prefer_indirect,
        has_indirect_buffer=prefer_indirect,
    )
    use_ind = mode == "indirect"

    ops: list[DispatchOp] = [
        DispatchOp("moe_router", "moe_router_topk", "ssss_u", grid["router"][0], grid["router"][1], 1, layer_idx, has_dyn, dyn_list),
    ]
    if use_ind:
        ops.append(DispatchOp("moe_indirect_args", "moe_indirect_args", "ss_u", 1, 1, 1, layer_idx))
    ops.append(
        DispatchOp(
            "moe_gate_up",
            "moe_expert_gate_up",
            "sssssss_u",
            grid["gate_up"][0],
            grid["gate_up"][1],
            1,
            layer_idx,
            has_dyn,
            dyn_list,
            use_ind,
            MOE_INDIRECT_GATE_UP_OFFSET if use_ind else 0,
        )
    )
    ops.append(
        DispatchOp(
            "moe_down_accum",
            "moe_expert_down_accum",
            "ssssss_u",
            grid["down_accum"][0],
            grid["down_accum"][1],
            1,
            layer_idx,
            has_dyn,
            dyn_list,
            use_ind,
            MOE_INDIRECT_DOWN_ACCUM_OFFSET if use_ind else 0,
        )
    )
    if shared > 0 and shared_dim > 0:
        ops.append(
            DispatchOp("moe_shared_gate_up", "moe_shared_expert_gate_up", "ssss_u", _ceil_div(shared_dim, MOE_GROUP_SIZE), tokens, 1, layer_idx)
        )
        ops.append(
            DispatchOp("moe_shared_down_accum", "moe_shared_expert_down_accum", "sssss_u", _ceil_div(dim, MOE_GROUP_SIZE), tokens, 1, layer_idx)
        )
    return ops


# ---------------------------------------------------------------------------
# 5. Pipeline-cache keys, staging buckets, eviction policy & WGSL limits
# ---------------------------------------------------------------------------


def staging_bucket_size(size_bytes: int) -> int:
    """Compute a 256-byte-aligned power-of-2 staging buffer bucket size (min 256 B)."""
    min_bytes = max(MIN_STAGING_BUCKET_BYTES, _ceil_div(max(0, size_bytes), MIN_STAGING_BUCKET_BYTES) * MIN_STAGING_BUCKET_BYTES)
    cap = MIN_STAGING_BUCKET_BYTES
    while cap < min_bytes and cap < MAX_STAGING_BUCKET_BYTES:
        cap *= 2
    return cap if cap >= min_bytes else min_bytes


class StagingEvictionDecision(TypedDict):
    keep: bool
    reason: Literal["pooled", "non_reusable", "exceeds_max_total", "bucket_full", "pool_full"]


def staging_pool_eviction_decision(
    *,
    capacity: int,
    bucket_len: int,
    pooled_bytes: int,
    max_per_bucket: int = DEFAULT_MAX_STAGING_PER_BUCKET,
    max_total_bytes: int = DEFAULT_MAX_STAGING_POOL_BYTES,
    reusable: bool = True,
) -> StagingEvictionDecision:
    """Decide whether a released staging buffer should be pooled or destroyed."""
    if not reusable:
        return {"keep": False, "reason": "non_reusable"}
    if capacity > max_total_bytes:
        return {"keep": False, "reason": "exceeds_max_total"}
    if bucket_len >= max_per_bucket:
        return {"keep": False, "reason": "bucket_full"}
    if pooled_bytes + capacity > max_total_bytes:
        return {"keep": False, "reason": "pool_full"}
    return {"keep": True, "reason": "pooled"}


@dataclass(frozen=True)
class BindGroupEntryKey:
    """Pure identity representation of a GPUBindGroup entry for cache key generation."""

    binding: int
    buffer_id: int
    offset: int = 0
    size: int = -1


def bind_group_cache_key(
    pipeline_id: int,
    entries: Sequence[BindGroupEntryKey],
    *,
    group_index: int = 0,
) -> str:
    """Build canonical bind-group cache key matching `GpuBindGroupCache.keyFor`."""
    parts = [f"p{pipeline_id}@g{group_index}"]
    parts.extend(f"{e.binding}:{e.buffer_id}@{e.offset}:{e.size}" for e in entries)
    return "|".join(parts)


def bind_group_eviction_keys(ordered_keys: Sequence[str], *, max_entries: int) -> list[str]:
    """Return oldest FIFO keys to evict so inserting one new entry keeps size <= max_entries."""
    cap = _require_pos_int(max_entries, "max_entries")
    overflow = len(ordered_keys) - (cap - 1)
    if overflow <= 0:
        return []
    return list(ordered_keys[:overflow])


def compute_cache_hit_rate(hits: int, misses: int) -> float:
    """Compute cache hit rate safely without dividing by zero."""
    h = _require_non_neg_int(hits, "hits")
    m = _require_non_neg_int(misses, "misses")
    total = h + m
    return h / total if total > 0 else 0.0


class WorkgroupSize(TypedDict):
    x: int
    y: int
    z: int
    invocations: int


class WorkgroupLimits(TypedDict, total=False):
    maxComputeWorkgroupSizeX: int
    maxComputeWorkgroupSizeY: int
    maxComputeWorkgroupSizeZ: int
    maxComputeInvocationsPerWorkgroup: int


def parse_workgroup_size(
    code: str,
    constants: Mapping[str, int] | None = None,
) -> WorkgroupSize | None:
    """Parse `@workgroup_size(x[, y[, z]])` from WGSL source with const/override resolution."""
    no_block = _WGSL_BLOCK_COMMENT_RE.sub("", code)
    cleaned = _WGSL_LINE_COMMENT_RE.sub("", no_block)
    wg_match = _WGSL_WORKGROUP_SIZE_RE.search(cleaned)
    if wg_match is None:
        return None
    symbols: dict[str, int] = {}
    for c_match in _WGSL_CONST_INT_RE.finditer(cleaned):
        symbols[c_match.group(1)] = int(c_match.group(2))
    if constants:
        for k, v in constants.items():
            if not isinstance(v, bool) and v > 0:
                symbols[k] = v

    def _resolve(token: str) -> int | None:
        trimmed = token.strip()
        lit = _WGSL_INT_LITERAL_RE.match(trimmed)
        if lit is not None:
            return int(lit.group(1))
        val = symbols.get(trimmed)
        return val if val is not None and val > 0 else None

    parts = [p.strip() for p in wg_match.group(1).split(",") if p.strip()]
    if not parts or len(parts) > 3:
        return None
    x = _resolve(parts[0])
    y = _resolve(parts[1]) if len(parts) >= 2 else 1
    z = _resolve(parts[2]) if len(parts) >= 3 else 1
    if x is None or y is None or z is None or x < 1 or y < 1 or z < 1:
        return None
    return {"x": x, "y": y, "z": z, "invocations": x * y * z}


def validate_workgroup_size_limits(
    code: str,
    limits: WorkgroupLimits | None = None,
    constants: Mapping[str, int] | None = None,
    label: str | None = None,
) -> WorkgroupSize | None:
    """Validate WGSL `@workgroup_size` against device compute limits."""
    size = parse_workgroup_size(code, constants)
    if size is None or limits is None:
        return size
    prefix = f'WGSL "{label}"' if label else "WGSL shader"
    checks: tuple[tuple[str, int, int | None], ...] = (
        ("workgroup_size.x", size["x"], limits.get("maxComputeWorkgroupSizeX")),
        ("workgroup_size.y", size["y"], limits.get("maxComputeWorkgroupSizeY")),
        ("workgroup_size.z", size["z"], limits.get("maxComputeWorkgroupSizeZ")),
    )
    for field_name, actual, limit_val in checks:
        limit_key = f"maxComputeWorkgroupSize{field_name[-1].upper()}"
        if limit_val is not None and actual > limit_val:
            raise ValueError(f"{prefix}: {field_name} ({actual}) exceeds device {limit_key} ({limit_val})")
    inv_limit = limits.get("maxComputeInvocationsPerWorkgroup")
    if inv_limit is not None and size["invocations"] > inv_limit:
        raise ValueError(
            f"{prefix}: workgroup_size total invocations "
            f"({size['x']}x{size['y']}x{size['z']}={size['invocations']}) "
            f"exceeds device maxComputeInvocationsPerWorkgroup ({inv_limit})"
        )
    return size


def format_gpu_scope_error(
    operation: str,
    validation_message: str | None,
    oom_message: str | None,
) -> str | None:
    """Format WebGPU validation / out-of-memory error scope results into a diagnostic message."""
    parts: list[str] = []
    if validation_message:
        parts.append(f"[WebGPU validation]: {validation_message}")
    if oom_message:
        parts.append(f"[WebGPU out-of-memory]: {oom_message}")
    if not parts:
        return None
    return f"{operation}: {'; '.join(parts)}"
