"""WGSL shader templates, descriptors, and structural validation for extended/fallback ops."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from engine.gpu_layouts import (
    BindGroupBindingSpec,
    extract_wgsl_bindings,
    group0_layout_signature,
    strip_wgsl_comments,
)

__all__ = [
    "EXTENDED_SHADERS_BY_NAME",
    "EXTENDED_SHADER_CATALOG",
    "ExtendedShaderSpec",
    "extended_shader_registry_json",
    "validate_wgsl_structure",
]

_WORKGROUP_SIZE_RE = re.compile(
    r"@compute\s+@workgroup_size\(\s*(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*\)\s*"
    r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)


@dataclass(frozen=True)
class ExtendedShaderSpec:
    """Descriptor for an extended/fallback WebGPU compute kernel."""

    name: str
    family: str
    entry_point: str
    workgroup_size: tuple[int, int, int]
    description: str
    wgsl: str
    fallback_status: str = "cpu_fallback_template"

    @property
    def bindings(self) -> tuple[BindGroupBindingSpec, ...]:
        grouped = extract_wgsl_bindings(self.wgsl)
        return grouped.get(0, ())

    @property
    def layout_signature(self) -> str | None:
        return group0_layout_signature(self.wgsl)

    def dispatch_groups(self, x: int, y: int = 1, z: int = 1) -> tuple[int, int, int]:
        """Compute ceiling workgroup dispatch counts for the requested problem dimensions."""
        if x <= 0 or y <= 0 or z <= 0:
            raise ValueError(f"Dispatch item counts must be positive, got ({x}, {y}, {z}).")
        wx, wy, wz = self.workgroup_size
        return (
            math.ceil(x / wx),
            math.ceil(y / wy),
            math.ceil(z / wz),
        )


def validate_wgsl_structure(wgsl: str, *, expected_entry_point: str | None = None) -> dict[str, Any]:
    """Validate structural properties of a WGSL compute shader string.

    Checks balanced delimiters (`{}`, `()`, `[]`), presence of `@compute @workgroup_size(...)`,
    unique `@group/@binding` declarations, and optional entry-point name match.
    """
    cleaned = strip_wgsl_comments(wgsl)

    # Check delimiter balance.
    pairs = {")": "(", "}": "{", "]": "["}
    stack: list[str] = []
    for ch in cleaned:
        if ch in ("(", "{", "["):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                raise ValueError(f"Unbalanced WGSL delimiter: unexpected {ch!r}.")
            stack.pop()
    if stack:
        raise ValueError(f"Unbalanced WGSL delimiters remaining unclosed: {stack!r}.")

    matches = list(_WORKGROUP_SIZE_RE.finditer(cleaned))
    if not matches:
        raise ValueError("WGSL shader is missing a valid '@compute @workgroup_size(...) fn <name>(' declaration.")

    entry_points: list[str] = []
    workgroup_sizes: list[tuple[int, int, int]] = []
    for m in matches:
        wx = int(m.group(1))
        wy = int(m.group(2)) if m.group(2) is not None else 1
        wz = int(m.group(3)) if m.group(3) is not None else 1
        if wx <= 0 or wy <= 0 or wz <= 0:
            raise ValueError(f"Invalid non-positive workgroup_size: ({wx}, {wy}, {wz}).")
        workgroup_sizes.append((wx, wy, wz))
        entry_points.append(m.group(4))

    if expected_entry_point is not None and expected_entry_point not in entry_points:
        raise ValueError(
            f"Expected entry point {expected_entry_point!r} not found in WGSL entry points {entry_points!r}."
        )

    # Validates @group/@binding uniqueness and range.
    grouped = extract_wgsl_bindings(wgsl)
    sig = group0_layout_signature(wgsl)
    return {
        "entry_points": entry_points,
        "workgroup_sizes": workgroup_sizes,
        "binding_count": sum(len(items) for items in grouped.values()),
        "group0_signature": sig,
    }


# ---------------------------------------------------------------------------
# WGSL shader templates
# ---------------------------------------------------------------------------

_WGSL_DEPTHWISE_CAUSAL_CONV1D = """
struct Conv1dParams {
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
    flags: u32, // bit 0: has_bias, bit 1: apply_silu
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Conv1dParams;

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-clamp(v, -80.0, 80.0)));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.seq_len * params.channels;
    if (idx >= total) {
        return;
    }
    let t = idx / params.channels;
    let c = idx % params.channels;
    var acc = 0.0;
    if ((params.flags & 1u) != 0u) {
        acc = bias[c];
    }
    let w_base = c * params.kernel_size;
    for (var k: u32 = 0u; k < params.kernel_size; k = k + 1u) {
        let offset = i32(t) - i32(params.kernel_size - 1u - k);
        if (offset >= 0) {
            acc = acc + x[u32(offset) * params.channels + c] * weight[w_base + k];
        }
    }
    if ((params.flags & 2u) != 0u) {
        acc = silu(acc);
    }
    out[idx] = acc;
}
""".strip()

_WGSL_WKV7_STEP = """
struct Wkv7Params {
    n_heads: u32,
    head_dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> kk: array<f32>;
@group(0) @binding(3) var<storage, read> a_vec: array<f32>;
@group(0) @binding(4) var<storage, read> v: array<f32>;
@group(0) @binding(5) var<storage, read> k_tilde: array<f32>;
@group(0) @binding(6) var<storage, read> r: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> params: Wkv7Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let total_rows = params.n_heads * params.head_dim;
    if (row >= total_rows) {
        return;
    }
    let h = row / params.head_dim;
    let i = row % params.head_dim;
    let d = params.head_dim;
    let h_base = h * d;
    let s_base = (h * d + i) * d;

    // Dot product of previous state row with normalized key kk.
    var s_dot_kk = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        s_dot_kk = s_dot_kk + state[s_base + j] * kk[h_base + j];
    }

    // Generalized Delta Rule:
    // S_t[i, j] = S_{t-1}[i, j] * w[j] - (S_{t-1} @ kk)[i] * (kk[j] * a[j]) + v[i] * k_tilde[j]
    let vi = v[h_base + i];
    var yi = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        let idx = s_base + j;
        let updated = state[idx] * w[h_base + j]
            - s_dot_kk * (kk[h_base + j] * a_vec[h_base + j])
            + vi * k_tilde[h_base + j];
        state[idx] = updated;
        yi = yi + updated * r[h_base + j];
    }
    y[h_base + i] = yi;
}
""".strip()

_WGSL_MLA_COMPRESSED_KV_PROJ = """
struct MlaProjParams {
    dim: u32,
    kv_lora_rank: u32,
    qk_rope_head_dim: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w_dkv: array<f32>;
@group(0) @binding(2) var<storage, read> w_kr: array<f32>;
@group(0) @binding(3) var<storage, read_write> c_kv: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_rope: array<f32>;
@group(0) @binding(5) var<uniform> params: MlaProjParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    let total_out = params.kv_lora_rank + params.qk_rope_head_dim;
    if (out_idx >= total_out) {
        return;
    }
    if (out_idx < params.kv_lora_rank) {
        let base = out_idx * params.dim;
        var acc = 0.0;
        for (var k: u32 = 0u; k < params.dim; k = k + 1u) {
            acc = acc + w_dkv[base + k] * x[k];
        }
        c_kv[out_idx] = acc;
    } else {
        let r_idx = out_idx - params.kv_lora_rank;
        let base = r_idx * params.dim;
        var acc = 0.0;
        for (var k: u32 = 0u; k < params.dim; k = k + 1u) {
            acc = acc + w_kr[base + k] * x[k];
        }
        k_rope[r_idx] = acc;
    }
}
""".strip()

_WGSL_MOE_SIGMOID_GROUP_TOPK = """
struct MoeRouterParams {
    n_experts: u32,
    n_groups: u32,
    topk_groups: u32,
    top_k: u32,
    routed_scaling: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_weights: array<f32>;
@group(0) @binding(4) var<uniform> params: MoeRouterParams;

fn sigmoid(v: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(v, -80.0, 80.0)));
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let n = params.n_experts;
    let group_size = n / params.n_groups;
    var active_mask: array<u32, 256>;
    var scores: array<f32, 256>;
    var biased: array<f32, 256>;
    var group_scores: array<f32, 64>;
    var group_used: array<u32, 64>;

    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let s = sigmoid(logits[i]);
        scores[i] = s;
        biased[i] = s + bias[i];
        active_mask[i] = 0u;
    }

    // Score each group by top-2 biased sum (or max when group_size == 1).
    for (var g: u32 = 0u; g < params.n_groups; g = g + 1u) {
        let start = g * group_size;
        var best1 = -1e30;
        var best2 = -1e30;
        for (var j: u32 = 0u; j < group_size; j = j + 1u) {
            let val = biased[start + j];
            if (val > best1) {
                best2 = best1;
                best1 = val;
            } else if (val > best2) {
                best2 = val;
            }
        }
        if (group_size > 1u) {
            group_scores[g] = best1 + best2;
        } else {
            group_scores[g] = best1;
        }
        group_used[g] = 0u;
    }

    // Enable topk_groups groups.
    for (var pick: u32 = 0u; pick < params.topk_groups; pick = pick + 1u) {
        var best_g = 0u;
        var best_val = -1e30;
        for (var g: u32 = 0u; g < params.n_groups; g = g + 1u) {
            if (group_used[g] == 0u && group_scores[g] > best_val) {
                best_val = group_scores[g];
                best_g = g;
            }
        }
        group_used[best_g] = 1u;
        let start = best_g * group_size;
        for (var j: u32 = 0u; j < group_size; j = j + 1u) {
            active_mask[start + j] = 1u;
        }
    }

    // Select top_k experts among active groups using biased scores.
    var sum_w = 0.0;
    for (var k: u32 = 0u; k < params.top_k; k = k + 1u) {
        var best_e = 0u;
        var best_b = -1e30;
        for (var i: u32 = 0u; i < n; i = i + 1u) {
            if (active_mask[i] == 1u && biased[i] > best_b) {
                best_b = biased[i];
                best_e = i;
            }
        }
        active_mask[best_e] = 2u;
        out_indices[k] = best_e;
        let w = scores[best_e];
        out_weights[k] = w;
        sum_w = sum_w + w;
    }

    let inv = select(0.0, params.routed_scaling / sum_w, sum_w > 0.0);
    for (var k: u32 = 0u; k < params.top_k; k = k + 1u) {
        out_weights[k] = out_weights[k] * inv;
    }
}
""".strip()

_WGSL_BIDIRECTIONAL_ATTN_MASK = """
struct AttnMaskParams {
    n_heads: u32,
    seq_len: u32,
    mask_value: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read_write> scores: array<f32>;
@group(0) @binding(1) var<storage, read> padding_mask: array<u32>;
@group(0) @binding(2) var<uniform> params: AttnMaskParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_heads * params.seq_len * params.seq_len;
    if (idx >= total) {
        return;
    }
    let key_pos = idx % params.seq_len;
    // Non-causal bidirectional mask: allow all valid key positions regardless of query position.
    if (padding_mask[key_pos] == 0u) {
        scores[idx] = params.mask_value;
    }
}
""".strip()

_WGSL_VIT_PATCH_EMBED_PROJ = """
struct VitPatchParams {
    num_patches: u32,
    patch_dim: u32,
    hidden_dim: u32,
    has_bias: u32,
};

@group(0) @binding(0) var<storage, read> patches: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: VitPatchParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_patches * params.hidden_dim;
    if (idx >= total) {
        return;
    }
    let p = idx / params.hidden_dim;
    let h = idx % params.hidden_dim;
    let p_base = p * params.patch_dim;
    let w_base = h * params.patch_dim;
    var acc = 0.0;
    if (params.has_bias != 0u) {
        acc = bias[h];
    }
    for (var k: u32 = 0u; k < params.patch_dim; k = k + 1u) {
        acc = acc + patches[p_base + k] * weight[w_base + k];
    }
    out[idx] = acc;
}
""".strip()

_WGSL_BITNET_TERNARY_DEQUANT_DOT = """
struct BitnetParams {
    num_elems: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> packed_codes: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: BitnetParams;

var<workgroup> wg_sums: array<f32, 64>;

// 2-bit ternary code mapping: 0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0.
fn decode_ternary(code: u32) -> f32 {
    if (code == 0u) {
        return -1.0;
    }
    if (code == 2u) {
        return 1.0;
    }
    return 0.0;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    if (wid.x != 0u) {
        return;
    }
    var acc = 0.0;
    let n = params.num_elems;
    for (var i: u32 = lid.x; i < n; i = i + 64u) {
        let word = packed_codes[i / 16u];
        let shift = (i % 16u) * 2u;
        let code = (word >> shift) & 3u;
        acc = acc + decode_ternary(code) * x[i];
    }
    wg_sums[lid.x] = acc;
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            wg_sums[lid.x] = wg_sums[lid.x] + wg_sums[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        out[0] = wg_sums[0] * params.scale;
    }
}
""".strip()

EXTENDED_SHADER_CATALOG: tuple[ExtendedShaderSpec, ...] = (
    ExtendedShaderSpec(
        name="depthwise_causal_conv1d",
        family="lfm2/lfm3/mamba2",
        entry_point="main",
        workgroup_size=(64, 1, 1),
        description="1D depthwise causal convolution with optional bias and SiLU activation.",
        wgsl=_WGSL_DEPTHWISE_CAUSAL_CONV1D,
    ),
    ExtendedShaderSpec(
        name="wkv7_step",
        family="rwkv7",
        entry_point="main",
        workgroup_size=(64, 1, 1),
        description="RWKV-7 WKV7 Generalized Delta Rule recurrence state update and output projection.",
        wgsl=_WGSL_WKV7_STEP,
    ),
    ExtendedShaderSpec(
        name="mla_compressed_kv_proj",
        family="deepseek_v2/deepseek_v3",
        entry_point="main",
        workgroup_size=(64, 1, 1),
        description="Multi-Head Latent Attention (MLA) compressed KV latent and RoPE key projection.",
        wgsl=_WGSL_MLA_COMPRESSED_KV_PROJ,
    ),
    ExtendedShaderSpec(
        name="moe_sigmoid_group_topk",
        family="deepseek_v3/moe",
        entry_point="main",
        workgroup_size=(1, 1, 1),
        description="Sigmoid + bias group-limited Top-K MoE router with normalized scaling.",
        wgsl=_WGSL_MOE_SIGMOID_GROUP_TOPK,
    ),
    ExtendedShaderSpec(
        name="bidirectional_attn_mask",
        family="bert/nomic_bert/modernbert",
        entry_point="main",
        workgroup_size=(64, 1, 1),
        description="Non-causal bidirectional attention padding mask helper.",
        wgsl=_WGSL_BIDIRECTIONAL_ATTN_MASK,
    ),
    ExtendedShaderSpec(
        name="vit_patch_embed_proj",
        family="vit/vlm",
        entry_point="main",
        workgroup_size=(64, 1, 1),
        description="ViT flattened patch embedding linear projection with optional bias.",
        wgsl=_WGSL_VIT_PATCH_EMBED_PROJ,
    ),
    ExtendedShaderSpec(
        name="bitnet_ternary_dequant_dot",
        family="bitnet",
        entry_point="main",
        workgroup_size=(64, 1, 1),
        description="BitNet 2-bit packed ternary (-1, 0, +1) dequantize-and-dot helper.",
        wgsl=_WGSL_BITNET_TERNARY_DEQUANT_DOT,
    ),
)

EXTENDED_SHADERS_BY_NAME: dict[str, ExtendedShaderSpec] = {
    spec.name: spec for spec in EXTENDED_SHADER_CATALOG
}


def extended_shader_registry_json() -> list[dict[str, Any]]:
    """Serialize extended shader metadata for JS/TS runtime inspection and dashboards."""
    return [
        {
            "name": spec.name,
            "family": spec.family,
            "entryPoint": spec.entry_point,
            "workgroupSize": list(spec.workgroup_size),
            "layoutSignature": spec.layout_signature,
            "fallbackStatus": spec.fallback_status,
            "description": spec.description,
            "bindings": [
                {"binding": b.binding, "bufferType": b.buffer_type}
                for b in spec.bindings
            ],
        }
        for spec in EXTENDED_SHADER_CATALOG
    ]
