"""T3078: WGSL shader templates, dispatch descriptors, and NumPy references for extended/CPU-fallback ops.

Covers newly added model families and operations that currently fall back to CPU:
- 1D depthwise causal convolution (LFM2/LFM3/Mamba2)
- WKV7 Generalized Delta Rule recurrence step (RWKV-7)
- MLA compressed KV projection (DeepSeek-V2/V3)
- Sigmoid + bias group-limited Top-K MoE router
- Bidirectional non-causal attention mask helper (BERT/Nomic-BERT/ModernBERT)
- ViT patch embedding linear projection
- BitNet ternary dequant-dot helper
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
    "pack_bitnet_ternary_2bit",
    "ref_bidirectional_attn_mask",
    "ref_bitnet_ternary_dequant_dot",
    "ref_depthwise_causal_conv1d",
    "ref_mla_compressed_kv_proj",
    "ref_moe_sigmoid_group_topk",
    "ref_vit_patch_embed_proj",
    "ref_wkv7_step",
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


# ---------------------------------------------------------------------------
# Pure-NumPy reference implementations matching each WGSL template
# ---------------------------------------------------------------------------


def _sigmoid_f32(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-x, np.float32(-80.0), np.float32(80.0))))


def _silu_f32(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return (x * _sigmoid_f32(x)).astype(np.float32)


def ref_depthwise_causal_conv1d(
    x: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike | None = None,
    *,
    apply_silu: bool = False,
) -> NDArray[np.float32]:
    """Reference 1D depthwise causal convolution matching `depthwise_causal_conv1d` WGSL."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    if xf.ndim != 2 or wf.ndim != 2:
        raise ValueError(f"Expected 2D x and weight, got {xf.shape} and {wf.shape}.")
    seq_len, channels = xf.shape
    if wf.shape[0] != channels:
        raise ValueError(f"Channel mismatch: x has {channels}, weight has {wf.shape[0]}.")
    kernel_size = wf.shape[1]
    bf = np.asarray(bias, dtype=np.float32) if bias is not None else None
    if bf is not None and bf.shape != (channels,):
        raise ValueError(f"Bias shape mismatch: expected ({channels},), got {bf.shape}.")

    padded = np.pad(xf, ((kernel_size - 1, 0), (0, 0)), mode="constant")
    out = np.zeros((seq_len, channels), dtype=np.float32)
    for t in range(seq_len):
        window = padded[t : t + kernel_size, :]  # (kernel_size, channels)
        acc = np.sum(window * wf.T, axis=0, dtype=np.float32)
        if bf is not None:
            acc = acc + bf
        out[t] = acc
    if apply_silu:
        out = _silu_f32(out)
    return out


def ref_wkv7_step(
    state: ArrayLike,
    w: ArrayLike,
    kk: ArrayLike,
    a_vec: ArrayLike,
    v: ArrayLike,
    k_tilde: ArrayLike,
    r: ArrayLike,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reference RWKV-7 WKV7 recurrence step matching `wkv7_step` WGSL.

    Args:
        state: `(n_heads, head_dim, head_dim)` recurrent state matrix.
        w, kk, a_vec, v, k_tilde, r: `(n_heads, head_dim)` step vectors.
    """
    s = np.asarray(state, dtype=np.float32)
    if s.ndim != 3 or s.shape[1] != s.shape[2]:
        raise ValueError(f"state must have shape (n_heads, head_dim, head_dim), got {s.shape}.")
    expected = (s.shape[0], s.shape[1])
    wf = np.asarray(w, dtype=np.float32)
    kkf = np.asarray(kk, dtype=np.float32)
    af = np.asarray(a_vec, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    ktf = np.asarray(k_tilde, dtype=np.float32)
    rf = np.asarray(r, dtype=np.float32)
    for name, arr in (("w", wf), ("kk", kkf), ("a_vec", af), ("v", vf), ("k_tilde", ktf), ("r", rf)):
        if arr.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {arr.shape}.")

    s_dot_kk = np.einsum("hij,hj->hi", s, kkf)
    new_state = (
        s * wf[:, None, :]
        - s_dot_kk[:, :, None] * (kkf * af)[:, None, :]
        + vf[:, :, None] * ktf[:, None, :]
    ).astype(np.float32)
    y = np.einsum("hij,hj->hi", new_state, rf).astype(np.float32)
    return new_state, y


def ref_mla_compressed_kv_proj(
    x: ArrayLike,
    w_dkv: ArrayLike,
    w_kr: ArrayLike,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reference MLA compressed KV & RoPE key projection matching `mla_compressed_kv_proj` WGSL."""
    xf = np.asarray(x, dtype=np.float32)
    dkv = np.asarray(w_dkv, dtype=np.float32)
    kr = np.asarray(w_kr, dtype=np.float32)
    if xf.ndim != 1 or dkv.ndim != 2 or kr.ndim != 2:
        raise ValueError("Expected 1D x and 2D projection matrices w_dkv, w_kr.")
    if dkv.shape[1] != xf.shape[0] or kr.shape[1] != xf.shape[0]:
        raise ValueError(f"Input dim mismatch: x={xf.shape}, w_dkv={dkv.shape}, w_kr={kr.shape}.")
    c_kv = np.asarray(dkv @ xf, dtype=np.float32)
    k_rope = np.asarray(kr @ xf, dtype=np.float32)
    return c_kv, k_rope


def ref_moe_sigmoid_group_topk(
    logits: ArrayLike,
    bias: ArrayLike,
    *,
    n_groups: int,
    topk_groups: int,
    top_k: int,
    routed_scaling: float = 1.0,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Reference sigmoid + bias group-limited Top-K MoE router matching `moe_sigmoid_group_topk` WGSL."""
    lf = np.asarray(logits, dtype=np.float32)
    bf = np.asarray(bias, dtype=np.float32)
    if lf.ndim != 1 or bf.shape != lf.shape:
        raise ValueError(f"logits and bias must be matching 1D arrays, got {lf.shape} and {bf.shape}.")
    n_experts = lf.shape[0]
    if n_groups <= 0 or n_experts % n_groups != 0:
        raise ValueError(f"n_experts ({n_experts}) must be divisible by positive n_groups ({n_groups}).")
    if topk_groups <= 0 or topk_groups > n_groups:
        raise ValueError(f"topk_groups ({topk_groups}) must be in [1, {n_groups}].")
    group_size = n_experts // n_groups
    if top_k <= 0 or top_k > topk_groups * group_size:
        raise ValueError(f"top_k ({top_k}) exceeds active expert pool {topk_groups * group_size}.")

    scores = _sigmoid_f32(lf)
    biased = scores + bf
    grouped_biased = biased.reshape(n_groups, group_size)
    if group_size > 1:
        top2 = np.partition(grouped_biased, -2, axis=1)[:, -2:]
        group_scores = np.sum(top2, axis=1)
    else:
        group_scores = grouped_biased[:, 0]

    # Deterministic tie-breaking by ascending group index matching WGSL scan.
    used_groups: set[int] = set()
    active_mask = np.zeros(n_experts, dtype=bool)
    for _ in range(topk_groups):
        best_g = -1
        best_val = -np.inf
        for g in range(n_groups):
            if g not in used_groups and float(group_scores[g]) > best_val:
                best_val = float(group_scores[g])
                best_g = g
        used_groups.add(best_g)
        active_mask[best_g * group_size : (best_g + 1) * group_size] = True

    picked_indices = np.empty(top_k, dtype=np.int32)
    picked_weights = np.empty(top_k, dtype=np.float32)
    available = active_mask.copy()
    for k in range(top_k):
        best_e = -1
        best_b = -np.inf
        for i in range(n_experts):
            if available[i] and float(biased[i]) > best_b:
                best_b = float(biased[i])
                best_e = i
        available[best_e] = False
        picked_indices[k] = best_e
        picked_weights[k] = scores[best_e]

    total_w = float(np.sum(picked_weights))
    if total_w > 0.0:
        picked_weights = (picked_weights * np.float32(routed_scaling / total_w)).astype(np.float32)
    else:
        picked_weights.fill(0.0)
    return picked_indices, picked_weights


def ref_bidirectional_attn_mask(
    scores: ArrayLike,
    padding_mask: ArrayLike,
    *,
    mask_value: float = -1e9,
) -> NDArray[np.float32]:
    """Reference non-causal bidirectional attention mask matching `bidirectional_attn_mask` WGSL."""
    sf = np.array(scores, dtype=np.float32, copy=True)
    pm = np.asarray(padding_mask, dtype=np.uint32)
    if sf.ndim != 3 or sf.shape[1] != sf.shape[2]:
        raise ValueError(f"scores must have shape (n_heads, seq_len, seq_len), got {sf.shape}.")
    if pm.shape != (sf.shape[1],):
        raise ValueError(f"padding_mask must have shape ({sf.shape[1]},), got {pm.shape}.")
    invalid_keys = pm == 0
    sf[:, :, invalid_keys] = np.float32(mask_value)
    return sf


def ref_vit_patch_embed_proj(
    patches: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike | None = None,
) -> NDArray[np.float32]:
    """Reference ViT patch embedding linear projection matching `vit_patch_embed_proj` WGSL."""
    pf = np.asarray(patches, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    if pf.ndim != 2 or wf.ndim != 2:
        raise ValueError(f"Expected 2D patches and weight, got {pf.shape} and {wf.shape}.")
    if pf.shape[1] != wf.shape[1]:
        raise ValueError(f"Patch dim mismatch: patches={pf.shape}, weight={wf.shape}.")
    out = np.asarray(pf @ wf.T, dtype=np.float32)
    if bias is not None:
        bf = np.asarray(bias, dtype=np.float32)
        if bf.shape != (wf.shape[0],):
            raise ValueError(f"Bias shape mismatch: expected ({wf.shape[0]},), got {bf.shape}.")
        out = (out + bf[None, :]).astype(np.float32)
    return out


def pack_bitnet_ternary_2bit(values: ArrayLike) -> NDArray[np.uint32]:
    """Pack ternary weights in {-1, 0, +1} into uint32 words (16 values per word, 2 bits each)."""
    arr = np.asarray(values, dtype=np.int32).reshape(-1)
    if np.any(~np.isin(arr, (-1, 0, 1))):
        raise ValueError("Ternary weights must contain only -1, 0, or +1.")
    n_words = math.ceil(arr.size / 16) if arr.size > 0 else 0
    words = np.zeros(n_words, dtype=np.uint32)
    for i, v in enumerate(arr):
        code = 0 if v == -1 else (2 if v == 1 else 1)
        words[i // 16] |= np.uint32(code << ((i % 16) * 2))
    return words


def ref_bitnet_ternary_dequant_dot(
    packed_codes: ArrayLike,
    x: ArrayLike,
    *,
    scale: float,
    num_elems: int | None = None,
) -> float:
    """Reference BitNet ternary dequant-dot matching `bitnet_ternary_dequant_dot` WGSL."""
    words = np.asarray(packed_codes, dtype=np.uint32).reshape(-1)
    xf = np.asarray(x, dtype=np.float32).reshape(-1)
    n = xf.size if num_elems is None else int(num_elems)
    if n < 0 or n > xf.size:
        raise ValueError(f"num_elems ({n}) must be in [0, {xf.size}].")
    if n > words.size * 16:
        raise ValueError(f"packed_codes holds {words.size * 16} values, fewer than num_elems={n}.")
    total = np.float32(0.0)
    for i in range(n):
        code = int((int(words[i // 16]) >> ((i % 16) * 2)) & 0x3)
        w = np.float32(-1.0) if code == 0 else (np.float32(1.0) if code == 2 else np.float32(0.0))
        total = np.float32(total + w * xf[i])
    return float(total * np.float32(scale))
