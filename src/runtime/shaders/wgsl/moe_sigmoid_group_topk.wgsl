// @module moe_sigmoid_group_topk
// @source src/runtime/shaders/extended-kernels-2.ts
// Sigmoid + bias group-limited Top-K MoE router with normalized scaling (DeepSeek-V3).

struct MoeRouterParams {
    n_experts: u32,
    n_groups: u32,
    topk_groups: u32,
    top_k: u32,
    routed_scaling: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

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
