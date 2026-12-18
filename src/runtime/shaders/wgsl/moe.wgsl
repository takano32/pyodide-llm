// @module moe
// T836.4.1, T1063: Sparse MoE WGSL compute kernels (router + softmax Top-K with deterministic lowest-index tie-breaking).

struct MoeRouterParams {
  dim: u32,
  experts: u32,
  top_k: u32,
  norm_topk: u32,
  layer_offset: u32,
  x_stride: u32,
  tokens: u32,
  has_bias: u32,
}

@group(0) @binding(0) var<storage, read> moe_x: array<f32>;
@group(0) @binding(1) var<storage, read> moe_router: array<f32>;
@group(0) @binding(2) var<storage, read_write> moe_topk_idx: array<u32>;
@group(0) @binding(3) var<storage, read_write> moe_topk_weight: array<f32>;
@group(0) @binding(4) var<uniform> moe_rp: MoeRouterParams;
@group(0) @binding(5) var<storage, read> moe_router_bias: array<f32>;

var<workgroup> moe_logits_smem: array<f32, 256>;
var<workgroup> moe_probs_smem: array<f32, 256>;
var<workgroup> moe_used_smem: array<u32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let token = wg.x;
  let tid = lid.x;
  let n_exp = min(moe_rp.experts, 256u);
  if (token >= moe_rp.tokens || n_exp == 0u) { return; }
  if (moe_rp.dim == 0u) { return; }
  let x_base = token * moe_rp.x_stride;
  let r_base = moe_rp.layer_offset;
  let bias_base = r_base / moe_rp.dim;

  for (var e = tid; e < n_exp; e += 64u) {
    var acc = 0.0;
    let row = r_base + e * moe_rp.dim;
    for (var i = 0u; i < moe_rp.dim; i++) {
      acc += moe_router[row + i] * moe_x[x_base + i];
    }
    if (moe_rp.has_bias != 0u) {
      acc += moe_router_bias[bias_base + e];
    }
    moe_logits_smem[e] = acc;
    moe_used_smem[e] = 0u;
  }
  workgroupBarrier();

  if (tid == 0u) {
    var max_v = moe_logits_smem[0];
    for (var e = 1u; e < n_exp; e++) {
      max_v = max(max_v, moe_logits_smem[e]);
    }
    var sum_v = 0.0;
    for (var e = 0u; e < n_exp; e++) {
      let p = exp(moe_logits_smem[e] - max_v);
      moe_probs_smem[e] = p;
      sum_v += p;
    }
    let inv_sum = select(0.0, 1.0 / sum_v, sum_v > 0.0);
    for (var e = 0u; e < n_exp; e++) {
      moe_probs_smem[e] = moe_probs_smem[e] * inv_sum;
    }

    let safe_topk = min(moe_rp.top_k, n_exp);
    let out_base = token * moe_rp.top_k;
    var w_sum = 0.0;
    for (var k = 0u; k < safe_topk; k++) {
      var found = false;
      var best_e = 0u;
      var best_p = -1.0;
      for (var e = 0u; e < n_exp; e++) {
        if (moe_used_smem[e] != 0u) { continue; }
        let p = moe_probs_smem[e];
        if (!found || p > best_p) {
          best_p = p;
          best_e = e;
          found = true;
        }
      }
      moe_topk_idx[out_base + k] = best_e;
      moe_topk_weight[out_base + k] = best_p;
      moe_used_smem[best_e] = 1u;
      w_sum += best_p;
    }
    if (moe_rp.norm_topk != 0u && w_sum > 0.0) {
      let inv_w = 1.0 / w_sum;
      for (var k = 0u; k < safe_topk; k++) {
        moe_topk_weight[out_base + k] = moe_topk_weight[out_base + k] * inv_w;
      }
    }
  }
}
