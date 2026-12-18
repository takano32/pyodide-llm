// @module ergo_moe
// T845.1.4, T1063: Amazon Ergo Sigmoid MoE router WGSL compute kernel
// (selection-only bias + norm_topk + routed_scaling_factor + deterministic lowest-index tie-breaking).

struct ErgoMoeRouterParams {
  dim: u32,
  experts: u32,
  top_k: u32,
  norm_topk: u32,
  layer_offset: u32,
  x_stride: u32,
  tokens: u32,
  has_bias: u32,
  scaling_factor: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> em_x: array<f32>;
@group(0) @binding(1) var<storage, read> em_router: array<f32>;
@group(0) @binding(2) var<storage, read> em_bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> em_topk_idx: array<u32>;
@group(0) @binding(4) var<storage, read_write> em_topk_weight: array<f32>;
@group(0) @binding(5) var<uniform> em_p: ErgoMoeRouterParams;

var<workgroup> em_probs_smem: array<f32, 256>;
var<workgroup> em_sel_smem: array<f32, 256>;
var<workgroup> em_used_smem: array<u32, 256>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let token = wg.x;
  let tid = lid.x;
  let n_exp = min(em_p.experts, 256u);
  if (token >= em_p.tokens || n_exp == 0u) { return; }
  if (em_p.dim == 0u) { return; }
  let x_base = token * em_p.x_stride;
  let r_base = em_p.layer_offset;
  let bias_base = r_base / em_p.dim;

  for (var e = tid; e < n_exp; e += 64u) {
    var acc = 0.0;
    let row = r_base + e * em_p.dim;
    for (var i = 0u; i < em_p.dim; i++) {
      acc += em_router[row + i] * em_x[x_base + i];
    }
    let clamped = clamp(acc, -60.0, 60.0);
    let prob = 1.0 / (1.0 + exp(-clamped));
    em_probs_smem[e] = prob;
    var b = 0.0;
    if (em_p.has_bias != 0u) {
      b = em_bias[bias_base + e];
    }
    em_sel_smem[e] = prob + b;
    em_used_smem[e] = 0u;
  }
  workgroupBarrier();

  if (tid == 0u) {
    let safe_topk = min(em_p.top_k, n_exp);
    let out_base = token * em_p.top_k;
    var w_sum = 0.0;
    for (var k = 0u; k < safe_topk; k++) {
      var found = false;
      var best_e = 0u;
      var best_s = -3.402823466e38;
      for (var e = 0u; e < n_exp; e++) {
        if (em_used_smem[e] != 0u) { continue; }
        let s = em_sel_smem[e];
        if (!found || s > best_s) {
          best_s = s;
          best_e = e;
          found = true;
        }
      }
      let w = em_probs_smem[best_e];
      em_topk_idx[out_base + k] = best_e;
      em_topk_weight[out_base + k] = w;
      em_used_smem[best_e] = 1u;
      w_sum += w;
    }
    let norm_scale = select(1.0, 1.0 / w_sum, em_p.norm_topk != 0u && w_sum > 0.0);
    let total_scale = norm_scale * em_p.scaling_factor;
    for (var k = 0u; k < safe_topk; k++) {
      em_topk_weight[out_base + k] = em_topk_weight[out_base + k] * total_scale;
    }
  }
}
