// @module moe_expert_down_accum
// @source src/runtime/shaders/moe.ts
// Active expert down projection + weighted accumulation across Top-K slots into out_buf.

struct MoeDownParams {
  dim: u32,
  expert_dim: u32,
  experts: u32,
  top_k: u32,
  out_stride: u32,
  add_residual: u32,
  tokens: u32,
  layer: u32,
  has_bias: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> hidden_in: array<f32>;
@group(0) @binding(1) var<storage, read> w2: array<f32>;
@group(0) @binding(2) var<storage, read> topk_idx: array<u32>;
@group(0) @binding(3) var<storage, read> topk_weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeDownParams;
@group(0) @binding(6) var<storage, read> b2: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let token = id.y;
  if (row >= p.dim || token >= p.tokens) { return; }
  var total = 0.0;
  let slot_base = token * p.top_k;
  for (var k = 0u; k < p.top_k; k++) {
    let slot = slot_base + k;
    let eid = topk_idx[slot];
    let weight = topk_weight[slot];
    let h_base = slot * p.expert_dim;
    let w_base = (p.layer * p.experts + eid) * p.dim * p.expert_dim + row * p.expert_dim;
    var acc = 0.0;
    for (var i = 0u; i < p.expert_dim; i++) {
      acc += w2[w_base + i] * hidden_in[h_base + i];
    }
    if (p.has_bias != 0u) {
      acc += b2[(p.layer * p.experts + eid) * p.dim + row];
    }
    total += weight * acc;
  }
  let out_idx = token * p.out_stride + row;
  if (p.add_residual != 0u) {
    out_buf[out_idx] = out_buf[out_idx] + total;
  } else {
    out_buf[out_idx] = total;
  }
}
