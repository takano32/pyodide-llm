// @module moe_shared_expert_down_accum
// @source src/runtime/shaders/moe.ts
// MoE shared expert down projection + optional sigmoid gate accumulation into out_buf.

struct MoeSharedDownParams {
  dim: u32,
  shared_dim: u32,
  x_stride: u32,
  out_stride: u32,
  tokens: u32,
  layer: u32,
  has_shared_gate: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> hidden_in: array<f32>;
@group(0) @binding(1) var<storage, read> sw2: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> shared_gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeSharedDownParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let token = id.y;
  if (row >= p.dim || token >= p.tokens) { return; }
  let h_base = token * p.shared_dim;
  let w_base = (p.layer * p.dim + row) * p.shared_dim;
  var acc = 0.0;
  for (var i = 0u; i < p.shared_dim; i++) {
    acc += sw2[w_base + i] * hidden_in[h_base + i];
  }
  if (p.has_shared_gate != 0u) {
    let g_base = p.layer * p.dim;
    let x_base = token * p.x_stride;
    var g_dot = 0.0;
    for (var j = 0u; j < p.dim; j++) {
      g_dot += shared_gate[g_base + j] * x_in[x_base + j];
    }
    let gate = 1.0 / (1.0 + exp(clamp(-g_dot, -80.0, 80.0)));
    acc *= gate;
  }
  let out_idx = token * p.out_stride + row;
  out_buf[out_idx] = out_buf[out_idx] + acc;
}
