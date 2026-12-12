// @module ergo_residual
// T845.2.3, T1065: Amazon Ergo post-sublayer RMSNorm + per-dim learned gate residual add into FP32 residual stream.
// Preserves uniform control flow across both workgroupBarrier() calls and guards dim==0 / eps<=0.

struct ErgoResidualParams {
  dim: u32,
  use_sigmoid: u32,
  eps: f32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read_write> er_residual: array<f32>;
@group(0) @binding(1) var<storage, read> er_sublayer: array<f32>;
@group(0) @binding(2) var<storage, read> er_norm_out: array<f32>;
@group(0) @binding(3) var<storage, read> er_gate: array<f32>;
@group(0) @binding(4) var<uniform> er_p: ErgoResidualParams;

var<workgroup> er_ss: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  var local_ss = 0.0;
  for (var i = tid; i < er_p.dim; i += 64u) {
    let v = er_sublayer[i];
    local_ss += v * v;
  }
  er_ss[tid] = local_ss;
  workgroupBarrier();
  if (tid == 0u) {
    var total = 0.0;
    for (var t = 0u; t < 64u; t++) { total += er_ss[t]; }
    let safe_dim = max(er_p.dim, 1u);
    let safe_eps = max(er_p.eps, 1e-12);
    er_ss[0] = inverseSqrt(total / f32(safe_dim) + safe_eps);
  }
  workgroupBarrier();
  let inv = er_ss[0];
  for (var i = tid; i < er_p.dim; i += 64u) {
    let y_norm = er_sublayer[i] * inv * er_norm_out[i];
    let g_raw = er_gate[i];
    let g = select(g_raw, 1.0 / (1.0 + exp(-clamp(g_raw, -60.0, 60.0))), er_p.use_sigmoid != 0u);
    er_residual[i] = er_residual[i] + g * y_norm;
  }
}
