// @module vit_attn
// T879.2, T1066: WebGPU bidirectional multi-head ViT scaled dot-product attention with online softmax
// and arbitrary-resolution / padded patch bounds guards.

struct VitAttnParams {
  num_patches: u32,
  n_heads: u32,
  head_dim: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> va_q: array<f32>;
@group(0) @binding(1) var<storage, read> va_k: array<f32>;
@group(0) @binding(2) var<storage, read> va_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> va_out: array<f32>;
@group(0) @binding(4) var<uniform> va_p: VitAttnParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let q_idx = id.y;
  let h = id.z;
  if (d >= va_p.head_dim || q_idx >= va_p.num_patches || h >= va_p.n_heads || va_p.head_dim == 0u) { return; }
  let total_elems = va_p.n_heads * va_p.num_patches * va_p.head_dim;
  if (total_elems > arrayLength(&va_q) || total_elems > arrayLength(&va_k) || total_elems > arrayLength(&va_v) || total_elems > arrayLength(&va_out)) {
    return;
  }
  let head_base = h * va_p.num_patches * va_p.head_dim;
  let q_base = head_base + q_idx * va_p.head_dim;
  let scale = inverseSqrt(f32(va_p.head_dim));

  var m_max = -3.402823466e38;
  var l_sum = 0.0;
  var acc = 0.0;

  for (var j = 0u; j < va_p.num_patches; j++) {
    let k_base = head_base + j * va_p.head_dim;
    var score = 0.0;
    for (var i = 0u; i < va_p.head_dim; i++) {
      score += va_q[q_base + i] * va_k[k_base + i];
    }
    score *= scale;
    let next_max = max(m_max, score);
    let corr = select(0.0, exp(m_max - next_max), m_max > -1.0e37);
    let w = exp(score - next_max);
    acc = acc * corr + w * va_v[k_base + d];
    l_sum = l_sum * corr + w;
    m_max = next_max;
  }

  va_out[q_base + d] = select(0.0, acc / l_sum, l_sum > 0.0);
}
