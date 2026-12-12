// @module llama4_attn
// llama4_attn.wgsl (T960.3.2, T1061): WebGPU compute kernel for Llama 4 Attention
// Supports NoPE global layers with long-context query temperature scaling and
// RoPE Chunked Local Attention (`[chunk_start, pos]`) with safe 4K-16K+ boundary guards.

struct Llama4AttnParams {
  n_heads: u32,
  n_kv_heads: u32,
  head_dim: u32,
  pos: u32,
  chunk_size: u32,
  is_nope: u32,
  floor_scale: f32,
  attn_scale: f32,
}

@group(0) @binding(0) var<uniform> params: Llama4AttnParams;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  if (h >= params.n_heads || params.head_dim == 0u) {
    return;
  }

  let safe_kv_heads = max(params.n_kv_heads, 1u);
  let group = max(params.n_heads / safe_kv_heads, 1u);
  let kv_h = min(h / group, safe_kv_heads - 1u);
  let q_base = h * params.head_dim;
  let q_len = arrayLength(&q_buf);
  let out_len = arrayLength(&out_buf);
  if (q_base + params.head_dim > q_len || q_base + params.head_dim > out_len) {
    return;
  }

  let k_len = arrayLength(&k_cache);
  let v_len = arrayLength(&v_cache);
  let kv_stride = safe_kv_heads * params.head_dim;
  let max_kv_slots = min(k_len, v_len) / kv_stride;
  if (max_kv_slots == 0u) {
    return;
  }
  let safe_pos = min(params.pos, max_kv_slots - 1u);

  var temp: f32 = 1.0;
  var start_pos: u32 = 0u;
  if (params.is_nope != 0u) {
    let safe_floor = max(params.floor_scale, 1.0);
    let bucket = floor((f32(safe_pos) + 1.0) / safe_floor);
    temp = log(bucket + 1.0) * params.attn_scale + 1.0;
    start_pos = 0u;
  } else {
    let safe_chunk = max(params.chunk_size, 1u);
    start_pos = (safe_pos / safe_chunk) * safe_chunk;
  }

  let scale = (1.0 / sqrt(f32(params.head_dim))) * temp;

  // Online softmax over [start_pos .. safe_pos]
  var max_score: f32 = -3.402823466e+38;
  var sum_exp: f32 = 0.0;

  for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
    out_buf[q_base + d] = 0.0;
  }

  for (var t: u32 = start_pos; t <= safe_pos; t = t + 1u) {
    let kv_base = (t * safe_kv_heads + kv_h) * params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      dot = dot + q_buf[q_base + d] * k_cache[kv_base + d];
    }
    let score = dot * scale;
    if (score > max_score) {
      let rescale = select(exp(max_score - score), 0.0, max_score < -1.0e+30);
      sum_exp = sum_exp * rescale + 1.0;
      for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
        out_buf[q_base + d] = out_buf[q_base + d] * rescale + v_cache[kv_base + d];
      }
      max_score = score;
    } else {
      let w = exp(score - max_score);
      sum_exp = sum_exp + w;
      for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
        out_buf[q_base + d] = out_buf[q_base + d] + w * v_cache[kv_base + d];
      }
    }
  }

  let inv_sum = select(0.0, 1.0 / sum_exp, sum_exp > 0.0);
  for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
    out_buf[q_base + d] = out_buf[q_base + d] * inv_sum;
  }
}
