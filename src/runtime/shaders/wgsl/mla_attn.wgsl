// @module mla_attn
// T957.2.3: WebGPU decode attention shader reading DeepSeek MLA compressed latent KV cache.
// Cache slot layout per position t: [c_kv (kv_lora_rank) || k_rope (qk_rope_head_dim)] in f32.
// Computes online-softmax attention over positions 0..pos using absorbed q_abs and decoupled q_rope,
// outputting the attended latent context (n_heads * kv_lora_rank) for projection through W_UV.

struct MlaAttnParams {
  n_heads: u32,
  kv_lora_rank: u32,
  qk_rope_head_dim: u32,
  qk_head_dim: u32,
  pos: u32,
  slot_dim: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> mla_q_abs: array<f32>;
@group(0) @binding(1) var<storage, read> mla_q_rope: array<f32>;
@group(0) @binding(2) var<storage, read> mla_kv_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> mla_latent_out: array<f32>;
@group(0) @binding(4) var<uniform> mla_p: MlaAttnParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let c = id.x;
  let h = id.y;
  if (h >= mla_p.n_heads || c >= mla_p.kv_lora_rank) { return; }
  if (mla_p.qk_head_dim == 0u) { return; }

  let q_abs_base = h * mla_p.kv_lora_rank;
  let q_rope_base = h * mla_p.qk_rope_head_dim;
  let scale_inv = inverseSqrt(f32(mla_p.qk_head_dim));

  var max_score = -3.4028234e38;
  var sum_exp = 0.0;
  var acc = 0.0;

  for (var t = 0u; t <= mla_p.pos; t++) {
    let slot_base = t * mla_p.slot_dim;
    var dot = 0.0;
    for (var j = 0u; j < mla_p.kv_lora_rank; j++) {
      dot += mla_q_abs[q_abs_base + j] * mla_kv_cache[slot_base + j];
    }
    for (var r = 0u; r < mla_p.qk_rope_head_dim; r++) {
      dot += mla_q_rope[q_rope_base + r] * mla_kv_cache[slot_base + mla_p.kv_lora_rank + r];
    }
    let score = dot * scale_inv;
    let c_val = mla_kv_cache[slot_base + c];

    if (score > max_score) {
      let rescale = select(0.0, exp(max_score - score), max_score > -1.0e37);
      sum_exp = sum_exp * rescale + 1.0;
      acc = acc * rescale + c_val;
      max_score = score;
    } else {
      let w = exp(score - max_score);
      sum_exp += w;
      acc += w * c_val;
    }
  }

  let inv_sum = select(0.0, 1.0 / sum_exp, sum_exp > 0.0);
  mla_latent_out[h * mla_p.kv_lora_rank + c] = acc * inv_sum;
}
