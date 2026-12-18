// @module mla_attn_subgroup
// T1060: Subgroup-optimized WebGPU decode attention shader for DeepSeek MLA compressed latent KV cache.
// Cooperatively reduces the (c_kv || k_rope) dot product across workgroup lanes using subgroupAdd +
// workgroup shared memory, eliminating redundant KV-cache reads across latent output channels.

enable subgroups;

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

var<workgroup> sg_partials: array<f32, 64>;
var<workgroup> shared_score: f32;

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(workgroup_id) wid: vec3u,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) sg_size: u32,
) {
  let tid = lid.x;
  let h = wid.y;
  let c_tile = wid.x * 64u;
  let c = c_tile + tid;
  if (h >= mla_p.n_heads || mla_p.qk_head_dim == 0u) { return; }

  let q_abs_base = h * mla_p.kv_lora_rank;
  let q_rope_base = h * mla_p.qk_rope_head_dim;
  let scale_inv = inverseSqrt(f32(mla_p.qk_head_dim));
  let sg_id = tid / max(sg_size, 1u);
  let num_sgs = (64u + max(sg_size, 1u) - 1u) / max(sg_size, 1u);

  var max_score = -3.4028234e38;
  var sum_exp = 0.0;
  var acc = 0.0;

  for (var t = 0u; t <= mla_p.pos; t++) {
    let slot_base = t * mla_p.slot_dim;
    var partial = 0.0;
    for (var j = tid; j < mla_p.kv_lora_rank; j += 64u) {
      partial += mla_q_abs[q_abs_base + j] * mla_kv_cache[slot_base + j];
    }
    for (var r = tid; r < mla_p.qk_rope_head_dim; r += 64u) {
      partial += mla_q_rope[q_rope_base + r] * mla_kv_cache[slot_base + mla_p.kv_lora_rank + r];
    }

    let sg_sum = subgroupAdd(partial);
    if (sg_lane == 0u) {
      sg_partials[sg_id] = sg_sum;
    }
    workgroupBarrier();

    if (tid == 0u) {
      var dot = 0.0;
      for (var s = 0u; s < num_sgs; s++) {
        dot += sg_partials[s];
      }
      shared_score = dot * scale_inv;
    }
    workgroupBarrier();

    let score = shared_score;
    var c_val = 0.0;
    if (c < mla_p.kv_lora_rank) {
      c_val = mla_kv_cache[slot_base + c];
    }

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

  if (c < mla_p.kv_lora_rank) {
    let inv_sum = select(0.0, 1.0 / sum_exp, sum_exp > 0.0);
    mla_latent_out[h * mla_p.kv_lora_rank + c] = acc * inv_sum;
  }
}
