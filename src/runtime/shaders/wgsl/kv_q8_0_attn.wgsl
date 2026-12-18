// @module kv_q8_0_attn
// T909.2.2: WebGPU decode attention shader reading block-32 Q8_0 quantized K/V caches.
// Quants are stored packed 4x int8 per u32; scales are packed 2x f16 per u32 via unpack2x16float.

struct KvQ8AttnParams {
  n_heads: u32,
  n_kv_heads: u32,
  head_size: u32,
  pos: u32,
  blocks_per_head: u32,
  kv_dim_words: u32,
  kv_dim_blocks: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> q8_q: array<f32>;
@group(0) @binding(1) var<storage, read> q8_k_quants: array<u32>;
@group(0) @binding(2) var<storage, read> q8_k_scales: array<u32>;
@group(0) @binding(3) var<storage, read> q8_v_quants: array<u32>;
@group(0) @binding(4) var<storage, read> q8_v_scales: array<u32>;
@group(0) @binding(5) var<storage, read_write> q8_out: array<f32>;
@group(0) @binding(6) var<uniform> q8_p: KvQ8AttnParams;

fn unpack_i8(word: u32, lane: u32) -> f32 {
  let shifted = bitcast<i32>(word << (24u - lane * 8u)) >> 24;
  return f32(shifted);
}

fn read_f16_scale(packed: u32, idx: u32) -> f32 {
  let pair = unpack2x16float(packed);
  if ((idx & 1u) == 0u) {
    return pair.x;
  }
  return pair.y;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let h = id.y;
  if (h >= q8_p.n_heads || d >= q8_p.head_size) { return; }
  if (q8_p.head_size == 0u || q8_p.n_kv_heads == 0u) { return; }

  let kv_mul = max(q8_p.n_heads / q8_p.n_kv_heads, 1u);
  let kvh = min(h / kv_mul, q8_p.n_kv_heads - 1u);
  let q_base = h * q8_p.head_size;
  let scale_inv = inverseSqrt(f32(q8_p.head_size));
  let head_words = q8_p.head_size >> 2u;
  let head_blocks = q8_p.blocks_per_head;
  let d_word = d >> 2u;
  let d_lane = d & 3u;
  let d_block = d >> 5u;

  // Online softmax over positions 0..pos inclusive
  var max_score = -3.4028234e38;
  var sum_exp = 0.0;
  var acc = 0.0;

  for (var t = 0u; t <= q8_p.pos; t++) {
    let k_word_base = t * q8_p.kv_dim_words + kvh * head_words;
    let k_blk_base = t * q8_p.kv_dim_blocks + kvh * head_blocks;
    var dot = 0.0;
    for (var b = 0u; b < head_blocks; b++) {
      let k_blk_idx = k_blk_base + b;
      let sc = read_f16_scale(q8_k_scales[k_blk_idx >> 1u], k_blk_idx);
      var b_dot = 0.0;
      let w0 = b * 8u;
      let elem0 = b * 32u;
      for (var w = 0u; w < 8u; w++) {
        let word = q8_k_quants[k_word_base + w0 + w];
        let e = elem0 + w * 4u;
        b_dot += q8_q[q_base + e + 0u] * unpack_i8(word, 0u);
        b_dot += q8_q[q_base + e + 1u] * unpack_i8(word, 1u);
        b_dot += q8_q[q_base + e + 2u] * unpack_i8(word, 2u);
        b_dot += q8_q[q_base + e + 3u] * unpack_i8(word, 3u);
      }
      dot += b_dot * sc;
    }
    let score = dot * scale_inv;

    let v_word = q8_v_quants[k_word_base + d_word];
    let v_blk_idx = k_blk_base + d_block;
    let v_sc = read_f16_scale(q8_v_scales[v_blk_idx >> 1u], v_blk_idx);
    let v_val = unpack_i8(v_word, d_lane) * v_sc;

    if (score > max_score) {
      let corr = exp(max_score - score);
      sum_exp = sum_exp * corr + 1.0;
      acc = acc * corr + v_val;
      max_score = score;
    } else {
      let w = exp(score - max_score);
      sum_exp += w;
      acc += w * v_val;
    }
  }

  q8_out[q_base + d] = select(0.0, acc / sum_exp, sum_exp > 0.0);
}
