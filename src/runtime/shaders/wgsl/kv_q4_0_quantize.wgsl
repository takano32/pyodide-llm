// @module kv_q4_0_quantize
// T3139.3.1: WebGPU block-32 symmetric Q4_0 KV cache quantization shader.
// Each invocation quantizes a pair of 32-element blocks (64 floats -> 8 u32 nibble words + 1 u32 packed 2x f16 scale)
// so packed f16 scale writes are race-free without atomics.

struct KvQ4QuantParams {
  n_kv_heads: u32,
  head_size: u32,
  pos: u32,
  blocks_per_head: u32,
  kv_dim_words: u32,
  kv_dim_blocks: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> q4q_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> q4q_quants: array<u32>;
@group(0) @binding(2) var<storage, read_write> q4q_scales: array<u32>;
@group(0) @binding(3) var<uniform> q4q_p: KvQ4QuantParams;

fn quantize_block_q4(src_base: u32, word_base: u32) -> f32 {
  var amax = 0.0;
  for (var i = 0u; i < 32u; i++) {
    let v = q4q_src[src_base + i];
    let a = abs(v);
    if (a > amax) {
      amax = a;
    }
  }
  let sc = amax / 7.0;
  let inv = select(0.0, 1.0 / sc, sc > 0.0);
  for (var w = 0u; w < 4u; w++) {
    var packed = 0u;
    let e0 = src_base + w * 8u;
    for (var lane = 0u; lane < 8u; lane++) {
      let q = clamp(i32(round(q4q_src[e0 + lane] * inv)), -8, 7);
      packed |= u32(q + 8) << (lane * 4u);
    }
    q4q_quants[word_base + w] = packed;
  }
  return sc;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let pair_idx = id.x;
  let total_blocks = q4q_p.kv_dim_blocks;
  if (total_blocks == 0u || q4q_p.head_size == 0u || q4q_p.n_kv_heads == 0u) {
    return;
  }
  let b0 = pair_idx * 2u;
  if (b0 >= total_blocks) {
    return;
  }
  let src_len = arrayLength(&q4q_src);
  let q_len = arrayLength(&q4q_quants);
  let s_len = arrayLength(&q4q_scales);

  let row_word_base = q4q_p.pos * q4q_p.kv_dim_words;
  let row_blk_base = q4q_p.pos * total_blocks;
  let global_pair_idx = (row_blk_base + b0) >> 1u;

  let src0 = b0 * 32u;
  let word0 = row_word_base + b0 * 4u;
  if (src0 + 32u > src_len || word0 + 4u > q_len || global_pair_idx >= s_len) {
    return;
  }
  let s0 = quantize_block_q4(src0, word0);

  var s1 = 0.0;
  let b1 = b0 + 1u;
  if (b1 < total_blocks) {
    let src1 = b1 * 32u;
    let word1 = row_word_base + b1 * 4u;
    if (src1 + 32u <= src_len && word1 + 4u <= q_len) {
      s1 = quantize_block_q4(src1, word1);
    }
  }
  q4q_scales[global_pair_idx] = pack2x16float(vec2<f32>(s0, s1));
}
