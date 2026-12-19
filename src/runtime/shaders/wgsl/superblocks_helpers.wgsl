// @module superblocks_helpers
// @wesl 0.1
// @exports blk_byte, blk_word, blk_u16, blk_f16, blk_bits, k_blk_scales, q4_k_blk_values, q2_k_blk_values, q2_k_blk_scales, q3_k_blk_values, q3_scale, q3_k_blk_scales, q5_k_blk_values, q6_k_blk_values, q6_k_blk_scales, blk_trit, tq1_0_value, tq1_0_blk_values, tq1_0_blk_scales, tq2_0_blk_values, tq2_0_blk_scales, q8_1_blk_values, q8_1_blk_scales, q8_k_blk_values, q8_k_blk_scales
// @source src/runtime/shaders/superblocks.ts
//
// Unaligned byte, u16, f16, u32, bit-group, K-quant, and extended-block readers for llama.cpp superblocks.

@group(0) @binding(0) var<storage, read> b: array<u32>;

// a byte of the weights
fn blk_byte(at: u32) -> u32 {
  return (b[at / 4u] >> (8u * (at % 4u))) & 255u;
}

// the four bytes from byte at
fn blk_word(at: u32) -> u32 {
  let shift = 8u * (at % 4u);
  if (shift == 0u) {
    return b[at / 4u];
  }
  return (b[at / 4u] >> shift) | (b[at / 4u + 1u] << (32u - shift));
}

// the two bytes from byte at (without reading past the buffer when at % 4 == 2 on the last word)
fn blk_u16(at: u32) -> u32 {
  let shift = 8u * (at % 4u);
  let lo = b[at / 4u] >> shift;
  if (shift <= 16u) {
    return lo & 65535u;
  }
  return (lo | (b[at / 4u + 1u] << 8u)) & 65535u;
}

// the float16 at byte at
fn blk_f16(at: u32) -> f32 {
  return unpack2x16float(blk_u16(at)).x;
}

// 16 values of 2 or 4 bits from byte at on, each the bits at shift of its byte
fn blk_bits(at: u32, shift: u32, mask: u32) -> vec4<u32> {
  return vec4<u32>(
    (blk_word(at) >> shift) & mask,
    (blk_word(at + 4u) >> shift) & mask,
    (blk_word(at + 8u) >> shift) & mask,
    (blk_word(at + 12u) >> shift) & mask,
  );
}

// Shared Q4_K / Q5_K scale & min decoder (get_scale_min_k4).
fn k_blk_scales(block: u32, g: u32) -> vec4<f32> {
  var s: u32;
  var m: u32;
  if (g < 4u) {
    s = blk_byte(block + 4u + g) & 63u;
    m = blk_byte(block + 8u + g) & 63u;
  } else {
    s = (blk_byte(block + 8u + g) & 15u) | ((blk_byte(block + g) >> 6u) << 4u);
    m = (blk_byte(block + 8u + g) >> 4u) | ((blk_byte(block + 4u + g) >> 6u) << 4u);
  }
  let scale = blk_f16(block) * f32(s);
  let least = blk_f16(block + 2u) * f32(m);
  return vec4<f32>(scale, least, scale, least);
}

// Q4_K values
fn q4_k_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  return blk_bits(block + 16u + 32u * (g / 2u) + 16u * col, 4u * (g % 2u), 0x0F0F0F0Fu);
}

// Q2_K values & scales
fn q2_k_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  return blk_bits(block + 16u + 32u * (g / 4u) + 16u * col, 2u * (g % 4u), 0x03030303u);
}

fn q2_k_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block + 80u);
  let dmin = blk_f16(block + 82u);
  let first = blk_byte(block + 2u * g);
  let second = blk_byte(block + 2u * g + 1u);
  return vec4<f32>(d * f32(first & 15u), dmin * f32(first >> 4u), d * f32(second & 15u), dmin * f32(second >> 4u));
}

// Q3_K values & scales
fn q3_k_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let low = blk_bits(block + 32u + 32u * (g / 4u) + 16u * col, 2u * (g % 4u), 0x03030303u);
  let high = blk_bits(block + 16u * col, g, 0x01010101u) << vec4<u32>(2u);
  let q = low | high;
  return vec4<u32>(
    pack4xI8(unpack4xI8(q[0]) - vec4<i32>(4)),
    pack4xI8(unpack4xI8(q[1]) - vec4<i32>(4)),
    pack4xI8(unpack4xI8(q[2]) - vec4<i32>(4)),
    pack4xI8(unpack4xI8(q[3]) - vec4<i32>(4)),
  );
}

fn q3_scale(block: u32, k: u32) -> f32 {
  let low = select(blk_byte(block + 96u + k - 8u) >> 4u, blk_byte(block + 96u + k) & 15u, k < 8u);
  let high = (blk_byte(block + 104u + (k & 3u)) >> (2u * (k >> 2u))) & 3u;
  return f32(i32(low | (high << 4u)) - 32);
}

fn q3_k_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block + 108u);
  return vec4<f32>(d * q3_scale(block, 2u * g), 0.0, d * q3_scale(block, 2u * g + 1u), 0.0);
}

// Q5_K values
fn q5_k_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let low = blk_bits(block + 48u + 32u * (g / 2u) + 16u * col, 4u * (g % 2u), 0x0F0F0F0Fu);
  let high = blk_bits(block + 16u + 16u * col, g, 0x01010101u) << vec4<u32>(4u);
  return low | high;
}

// Q6_K values & scales
fn q6_k_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let h = g / 4u;
  let r = g % 4u;
  let low = blk_bits(block + 64u * h + 32u * (r & 1u) + 16u * col, 4u * (r >> 1u), 0x0F0F0F0Fu);
  let high = blk_bits(block + 128u + 32u * h + 16u * col, 2u * r, 0x03030303u) << vec4<u32>(4u);
  let q = low | high;
  return vec4<u32>(
    pack4xI8(unpack4xI8(q[0]) - vec4<i32>(32)),
    pack4xI8(unpack4xI8(q[1]) - vec4<i32>(32)),
    pack4xI8(unpack4xI8(q[2]) - vec4<i32>(32)),
    pack4xI8(unpack4xI8(q[3]) - vec4<i32>(32)),
  );
}

fn q6_k_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block + 208u);
  let s0 = (i32(blk_byte(block + 192u + 2u * g)) << 24u) >> 24u;
  let s1 = (i32(blk_byte(block + 193u + 2u * g)) << 24u) >> 24u;
  return vec4<f32>(d * f32(s0), 0.0, d * f32(s1), 0.0);
}

// TQ1_0 ternary base-3 block values & scales
fn blk_trit(at: u32, digit: u32) -> i32 {
  var left = blk_byte(at);
  for (var i = 0u; i < digit; i = i + 1u) {
    left = (left * 3u) & 255u;
  }
  return i32(((left * 3u) >> 8u) & 255u) - 1;
}

fn tq1_0_value(block: u32, idx: u32) -> i32 {
  if (idx < 160u) {
    return blk_trit(block + (idx % 32u), idx / 32u);
  }
  if (idx < 240u) {
    let j = idx - 160u;
    return blk_trit(block + 32u + (j % 16u), j / 16u);
  }
  let j = idx - 240u;
  return blk_trit(block + 48u + (j % 4u), j / 4u);
}

fn tq1_0_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let base = 32u * g + 16u * col;
  return vec4<u32>(
    pack4xI8(vec4<i32>(tq1_0_value(block, base), tq1_0_value(block, base + 1u), tq1_0_value(block, base + 2u), tq1_0_value(block, base + 3u))),
    pack4xI8(vec4<i32>(tq1_0_value(block, base + 4u), tq1_0_value(block, base + 5u), tq1_0_value(block, base + 6u), tq1_0_value(block, base + 7u))),
    pack4xI8(vec4<i32>(tq1_0_value(block, base + 8u), tq1_0_value(block, base + 9u), tq1_0_value(block, base + 10u), tq1_0_value(block, base + 11u))),
    pack4xI8(vec4<i32>(tq1_0_value(block, base + 12u), tq1_0_value(block, base + 13u), tq1_0_value(block, base + 14u), tq1_0_value(block, base + 15u))),
  );
}

fn tq1_0_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block + 52u);
  return vec4<f32>(d, 0.0, d, 0.0);
}

// TQ2_0 ternary 2-bit block values & scales
fn tq2_0_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let q = blk_bits(block + 32u * (g / 4u) + 16u * col, 2u * (g % 4u), 0x03030303u);
  return vec4<u32>(
    pack4xI8(unpack4xI8(q[0]) - vec4<i32>(1)),
    pack4xI8(unpack4xI8(q[1]) - vec4<i32>(1)),
    pack4xI8(unpack4xI8(q[2]) - vec4<i32>(1)),
    pack4xI8(unpack4xI8(q[3]) - vec4<i32>(1)),
  );
}

fn tq2_0_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block + 64u);
  return vec4<f32>(d, 0.0, d, 0.0);
}

// Q8_1 block values & scales
fn q8_1_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let at = block + 4u + 16u * col;
  return vec4<u32>(blk_word(at), blk_word(at + 4u), blk_word(at + 8u), blk_word(at + 12u));
}

fn q8_1_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block);
  return vec4<f32>(d, 0.0, d, 0.0);
}

// Q8_K block values & scales
fn q8_k_blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let at = block + 4u + 32u * g + 16u * col;
  return vec4<u32>(blk_word(at), blk_word(at + 4u), blk_word(at + 8u), blk_word(at + 12u));
}

fn q8_k_blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = bitcast<f32>(blk_word(block));
  return vec4<f32>(d, 0.0, d, 0.0);
}
