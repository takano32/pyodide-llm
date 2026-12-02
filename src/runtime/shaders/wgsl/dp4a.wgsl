// @module dp4a
// @wesl 0.1
// @exports SDP8AI, blk_sum, blk_dot, BLK
// @source src/runtime/shaders/prompt.ts, src/runtime/shaders/superblocks.ts
//
// Packed 4x8-bit integer dot product (DP4A) primitives for int8, ternary, and K/IQ superblock matmul/matvec.

requires packed_4x8_integer_dot_product;

// Scaled dot product of 32 packed int8 values (8 u32 words per side).
fn SDP8AI(a1: vec4<u32>, b1: vec4<u32>, a2: vec4<u32>, b2: vec4<u32>, scale: f32) -> f32 {
  var local_sum = dot4I8Packed(a1[0], b1[0]);
  local_sum += dot4I8Packed(a1[1], b1[1]);
  local_sum += dot4I8Packed(a1[2], b1[2]);
  local_sum += dot4I8Packed(a1[3], b1[3]);
  local_sum += dot4I8Packed(a2[0], b2[0]);
  local_sum += dot4I8Packed(a2[1], b2[1]);
  local_sum += dot4I8Packed(a2[2], b2[2]);
  local_sum += dot4I8Packed(a2[3], b2[3]);
  return f32(local_sum) * scale;
}

// Sum of 16 packed int8 values.
fn blk_sum(a: vec4<u32>) -> i32 {
  return dot4I8Packed(a[0], 0x01010101u)
    + dot4I8Packed(a[1], 0x01010101u)
    + dot4I8Packed(a[2], 0x01010101u)
    + dot4I8Packed(a[3], 0x01010101u);
}

// Dot product of 16 packed int8 values.
fn blk_dot(a: vec4<u32>, w: vec4<u32>) -> i32 {
  return dot4I8Packed(a[0], w[0])
    + dot4I8Packed(a[1], w[1])
    + dot4I8Packed(a[2], w[2])
    + dot4I8Packed(a[3], w[3]);
}

// Group of 32 superblock weights: two halves of 16 with per-half (scale, min) in s and activation half-sums in sums.
fn BLK(a0: vec4<u32>, w0: vec4<u32>, a1: vec4<u32>, w1: vec4<u32>, s: vec4<f32>, sums: vec2<f32>) -> f32 {
  return f32(blk_dot(a0, w0)) * s.x + f32(blk_dot(a1, w1)) * s.z - s.y * sums.x - s.w * sums.y;
}
