// @module matvec_ternary_helpers
// @wesl 0.1
// @exports dot32, ternary_codes, table_word, table_codes
// @source src/runtime/shaders/matvec.ts
//
// Shared DP4A 32-element dot product and 2-bit ternary unpacking helpers for benchmark matvec shaders.

requires packed_4x8_integer_dot_product;

var<workgroup> code_table: array<u32, 256>;

// Integer dot product of 32 packed int8 values.
fn dot32(a1: vec4<u32>, b1: vec4<u32>, a2: vec4<u32>, b2: vec4<u32>) -> i32 {
  var local_sum = dot4I8Packed(a1[0], b1[0]);
  local_sum += dot4I8Packed(a1[1], b1[1]);
  local_sum += dot4I8Packed(a1[2], b1[2]);
  local_sum += dot4I8Packed(a1[3], b1[3]);
  local_sum += dot4I8Packed(a2[0], b2[0]);
  local_sum += dot4I8Packed(a2[1], b2[1]);
  local_sum += dot4I8Packed(a2[2], b2[2]);
  local_sum += dot4I8Packed(a2[3], b2[3]);
  return local_sum;
}

// Spread 16 two-bit ternary codes into 16 bytes of 0..2 across vec4<u32>.
fn ternary_codes(codes: u32) -> vec4<u32> {
  var bits = unpack4xU8(codes);
  bits = (bits | (bits << vec4<u32>(12u))) & vec4<u32>(0x000f000fu);
  return (bits | (bits << vec4<u32>(6u))) & vec4<u32>(0x03030303u);
}

// Build workgroup lookup table word for a byte of 4 ternary codes (code - 1 as signed int8).
fn table_word(four: u32) -> u32 {
  var word = 0u;
  for (var i = 0u; i < 4u; i++) {
    word |= ((((four >> (2u * i)) & 3u) + 255u) & 255u) << (8u * i);
  }
  return word;
}

// Unpack 16 two-bit ternary codes into 16 signed int8 bytes via workgroup lookup table.
fn table_codes(codes: u32) -> vec4<u32> {
  let bytes = unpack4xU8(codes);
  return vec4<u32>(code_table[bytes[0]], code_table[bytes[1]], code_table[bytes[2]], code_table[bytes[3]]);
}
