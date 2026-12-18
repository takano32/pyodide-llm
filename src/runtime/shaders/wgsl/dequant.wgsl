// @module dequant
// @wesl 0.1
// @exports get_byte_i32, ternary_packed, iq_seven, iq_signs
// @source src/runtime/shaders/prompttiles.ts, src/runtime/shaders/superblocks.ts
//
// Weight unpacking and dequantization primitives for int8, ternary PQ2_0, and llama.cpp IQ codebooks.
// get_byte_i32 and ternary_packed adapted from llama.cpp (MIT).

fn get_byte_i32(value: u32, index: u32) -> i32 {
  return bitcast<i32>(((value >> ((index & 3u) * 8u)) & 0xFFu) << 24u) >> 24u;
}

// Unpack 16 2-bit ternary codes in one u32 into 16 signed int8 values (-1, 0, +1, +2) packed in vec4<u32>.
fn ternary_packed(codes: u32) -> vec4<u32> {
  var bits = unpack4xU8(codes);
  bits = (bits | (bits << vec4<u32>(12u))) & vec4<u32>(0x000f000fu);
  bits = (bits | (bits << vec4<u32>(6u))) & vec4<u32>(0x03030303u);
  return (bits + vec4<u32>(0x7f7f7f7fu)) ^ vec4<u32>(0x80808080u);
}

// Expand 7 sign bits with an 8th parity bit (llama.cpp ksigns_iq2xs).
fn iq_seven(bits: u32) -> u32 {
  return bits | ((countOneBits(bits) & 1u) << 7u);
}

// Convert 4 sign bits into {-1, +1} factors in vec4<i32>.
fn iq_signs(bits: u32) -> vec4<i32> {
  return vec4<i32>(1) - 2 * vec4<i32>((vec4<u32>(bits) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u));
}
