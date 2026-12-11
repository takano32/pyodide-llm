// @module superblocks_iq
// @wesl 0.1
// @exports iq_signs, iq_eight, iq_four, iq_shifted, iq_nl
// @source src/runtime/shaders/superblocks.ts
//
// Codebook lookup and sign-unpacking WGSL helpers for llama.cpp IQ1/IQ2/IQ3/IQ4_XS superblocks.

@group(0) @binding(1) var<storage, read> grid: array<u32>;

// the factors of four signs, bit j of bits the j-th
fn iq_signs(bits: u32) -> vec4<i32> {
  return vec4<i32>(1) - 2 * vec4<i32>((vec4<u32>(bits) >> vec4<u32>(0u, 1u, 2u, 3u)) & vec4<u32>(1u));
}

// the 8 values of the grid from word at, with their signs: two words of packed int8
fn iq_eight(at: u32, signs: u32) -> vec2<u32> {
  return vec2<u32>(pack4xI8(unpack4xI8(grid[at]) * iq_signs(signs)), pack4xI8(unpack4xI8(grid[at + 1u]) * iq_signs(signs >> 4u)));
}

// the 4 values of the grid at word at, with their signs: a word of packed int8
fn iq_four(at: u32, signs: u32) -> u32 {
  return pack4xI8(unpack4xI8(grid[at]) * iq_signs(signs));
}

// the 8 values of the grid from word at, each 8 v + 1, or 8 v - 1 where minus: two words of packed int8
fn iq_shifted(at: u32, minus: u32) -> vec2<u32> {
  let shift = vec4<i32>(1 - 2 * i32(minus));
  return vec2<u32>(pack4xI8(unpack4xI8(grid[at]) * 8 + shift), pack4xI8(unpack4xI8(grid[at + 1u]) * 8 + shift));
}

// IQ4NL's values of four 4-bit codes, a code a byte of q: a word of packed int8
fn iq_nl(q: u32) -> u32 {
  var out = 0u;
  for (var j = 0u; j < 4u; j++) {
    let code = (q >> (8u * j)) & 15u;
    out |= ((grid[8448u + code / 4u] >> (8u * (code % 4u))) & 255u) << (8u * j);
  }
  return out;
}
