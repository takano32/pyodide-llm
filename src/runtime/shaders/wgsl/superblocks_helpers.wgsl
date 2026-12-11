// @module superblocks_helpers
// @wesl 0.1
// @exports blk_byte, blk_word, blk_u16, blk_f16, blk_bits
// @source src/runtime/shaders/superblocks.ts
//
// Unaligned byte, u16, f16, u32, and bit-group readers for llama.cpp K-quant and IQ superblocks.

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
