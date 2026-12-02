// @module quantize
// @wesl 0.1
// @exports FLOAT_MAGNITUDE, packed, scale_word, widened_six
// @source src/runtime/shaders/steps.ts, src/runtime/shaders/rotate.ts, src/runtime/shaders/fuseddp4a.ts
//
// Activation int8 packing, NaN/Inf-preserving group scale encoding, and int6-to-int8 widening helpers.
// scale_word NaN/Inf bit test adapted from TensorFlow.js (Apache-2.0).

const FLOAT_MAGNITUDE: u32 = 0x7fffffffu;

fn packed(v: vec4<i32>) -> u32 {
  let b = bitcast<vec4<u32>>(v) & vec4<u32>(0xffu);
  return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}

fn scale_word(magnitude: u32, scale: f32) -> u32 {
  return select(bitcast<u32>(scale), magnitude | 0x00400000u, magnitude >= 0x7f800000u);
}

// Four int8 values from the low nibbles of low's bytes and the 2-bit pair at bit (0, 2, 4, or 6) of top's bytes.
fn widened_six(low: u32, top: u32, bit: u32) -> u32 {
  return ((low & 0x0f0f0f0fu) << 2u) | ((top << (6u - bit)) & 0xc0c0c0c0u);
}
