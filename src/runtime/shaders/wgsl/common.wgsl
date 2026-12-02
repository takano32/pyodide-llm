// @module common
// @wesl 0.1
// @exports Step, Norm, Size, halves
// @source src/runtime/shaders/common.ts, src/runtime/shaders/steps.ts, src/runtime/shaders/attention.ts
//
// Shared uniform structs and float16 cache unpacking helper used across layer and attention shaders.

struct Step {
  tokens: u32,
  pos: u32,
  unused0: u32,
  unused1: u32,
}

struct Norm {
  size: u32,
  at: u32,
  eps: f32,
  unused: u32,
}

struct Size {
  n: u32,
  unused0: u32,
  unused1: u32,
  unused2: u32,
}

// Unpack a pair of u32 words (four float16 values packed via pack2x16float) into vec4<f32>.
fn halves(pair: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(unpack2x16float(pair.x), unpack2x16float(pair.y));
}
