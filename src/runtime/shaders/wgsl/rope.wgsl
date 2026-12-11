// @module rope
// @wesl 0.1
// @exports rope_pair, pack_kv_pair
// @source src/runtime/shaders/steps.ts, src/runtime/shaders/fused.ts
//
// Rotary Position Embedding (RoPE) pair rotation and float16 KV-cache packing helpers.

fn rope_pair(v0: f32, v1: f32, c: f32, s: f32) -> vec2<f32> {
  return vec2<f32>(v0 * c - v1 * s, v0 * s + v1 * c);
}

fn pack_kv_pair(v0: f32, v1: f32) -> u32 {
  return pack2x16float(clamp(vec2<f32>(v0, v1), vec2<f32>(-65504.0), vec2<f32>(65504.0)));
}
