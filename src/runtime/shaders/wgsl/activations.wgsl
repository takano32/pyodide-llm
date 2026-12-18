// @module activations
// @wesl 0.1
// @exports silu, gelu_tanh, gelu_erf, softcap
// @source src/runtime/shaders/steps.ts, src/runtime/shaders/fused.ts
//
// Elementwise activation and logit softcapping primitives.
// gelu_tanh and gelu_erf adapted from llama.cpp (ggml/src/ggml-webgpu/wgsl-shaders/unary.wgsl, glu.wgsl, MIT).

const p_erf: f32 = 0.3275911;
const a1_erf: f32 = 0.254829592;
const a2_erf: f32 = -0.284496736;
const a3_erf: f32 = 1.421413741;
const a4_erf: f32 = -1.453152027;
const a5_erf: f32 = 1.061405429;
const SQRT_2_INV: f32 = 0.7071067811865476;

fn silu(v: f32) -> f32 {
  return v / (1.0 + exp(clamp(-v, -88.0, 88.0)));
}

fn gelu_tanh(v: f32) -> f32 {
  return 0.5 * v * (1.0 + tanh(clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -9.010913, 9.010913)));
}

fn gelu_erf(a: f32) -> f32 {
  let a_div_sqr2 = a * SQRT_2_INV;
  let sign_x = sign(a_div_sqr2);
  let x = abs(a_div_sqr2);
  let t = 1.0 / (1.0 + p_erf * x);
  let y = 1.0 - (((((a5_erf * t + a4_erf) * t + a3_erf) * t + a2_erf) * t + a1_erf) * t * exp(-x * x));
  let erf_approx = sign_x * y;
  return 0.5 * a * (1.0 + erf_approx);
}

fn softcap(logit: f32, cap: f32) -> f32 {
  if ((bitcast<u32>(logit) & 0x7f800000u) == 0x7f800000u || cap <= 0.0) {
    return logit;
  }
  return cap * tanh(clamp(logit / cap, -9.010913, 9.010913));
}
