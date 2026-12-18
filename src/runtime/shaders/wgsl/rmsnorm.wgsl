// @module rmsnorm
// @wesl 0.1
// @exports partial, wg_reduce_sum_64, rms_inv_scale
// @source src/runtime/shaders/steps.ts, src/runtime/shaders/fuseddp4a.ts
//
// Workgroup-64 tree reduction and RMS inverse scale helper for RMSNorm, LayerNorm, and NORM_QUANTIZE.
// Adapted from llama.cpp (ggml/src/ggml-webgpu/wgsl-shaders/rms_norm_mul.wgsl, MIT).

var<workgroup> partial: array<f32, 64>;

fn wg_reduce_sum_64(t: u32) -> f32 {
  for (var half = 32u; half > 0u; half >>= 1u) {
    if (t < half) {
      partial[t] += partial[t + half];
    }
    workgroupBarrier();
  }
  return partial[0];
}

fn rms_inv_scale(sum_squares: f32, size: u32, eps: f32) -> f32 {
  if (size == 0u) {
    return 0.0;
  }
  return 1.0 / sqrt(sum_squares / f32(size) + eps);
}
