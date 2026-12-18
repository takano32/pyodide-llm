// WASM SIMD128 kernels for a llama2.c-style transformer (AssemblyScript).
// Loaded into Pyodide with ctypes as an Emscripten side module, they work in place on NumPy-owned memory.
// No static data and no std math on purpose: nothing relocates a data segment in this hand-made side module.
//
// T356: this file is the window. The kernels are in kernel/, by what they are, and every one of them is named here:
// what this file exports is what the module exports, in this order (the order they had as one file, which is the
// order of the binary's exports: the built files are the same to the byte as before the division). A new kernel is
// written in the file of its kind and added to a line here; a new file of kernel/ is added to the Makefile's rule
// too, or make kernels does not see it change.
//   kernel/matmul.ts       the matrix products (float32, int8, 6 bits, ternary, binary) and what they take beside the
//                          weights: the corrections' sums, interleave, the outliers' columns; T648.3: the int8
//                          affine of Firefox Translations' models (affine_q8); T314: int8 weights by float32
//                          activations as they are, the first position's (mul_mat_vec_q8_f32)
//   kernel/quantize.ts     numbers from one form to another: the stored forms widened to float32, float32
//                          quantized to int8, six bits, ternary and binary (the converter's, and quantize_x every token)
//   kernel/flash_attn.ts    rope and flash_attn over a cache of float32 or float16
//   kernel/halves.ts       float16: the cache's keys and values to it and back, and whether they are finite
//   kernel/activations.ts  a vector between the matrix products: the norms, gelu, swiglu, geglu (and its exact form,
//                          geglu_erf, T283's reglu2), the add, the rotated basis
//   kernel/stateful.ts     the layers with a state: gate, convolve and delta_rule (Qwen3.5), short_conv (LFM2)
//   kernel/sample.ts       argmax, the penalties and the sampling
//   kernel/math.ts         what several of them use: the group's size, a vector's sum, exp, the largest of floats

export { mul_mat_vec_f32 } from "./kernel/matmul";
export { widen_bf16, widen_q8_0, widen_pq2_0, widen_ptq1_0, quantize_x, quantize6_x } from "./kernel/quantize";
export { six_sums, int8_sums, mul_mat_vec_q8, interleave, mul_mat_vec_t2 } from "./kernel/matmul";
export { ternary_x } from "./kernel/quantize";
export { mul_mat_vec_q6 } from "./kernel/matmul";
export { rms_norm } from "./kernel/activations";
export { rope, flash_attn, flash_attn_f16, flash_attn_capped, flash_attn_f16_capped } from "./kernel/attention";
export { to_f16, from_f16, finite_f16 } from "./kernel/halves";
export { norm, gelu, swiglu } from "./kernel/activations";
export { add_columns } from "./kernel/matmul";
export { add } from "./kernel/activations";
export { argmax } from "./kernel/sample";
export { gate, convolve, short_conv, delta_rule, rwkv7_wkv } from "./kernel/stateful";
export { penalize, dry, sample } from "./kernel/sample";
export { rotate, unrotate } from "./kernel/activations";
export { geglu } from "./kernel/activations";
export { geglu_erf } from "./kernel/activations";
export { mul_mat_vec_b1 } from "./kernel/matmul";
export { binary_x } from "./kernel/quantize";
export { affine_q8 } from "./kernel/matmul";
export { reglu2 } from "./kernel/activations";
export { mul_mat_vec_q8_f32 } from "./kernel/matmul";
export { sparse_block_mean, sparse_block_scores, gated_residual_mix, ergo_sigmoid_probs } from "./kernel/nextgen";
export { to_q8_0_kv, from_q8_0_kv, flash_attn_q8_0, flash_attn_sinks, flash_attn_f16_sinks } from "./kernel/attention";
export { quick_gelu, xielu } from "./kernel/activations";
export { mamba2_scan } from "./kernel/stateful";
export { alibi_bias } from "./kernel/attention";
