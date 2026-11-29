// Optional kernel that needs the relaxed-SIMD proposal (Chrome 114+, Firefox 146+, not in shipping Safari).
// Kept in its own module: a browser without relaxed SIMD rejects the whole module at compile time, so the
// Python loader simply falls back to kernel.ts.
//
// T644.6: this file is the window, as kernel.ts is. The kernels are in relaxed/, by what they multiply, and every one
// of them is named here: what this file exports is what the module exports, in this order (the order they had as one
// file). A new relaxed kernel is written in the file of its kind and added to a line here.
//   relaxed/int8.ts     int8 weights: a token's (mul_mat_vec_q8) and a prompt's four by four (mul_mat_q8)
//   relaxed/six.ts      int6 weights (mul_mat_vec_q6), widened by ../six.ts
//   relaxed/signs.ts    ternary and binary weights (mul_mat_vec_t2, mul_mat_t2, mul_mat_vec_b1, mul_mat_b1): one
//                       kernel for both, the packing a type parameter (../signs.ts); binary's numbers are ternary's to
//                       the bit for the same weights; T686: mul_mat_vec_t2_i16 and mul_mat_t2_i16, ternary's with the
//                       sums in int16 (x86's form, taken where it times faster)
//   relaxed/dots.ts     signed_dots: how this engine's relaxed dot product takes its second operand (T686: x86 for
//                       unsigned, arm64 for signed), which blocks_relaxed.ts's module exports too

export { mul_mat_vec_q8, mul_mat_q8 } from "./relaxed/int8";
export { mul_mat_vec_q6 } from "./relaxed/six";
export { mul_mat_vec_t2, mul_mat_t2, mul_mat_vec_b1, mul_mat_b1, mul_mat_vec_t2_i16, mul_mat_t2_i16 } from "./relaxed/signs";
export { signed_dots } from "./relaxed/dots";
