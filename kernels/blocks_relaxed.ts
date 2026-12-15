// blocks_relaxed.ts (T363.4): the kernels of blocks.ts that need the relaxed-SIMD proposal, in a module of their own
// (blockkernel_relaxed_*.wasm) for the reason kernel_relaxed.ts is one: a browser without relaxed SIMD rejects the
// whole module as it compiles it, and then has blocks.ts's alone. mul_mat_vec_sb is mul_mat_vec_sb's numbers to the bit.

export { mul_mat_vec_sb } from "./blocks/token_relaxed";
export { mul_mat_sb, mul_mat_sb_wide } from "./blocks/tile";
export { signed_dots } from "./relaxed/dots";
export { mul_mat_vec_mxfp4, mul_mat_vec_mxfp4_interleaved } from "./blocks/mxfp4_relaxed";
