// src/runtime/shaders/extensions-chunk.ts (T912.2.1): Lazy-loadable next-gen WGSL extension shaders
// (ViT, MXFP4, Sparse MoE, Sparse Attention, Gated Residuals, Q8_0 KV) split out of the initial path.
import { VIT_ATTN, VIT_PATCH_EMBED } from "./vit.ts";
import { MXFP4_MATMUL, MXFP4_MATVEC } from "./mxfp4.ts";
import { ERGO_MOE_ROUTER_TOPK, MOE_EXPERT_DOWN_ACCUM, MOE_ROUTER_TOPK, moeExpertGateUpShader } from "./moe.ts";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN } from "./sparse-attn.ts";
import { ERGO_PER_DIM_RESIDUAL, GATED_RESIDUAL_MIX } from "./gated-residual.ts";
import { KV_Q8_0_ATTN } from "./kv-q8-0.ts";

export {
  VIT_PATCH_EMBED,
  VIT_ATTN,
  MXFP4_MATVEC,
  MXFP4_MATMUL,
  MOE_ROUTER_TOPK,
  ERGO_MOE_ROUTER_TOPK,
  MOE_EXPERT_DOWN_ACCUM,
  moeExpertGateUpShader,
  SPARSE_BLOCK_INDEXER,
  SPARSE_FLASH_ATTN,
  GATED_RESIDUAL_MIX,
  ERGO_PER_DIM_RESIDUAL,
  KV_Q8_0_ATTN,
};
