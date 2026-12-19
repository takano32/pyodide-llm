// shaders.ts (T135): the WGSL of this project in one place. The GPU section of /benchmark/ (src/runtime/benchmark/gpu.ts,
// T134) measures with some of them; the model's GPU worker (src/runtime/gpu.ts) runs a prompt's tokens through the layers
// with the tiled matrices of T146 (the one each device runs fastest, T147), the flash attention and the steps of a
// layer below them. A plain ES module, which a bundler links into each of them (T367.3).
//
// The weights are this project's int8: values in groups of GROUP with one float32 scale each (llm's layout),
// four values to a u32 as the shaders read them. Every matrix times vector: one workgroup of 64 per row, each thread a
// word (4 weights) at a time with the stride of the workgroup, so that neighbours read neighbouring words; the partial
// sums add up in the workgroup's memory. Rows past the most workgroups of a dimension go to its second one.

// T351: this file is the window of the shaders: every name it exported as one file, and nothing else. The texts and
// their makers are in the modules of shaders/, by family: common.ts (what all share), bench.ts (/benchmark/'s own: the
// first matrix products, the ceilings), prompt.ts (a prompt's tiled matrix products), steps.ts (the quantizing and the
// small steps of a layer), attention.ts (flash attention by tiles and for one token), matvec.ts (a matrix times one
// vector, the benchmark's forms), fused.ts (the fused layer of a generated token), run.ts (a run of generated tokens:
// its state, the embedding, the outliers), sample.ts (the sampling), stages.ts (the sampling in chunks, the benchmark's),
// likecpu.ts (the CPU's sampling in JavaScript: no shader), engine.ts (T379.1: the catalogue of the engine's shaders,
// which the key hashes and the model's worker takes them from) and key.ts (the device's key). Each is a static import
// (T367.3: a bundler links them).
// T367.5: who reads the window. /benchmark/'s GPU worker (benchmark/gpu/device.ts), which measures with nearly all of
// them and fetches this module when its section runs; and the tools (the net's shaders section, tests/gpu/gpu-check.ts,
// tests/smoke.ts and others), to which shaders.ts is the name of all the WGSL there is. The model's GPU worker does
// not: its modules take the shaders they run from the catalogue (shaders/engine.ts's ENGINE, T379.1) and the other
// names they use from the parts (gpu/*.ts), linked into the worker's own file without /benchmark/'s shaders, and the
// model's worker takes the device's key from shaders/key.ts.
import { GROUP, BLOCK_PACKINGS, isBlockPacking, mapBlockPackings, annotateWgslLines, extractWgslErrorContext, parseWgslErrorLine } from "./shaders/common.ts";
import { TILE, WIDEN, PACKED, BATCHED, ARGMAX, EMPTY, SMALL, CEILING_WORKGROUP, FMA_PER_LOOP, DOT4_PER_LOOP,
  SHARED_PER_LOOP, GLOBAL_PER_THREAD, FMA_SHAPES, fmaCeiling, DOT4_CEILING, SHARED_CEILING,
  GLOBAL_CEILING, NAN_CASES, NAN_WORKGROUP, nanShader } from "./shaders/bench.ts";
import { SUPERBLOCKS, EXTENDED_BLOCKS, IQ_WORDS, CODEBOOK_BYTES } from "./shaders/superblocks.ts";
import { REG_TILES, regTileShape, regTileBytes, DP4A_SHAPE, regTile, TFJS_SHAPE, tfjsTile, ternaryValues } from "./shaders/prompttiles.ts";
import { dp4a, promptForms, quantizedLikeCpu, TILED_LINE, tiledOff } from "./shaders/prompt.ts";
import { QUANTIZE, WIDEN_SIX_WORKGROUP, WIDEN_SIX, sixDispatch, sixValues, RMSNORM, HEAD_NORM, LAYER_NORM, ADD, ROPE,
  SWIGLU, GELU, RMSNORM_ADD, GEGLU, SCALE, PER_LAYER_INPUTS, SOFTCAP, GEGLU_ERF, perLayerParams, softcapParams, normParams } from "./shaders/steps.ts";
import { SHORT_CONV, CONV_STATE, DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET, DELTA_THREADS, OUTPUT_GATE, HEAD_GATE, MAMBA2_STEP, RECURRENT_FAMILY_KINDS, RECURRENT_STATE_SPECS, getRecurrentStateSpec, mamba2StepParams, planRecurrentStep, recurrentStateBytes, rwkv7StepParams, shortConvParams } from "./shaders/stateful.ts";
import { FLASH_Q_TILE, flashShape, flashParams, flashTile, TOKEN_ATTENTION_PAST, TOKEN_ATTENTION_STEEP,
  TOKEN_ATTENTION_PEAK, tokenAttentionData, tokenAttentionOff, promptAttentionData, promptAttentionOff } from "./shaders/attention.ts";
import { FLASH_VEC_KV_TILE, FLASH_VEC_LANES, SUBGROUP_FALLBACK, flashVecShape, flashVecSplits,
  flashVecPartsBytes, flashVecParams, flashVec, flashVecReduce } from "./shaders/attentionvec.ts";
import { DP4A_MAIN_HEAD, DP4A_TILE_LOAD, MUL_MAT_VEC_ROWS, ORT_DP4A_MATVEC_ROWS, TOKEN_ROPE, dp4aReduceTotals, fusedMatVec,
  fusedParams } from "./shaders/fused.ts";
import { NORM_QUANTIZE, fusedDp4aMatVec } from "./shaders/fuseddp4a.ts";
import { ORT_MATVEC_ROWS, mulMatVec, ortMatVec, TERNARY_SUMS_MATVEC, TERNARY_TABLE_MATVEC } from "./shaders/matvec.ts";
import { REPETITION_WINDOW, STOPS_MOST, STATE_NOT_FINITE, STATE_BYTES, samplingState, SAMPLING_BYTES,
  samplingSettings, EMBED, EMBED_ROWS, EMBED_TERNARY, EMBED_ROWS_TERNARY, embedBlocks, BATCH_CLASSIFIER_WGSL, OUTLIERS_MOST, TAKE_OUTLIERS, TERNARY_COLUMNS,
  outliersOf } from "./shaders/run.ts";
import { f32ToF16Bits, halvesOf, floatOfHalf, readPackedHalf } from "./shaders/halves.ts";
import { SAMPLE, applyLogitPenalty, compareSamplingReadback, notFiniteAndGreedyGuard } from "./shaders/sample.ts";
import { ROTATE_MOST, ROTATE_QUANTIZE, UNROTATE, rotateLikeCpu, unrotateLikeCpu, rotateGroups } from "./shaders/rotate.ts";
import { SAMPLE_CHUNK, sampleChunks, samplePartsBytes, SAMPLE_MAX, SAMPLE_SUM, SAMPLE_GATHER, SAMPLE_PICK,
  SAMPLER_STAGES } from "./shaders/stages.ts";
import { MAX_MLX4_GROUP, MLX4_GROUP, MLX4_PER_WORD, MLX4_MATVEC, mlx4MatvecParams, matvecMlx4, matvecMlx4LikeCpu } from "./shaders/mlx4.ts";
import { GPT_OSS_SWIGLU_ALPHA, MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_INDIRECT_ARGS, MOE_INDIRECT_GATE_UP_OFFSET, MOE_INDIRECT_DOWN_ACCUM_OFFSET, MOE_INDIRECT_BUFFER_BYTES, moeExpertGateUpShader, MOE_EXPERT_DOWN_ACCUM, moeSharedExpertGateUpShader, MOE_SHARED_EXPERT_DOWN_ACCUM, moeRouterParams, ergoMoeRouterParams, moeExpertParams, moeDownParams, moeSharedGateUpParams, moeSharedDownParams, moeIndirectArgsParams, moeRouteLikeCpu } from "./shaders/moe.ts";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN, SPARSE_INDEXER_PROJECT, sparseIndexerParams, sparseAttnParams, sparseIndexerProjectParams } from "./shaders/sparse-attn.ts";
import { GATED_RESIDUAL_MIX, ERGO_PER_DIM_RESIDUAL, HYPER_CONNECTION_MIX, HYPER_CONNECTION_COMBINE, NGRAM_PLE_STEP, gatedResidualParams, ergoResidualParams, hyperConnectionMixParams, hyperConnectionCombineParams, ngramPleStepParams } from "./shaders/gated-residual.ts";
import { MXFP4_BLOCK, MXFP4_BYTES, MXFP4_PER_WORD, MXFP4_LUT, MXFP4_MATVEC, MXFP4_MATMUL, MXFP4_INTERLEAVED_MATVEC, mxfp4Params, mxfp4InterleavedParams, e8m0ToFloat32, matvecMxfp4LikeCpu, matmulMxfp4LikeCpu, matvecMxfp4InterleavedLikeCpu, matmulMxfp4InterleavedLikeCpu } from "./shaders/mxfp4.ts";
import { VIT_PATCH_EMBED, VIT_ATTN, vitPatchParams, vitAttnParams, vitPatchEmbedLikeCpu, vitAttnLikeCpu } from "./shaders/vit.ts";
import { KV_Q8_0_ATTN, kvQ8_0AttnParams, packKvQ8_0ForWgsl, kvQ8_0AttnLikeCpu, kvQuantAttnLikeCpu, requireKvMinLength, requireKvNonNegativeU32, requireKvPositiveU32, validateKvBlockAttnDims } from "./shaders/kv-q8-0.ts";
import { KV_Q4_0_ATTN, KV_Q4_0_QUANTIZE, KV_Q4_BLOCK_SIZE, KV_Q4_WORDS_PER_BLOCK, kvQ4_0CacheLayout, kvQ4_0QuantizeParams, kvQ4_0AttnParams, packKvQ4_0ForWgsl, unpackKvQ4_0FromWgsl, kvQ4_0AttnLikeCpu, KV_Q4_BLOCK_BYTES, KV_Q4_BYTES_PER_ELEM, KV_Q8_BLOCK_BYTES, KV_Q8_BYTES_PER_ELEM, kvQ4_0VramComparison } from "./shaders/kv-q4-0.ts";
import { SUBGROUP_MATRIX_TILE_M, SUBGROUP_MATRIX_TILE_N, SUBGROUP_MATRIX_TILE_K, detectSubgroupMatrixSupport, subgroupMatrixMatmulParams, subgroupMatrixMatmulShader, subgroupMatrixMatmulLikeCpu } from "./shaders/subgroup-matrix.ts";
import { MLA_ATTN, MLA_ATTN_SUBGROUP, mlaAttnParams, mlaAttnLikeCpu } from "./shaders/mla.ts";
import { LLAMA4_ATTN, llama4AttnParams, llama4AttnLikeCpu } from "./shaders/llama4.ts";
import { DEPTHWISE_CAUSAL_CONV1D, WKV7_STEP, BITNET_TERNARY_DEQUANT_DOT, depthwiseCausalConv1dWgsl, wkv7StepWgsl, bitnetTernaryDequantDotWgsl, depthwiseCausalConv1dParams, wkv7StepParams, bitnetTernaryDequantDotParams, dispatchGroups, EXTENDED_KERNELS_1, EXTENDED_KERNELS_1_CATALOG, refDepthwiseCausalConv1d, refWkv7Step, packBitnetTernary2bit, refBitnetTernaryDequantDot } from "./shaders/extended-kernels-1.ts";
import { MLA_COMPRESSED_KV_PROJ, MOE_SIGMOID_GROUP_TOPK, BIDIRECTIONAL_ATTN_MASK, VIT_PATCH_EMBED_PROJ, mlaCompressedKvProjWgsl, moeSigmoidGroupTopkWgsl, bidirectionalAttnMaskWgsl, vitPatchEmbedProjWgsl, EXTENDED_KERNELS_2_SPECS, EXTENDED_KERNELS_2_BY_NAME, extendedKernels2RegistryJson, dispatchGroupsFor, mlaCompressedKvProjParams, moeSigmoidGroupTopkParams, bidirectionalAttnMaskParams, vitPatchEmbedProjParams, refMlaCompressedKvProj, refMoeSigmoidGroupTopk, refBidirectionalAttnMask, refVitPatchEmbedProj } from "./shaders/extended-kernels-2.ts";
import { ENGINE_SHADERS, TERNARY_SHADERS, BLOCK_SHADERS, ENGINE } from "./shaders/engine.ts";
import { deviceFeatures, devicePromptForms, deviceKey } from "./shaders/key.ts";
export { GROUP, BLOCK_PACKINGS, isBlockPacking, mapBlockPackings, annotateWgslLines, extractWgslErrorContext, parseWgslErrorLine, TILE, WIDEN, PACKED, BATCHED, REG_TILES, regTileShape, regTileBytes, DP4A_SHAPE, regTile, TFJS_SHAPE,
  tfjsTile, ternaryValues, SUPERBLOCKS, EXTENDED_BLOCKS, IQ_WORDS, CODEBOOK_BYTES, dp4a, QUANTIZE, WIDEN_SIX_WORKGROUP, WIDEN_SIX, sixDispatch, sixValues, promptForms,
  quantizedLikeCpu, TILED_LINE, tiledOff, ARGMAX, EMPTY, SMALL, RMSNORM, HEAD_NORM, LAYER_NORM, ADD, ROPE, FLASH_Q_TILE,
  flashShape, flashParams, flashTile, FLASH_VEC_KV_TILE, FLASH_VEC_LANES, SUBGROUP_FALLBACK, flashVecShape, flashVecSplits, flashVecPartsBytes,
  flashVecParams, flashVec, flashVecReduce, TOKEN_ATTENTION_PAST, TOKEN_ATTENTION_STEEP, TOKEN_ATTENTION_PEAK,
  tokenAttentionData, tokenAttentionOff, promptAttentionData, promptAttentionOff, SWIGLU, GELU, RMSNORM_ADD, GEGLU, SHORT_CONV, CONV_STATE, DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET, DELTA_THREADS, OUTPUT_GATE, SCALE, PER_LAYER_INPUTS, SOFTCAP, GEGLU_ERF, HEAD_GATE, MAMBA2_STEP, RECURRENT_FAMILY_KINDS, RECURRENT_STATE_SPECS, getRecurrentStateSpec, mamba2StepParams, planRecurrentStep, recurrentStateBytes, rwkv7StepParams, shortConvParams, perLayerParams, softcapParams, normParams, CEILING_WORKGROUP, FMA_PER_LOOP, DOT4_PER_LOOP, SHARED_PER_LOOP,
  GLOBAL_PER_THREAD, FMA_SHAPES, fmaCeiling, DOT4_CEILING, SHARED_CEILING, GLOBAL_CEILING, NAN_CASES, NAN_WORKGROUP, nanShader, DP4A_MAIN_HEAD, DP4A_TILE_LOAD, dp4aReduceTotals, MUL_MAT_VEC_ROWS,
  ORT_MATVEC_ROWS, ORT_DP4A_MATVEC_ROWS, mulMatVec, ortMatVec, TERNARY_SUMS_MATVEC, TERNARY_TABLE_MATVEC, TOKEN_ROPE, fusedMatVec, NORM_QUANTIZE,
  fusedDp4aMatVec, fusedParams, REPETITION_WINDOW, STOPS_MOST, STATE_NOT_FINITE, STATE_BYTES, f32ToF16Bits, halvesOf, floatOfHalf, readPackedHalf, samplingState,
  SAMPLING_BYTES, samplingSettings, EMBED, EMBED_ROWS, EMBED_TERNARY, EMBED_ROWS_TERNARY, embedBlocks, BATCH_CLASSIFIER_WGSL, OUTLIERS_MOST, TAKE_OUTLIERS,
  TERNARY_COLUMNS, outliersOf, SAMPLE, applyLogitPenalty, compareSamplingReadback, notFiniteAndGreedyGuard, SAMPLE_CHUNK, sampleChunks, samplePartsBytes, SAMPLE_MAX, SAMPLE_SUM,
  SAMPLE_GATHER, SAMPLE_PICK, SAMPLER_STAGES,
  ROTATE_MOST, ROTATE_QUANTIZE, UNROTATE, rotateLikeCpu, unrotateLikeCpu, rotateGroups, ENGINE_SHADERS, TERNARY_SHADERS, BLOCK_SHADERS, ENGINE, deviceFeatures, devicePromptForms, deviceKey , MAX_MLX4_GROUP, MLX4_GROUP, MLX4_PER_WORD, MLX4_MATVEC, mlx4MatvecParams, matvecMlx4, matvecMlx4LikeCpu, GPT_OSS_SWIGLU_ALPHA, MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_INDIRECT_ARGS, MOE_INDIRECT_GATE_UP_OFFSET, MOE_INDIRECT_DOWN_ACCUM_OFFSET, MOE_INDIRECT_BUFFER_BYTES, moeExpertGateUpShader, MOE_EXPERT_DOWN_ACCUM, moeSharedExpertGateUpShader, MOE_SHARED_EXPERT_DOWN_ACCUM, moeRouterParams, ergoMoeRouterParams, moeExpertParams, moeDownParams, moeSharedGateUpParams, moeSharedDownParams, moeIndirectArgsParams, moeRouteLikeCpu, SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN, SPARSE_INDEXER_PROJECT, sparseIndexerParams, sparseAttnParams, sparseIndexerProjectParams, GATED_RESIDUAL_MIX, ERGO_PER_DIM_RESIDUAL, HYPER_CONNECTION_MIX, HYPER_CONNECTION_COMBINE, NGRAM_PLE_STEP, gatedResidualParams, ergoResidualParams, hyperConnectionMixParams, hyperConnectionCombineParams, ngramPleStepParams, MXFP4_BLOCK, MXFP4_BYTES, MXFP4_PER_WORD, MXFP4_LUT, MXFP4_MATVEC, MXFP4_MATMUL, MXFP4_INTERLEAVED_MATVEC, mxfp4Params, mxfp4InterleavedParams, e8m0ToFloat32, matvecMxfp4LikeCpu, matmulMxfp4LikeCpu, matvecMxfp4InterleavedLikeCpu, matmulMxfp4InterleavedLikeCpu, VIT_PATCH_EMBED, VIT_ATTN, vitPatchParams, vitAttnParams, vitPatchEmbedLikeCpu, vitAttnLikeCpu, KV_Q8_0_ATTN, kvQ8_0AttnParams, packKvQ8_0ForWgsl, kvQ8_0AttnLikeCpu, kvQuantAttnLikeCpu, requireKvMinLength, requireKvNonNegativeU32, requireKvPositiveU32, validateKvBlockAttnDims, KV_Q4_0_ATTN, KV_Q4_0_QUANTIZE, KV_Q4_BLOCK_SIZE, KV_Q4_WORDS_PER_BLOCK, kvQ4_0CacheLayout, kvQ4_0QuantizeParams, kvQ4_0AttnParams, packKvQ4_0ForWgsl, unpackKvQ4_0FromWgsl, kvQ4_0AttnLikeCpu, KV_Q4_BLOCK_BYTES, KV_Q4_BYTES_PER_ELEM, KV_Q8_BLOCK_BYTES, KV_Q8_BYTES_PER_ELEM, kvQ4_0VramComparison, SUBGROUP_MATRIX_TILE_M, SUBGROUP_MATRIX_TILE_N, SUBGROUP_MATRIX_TILE_K, detectSubgroupMatrixSupport, subgroupMatrixMatmulParams, subgroupMatrixMatmulShader, subgroupMatrixMatmulLikeCpu, MLA_ATTN, MLA_ATTN_SUBGROUP, mlaAttnParams, mlaAttnLikeCpu, LLAMA4_ATTN, llama4AttnParams, llama4AttnLikeCpu, DEPTHWISE_CAUSAL_CONV1D, WKV7_STEP, BITNET_TERNARY_DEQUANT_DOT, depthwiseCausalConv1dWgsl, wkv7StepWgsl, bitnetTernaryDequantDotWgsl, depthwiseCausalConv1dParams, wkv7StepParams, bitnetTernaryDequantDotParams, dispatchGroups, EXTENDED_KERNELS_1, EXTENDED_KERNELS_1_CATALOG, refDepthwiseCausalConv1d, refWkv7Step, packBitnetTernary2bit, refBitnetTernaryDequantDot, MLA_COMPRESSED_KV_PROJ, MOE_SIGMOID_GROUP_TOPK, BIDIRECTIONAL_ATTN_MASK, VIT_PATCH_EMBED_PROJ, mlaCompressedKvProjWgsl, moeSigmoidGroupTopkWgsl, bidirectionalAttnMaskWgsl, vitPatchEmbedProjWgsl, EXTENDED_KERNELS_2_SPECS, EXTENDED_KERNELS_2_BY_NAME, extendedKernels2RegistryJson, dispatchGroupsFor, mlaCompressedKvProjParams, moeSigmoidGroupTopkParams, bidirectionalAttnMaskParams, vitPatchEmbedProjParams, refMlaCompressedKvProj, refMoeSigmoidGroupTopk, refBidirectionalAttnMask, refVitPatchEmbedProj };
