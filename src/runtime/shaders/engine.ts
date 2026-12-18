// shaders/engine.ts (T379.1): the catalogue of the engine's shaders: every WGSL text the model's GPU worker
// (src/runtime/gpu.ts) may run, but for a prompt's tiles (key.ts's devicePromptForms: those a device can make). One
// list, which three read: the device's key hashes its texts in its order (key.ts's deviceKey), the worker takes each
// shader it compiles from it by name (ENGINE.SAMPLE, ENGINE.flashTile(shape): gpu/*.ts import no shader of a part),
// and the checks walk it (tests/contracts/shaders-catalogue-check.ts, tests/contracts/device-key-check.ts, the net's shaders).
// A part of src/runtime/shaders.ts, which is the window. It holds no WGSL of its own, and no line of another project.
//
// A row is a text, or a maker with one set of arguments: one of the choices its text branches on (a form, a feature,
// the packing of the weights), with one set of numbers (a number is written into the text and chooses nothing of it:
// T366). Every choice of every maker has a row, so that the key holds every text a device can be given.
//
// A shader more for the worker: its text or maker in its part, a row here (a maker: one for each choice), and
// ENGINE.<name> where the worker compiles it. A worker cannot take what has no row (the type says so), and what has a
// row is in the key. A row is a whole shader the worker runs: a piece of text that shaders share (prompt.ts's
// TERNARY_PACKED, which the key held as a row of its own from T232 to T379.2) is in the key by the texts it is in.
//
// THE ORDER IS THE KEY'S. A row moved, added or taken away changes the key of every device, which then chooses its
// forms again and weighs a model on the GPU alone again (T148, T156), as a changed character of a text does. The order
// is: the texts, then each maker's rows together (T379.2, the deployment that changed the texts: until then the makers
// of each value of subgroups stood together, as the key had walked them since T366).
import { QUANTIZE, WIDEN_SIX, RMSNORM, HEAD_NORM, LAYER_NORM, ADD, ROPE, SWIGLU, GELU, RMSNORM_ADD, GEGLU, SCALE, PER_LAYER_INPUTS, SOFTCAP, GEGLU_ERF } from "./steps.ts";
import { SHORT_CONV, CONV_STATE, DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET, OUTPUT_GATE, HEAD_GATE, MAMBA2_STEP } from "./stateful.ts";
import { flashTile } from "./attention.ts";
import { flashVec, flashVecReduce } from "./attentionvec.ts";
import { TOKEN_ROPE, fusedMatVec, FUSED_INPUTS, FUSED_OUTPUTS } from "./fused.ts";
import { NORM_QUANTIZE, fusedDp4aMatVec } from "./fuseddp4a.ts";
import { EMBED, EMBED_ROWS, EMBED_TERNARY, EMBED_ROWS_TERNARY, TAKE_OUTLIERS, TERNARY_COLUMNS, embedBlocks, BATCH_CLASSIFIER_WGSL } from "./run.ts";
import { SAMPLE } from "./sample.ts";
import { ROTATE_QUANTIZE, UNROTATE } from "./rotate.ts";
import { BLOCK_PACKINGS } from "./common.ts";
import { MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_INDIRECT_ARGS, MOE_EXPERT_DOWN_ACCUM, moeExpertGateUpShader, moeSharedExpertGateUpShader, MOE_SHARED_EXPERT_DOWN_ACCUM } from "./moe.ts";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN, SPARSE_INDEXER_PROJECT } from "./sparse-attn.ts";
import { GATED_RESIDUAL_MIX, ERGO_PER_DIM_RESIDUAL, HYPER_CONNECTION_MIX, HYPER_CONNECTION_COMBINE, NGRAM_PLE_STEP } from "./gated-residual.ts";
import { MXFP4_MATVEC, MXFP4_MATMUL, MXFP4_INTERLEAVED_MATVEC } from "./mxfp4.ts";
import { KV_Q8_0_ATTN } from "./kv-q8-0.ts";
import { KV_Q4_0_ATTN, KV_Q4_0_QUANTIZE } from "./kv-q4-0.ts";
import { MLX4_MATVEC } from "./mlx4.ts";
import { MLA_ATTN, MLA_ATTN_SUBGROUP } from "./mla.ts";
import { LLAMA4_ATTN } from "./llama4.ts";
import { DEPTHWISE_CAUSAL_CONV1D, WKV7_STEP, BITNET_TERNARY_DEQUANT_DOT } from "./extended-kernels-1.ts";
import { MLA_COMPRESSED_KV_PROJ, MOE_SIGMOID_GROUP_TOPK, BIDIRECTIONAL_ATTN_MASK, VIT_PATCH_EMBED_PROJ } from "./extended-kernels-2.ts";

// a row of a static WGSL text under its own name (zero type assertions)
const text = <const Name extends string>(name: Name, shader: string) => ({ name, shader, text: () => shader });
// a row of a maker under its own name, with the arguments of one of its texts
const made = <const Name extends string, Given extends object>(name: Name, shader: (given: Given) => string, given: NoInfer<Given>) =>
  ({ name, shader, given, text: () => shader(given) });
// what the names of some rows are: each name's text or maker
type Named<Row extends { name: string; shader: unknown }> = { [Each in Row as Each["name"]]: Each["shader"] };

const EITHER = [false, true];
/** every model's shaders */
export const ENGINE_SHADERS = [
  text("RMSNORM", RMSNORM), text("HEAD_NORM", HEAD_NORM), text("ADD", ADD), text("ROPE", ROPE), text("SWIGLU", SWIGLU),
  text("QUANTIZE", QUANTIZE), text("LAYER_NORM", LAYER_NORM), text("GELU", GELU), text("EMBED", EMBED), text("EMBED_ROWS", EMBED_ROWS),
  text("SAMPLE", SAMPLE), text("NORM_QUANTIZE", NORM_QUANTIZE), text("TOKEN_ROPE", TOKEN_ROPE), text("WIDEN_SIX", WIDEN_SIX),
  text("RMSNORM_ADD", RMSNORM_ADD), text("GEGLU", GEGLU), text("SHORT_CONV", SHORT_CONV), text("CONV_STATE", CONV_STATE),
  text("DELTA_GATES", DELTA_GATES), text("DELTA_CONV", DELTA_CONV), text("DELTA_CONV_STATE", DELTA_CONV_STATE), text("DELTA_NET", DELTA_NET),
  text("OUTPUT_GATE", OUTPUT_GATE), text("SCALE", SCALE), text("PER_LAYER_INPUTS", PER_LAYER_INPUTS), text("SOFTCAP", SOFTCAP),
  // (T344: a Spark-X2.5's exact GELU in its gate and its gate of each head of the attention's output)
  text("GEGLU_ERF", GEGLU_ERF), text("HEAD_GATE", HEAD_GATE), text("MOE_ROUTER_TOPK", MOE_ROUTER_TOPK), text("ERGO_MOE_ROUTER_TOPK", ERGO_MOE_ROUTER_TOPK),
  text("MOE_EXPERT_DOWN_ACCUM", MOE_EXPERT_DOWN_ACCUM), text("SPARSE_BLOCK_INDEXER", SPARSE_BLOCK_INDEXER), text("SPARSE_FLASH_ATTN", SPARSE_FLASH_ATTN),
  text("GATED_RESIDUAL_MIX", GATED_RESIDUAL_MIX), text("ERGO_PER_DIM_RESIDUAL", ERGO_PER_DIM_RESIDUAL), text("MXFP4_MATVEC", MXFP4_MATVEC),
  text("MXFP4_MATMUL", MXFP4_MATMUL), text("MXFP4_INTERLEAVED_MATVEC", MXFP4_INTERLEAVED_MATVEC), text("KV_Q8_0_ATTN", KV_Q8_0_ATTN),
  text("BATCH_CLASSIFIER_WGSL", BATCH_CLASSIFIER_WGSL), text("MLX4_MATVEC", MLX4_MATVEC), text("MLA_ATTN", MLA_ATTN),
  text("MLA_ATTN_SUBGROUP", MLA_ATTN_SUBGROUP), text("LLAMA4_ATTN", LLAMA4_ATTN), text("DEPTHWISE_CAUSAL_CONV1D", DEPTHWISE_CAUSAL_CONV1D),
  text("WKV7_STEP", WKV7_STEP), text("BITNET_TERNARY_DEQUANT_DOT", BITNET_TERNARY_DEQUANT_DOT), text("MLA_COMPRESSED_KV_PROJ", MLA_COMPRESSED_KV_PROJ),
  text("MOE_SIGMOID_GROUP_TOPK", MOE_SIGMOID_GROUP_TOPK), text("BIDIRECTIONAL_ATTN_MASK", BIDIRECTIONAL_ATTN_MASK), text("VIT_PATCH_EMBED_PROJ", VIT_PATCH_EMBED_PROJ),
  text("MAMBA2_STEP", MAMBA2_STEP), text("MOE_SHARED_EXPERT_DOWN_ACCUM", MOE_SHARED_EXPERT_DOWN_ACCUM), text("SPARSE_INDEXER_PROJECT", SPARSE_INDEXER_PROJECT),
  text("HYPER_CONNECTION_MIX", HYPER_CONNECTION_MIX), text("HYPER_CONNECTION_COMBINE", HYPER_CONNECTION_COMBINE), text("NGRAM_PLE_STEP", NGRAM_PLE_STEP),
  text("KV_Q4_0_ATTN", KV_Q4_0_ATTN), text("KV_Q4_0_QUANTIZE", KV_Q4_0_QUANTIZE), text("MOE_INDIRECT_ARGS", MOE_INDIRECT_ARGS),
  ...EITHER.flatMap((subgroups) => EITHER.flatMap((half) => EITHER.map((sinks) => made("flashTile", flashTile, { headSize: 64, half, subgroups, wgSize: 32, kvTile: 8, minSubgroup: 4, sinks })))),
  ...EITHER.flatMap((subgroups) => EITHER.map((sinks) => made("flashVec", flashVec, { headSize: 64, subgroups, wgSize: 32, kvTile: 32, dSplit: 16, sinks }))),
  ...EITHER.flatMap((subgroups) => EITHER.map((sinks) => made("flashVecReduce", flashVecReduce, { headSize: 64, subgroups, reduceSize: 32, sinks }))),
  ...EITHER.flatMap((subgroups) => FUSED_INPUTS.flatMap((input) => FUSED_OUTPUTS.map((output) => made("fusedMatVec", fusedMatVec, { input, output, subgroups })))),
  ...FUSED_OUTPUTS.map((output) => made("fusedDp4aMatVec", fusedDp4aMatVec, { output, weights: "int8" })),
  ...(["silu", "gelu", "relu2", "gpt_oss_swiglu"] as const).map((activation) => made("moeExpertGateUpShader", moeExpertGateUpShader, { activation })),
  ...(["silu", "gelu", "relu2", "gpt_oss_swiglu"] as const).map((activation) => made("moeSharedExpertGateUpShader", moeSharedExpertGateUpShader, { activation }))];
/** T232: and those of a model of ternary weights alone, after them (its tiles: devicePromptForms' ternary) */
export const TERNARY_SHADERS = [
  ...FUSED_OUTPUTS.map((output) => made("fusedDp4aMatVec", fusedDp4aMatVec, { output, weights: "ternary" })),
  text("EMBED_TERNARY", EMBED_TERNARY), text("EMBED_ROWS_TERNARY", EMBED_ROWS_TERNARY), text("TAKE_OUTLIERS", TAKE_OUTLIERS), text("TERNARY_COLUMNS", TERNARY_COLUMNS),
  // T271.1: a rotated basis's (T237: Ternary Bonsai 2 27B's, whose weights are ternary)
  text("ROTATE_QUANTIZE", ROTATE_QUANTIZE), text("UNROTATE", UNROTATE)];
/** T547.2.4: and those of a model of int8 matrices and llama.cpp's blocks alone, after every model's (its tiles:
 * devicePromptForms' blocks, each with a text a type), T547.3.3: a type after another, in BLOCK_PACKINGS' order */
export const BLOCK_SHADERS = [...BLOCK_PACKINGS.flatMap((weights) => FUSED_OUTPUTS.map((output) => made("fusedDp4aMatVec", fusedDp4aMatVec, { output, weights }))),
  // T547.3.6: the embedding's row of a table of each type
  // (T547.3.7: and a prompt's rows of it, for a model on the GPU alone)
  ...EITHER.flatMap((rows) => BLOCK_PACKINGS.map((weights) => made("embedBlocks", embedBlocks, { weights, rows })))];
/** the shaders by name, for the worker: a text, or a maker to call with a model's own numbers */
export const ENGINE = {
  RMSNORM, HEAD_NORM, ADD, ROPE, SWIGLU, QUANTIZE, LAYER_NORM, GELU, EMBED, EMBED_ROWS, SAMPLE, NORM_QUANTIZE, TOKEN_ROPE, WIDEN_SIX,
  RMSNORM_ADD, GEGLU, SHORT_CONV, CONV_STATE, DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET, OUTPUT_GATE, SCALE, PER_LAYER_INPUTS, SOFTCAP,
  GEGLU_ERF, HEAD_GATE, MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_EXPERT_DOWN_ACCUM, SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN,
  GATED_RESIDUAL_MIX, ERGO_PER_DIM_RESIDUAL, MXFP4_MATVEC, MXFP4_MATMUL, MXFP4_INTERLEAVED_MATVEC, KV_Q8_0_ATTN, BATCH_CLASSIFIER_WGSL,
  MLX4_MATVEC, MLA_ATTN, MLA_ATTN_SUBGROUP, LLAMA4_ATTN, DEPTHWISE_CAUSAL_CONV1D, WKV7_STEP, BITNET_TERNARY_DEQUANT_DOT,
  MLA_COMPRESSED_KV_PROJ, MOE_SIGMOID_GROUP_TOPK, BIDIRECTIONAL_ATTN_MASK, VIT_PATCH_EMBED_PROJ, MAMBA2_STEP,
  MOE_SHARED_EXPERT_DOWN_ACCUM, SPARSE_INDEXER_PROJECT, HYPER_CONNECTION_MIX, HYPER_CONNECTION_COMBINE, NGRAM_PLE_STEP,
  KV_Q4_0_ATTN, KV_Q4_0_QUANTIZE, MOE_INDIRECT_ARGS,
  flashTile, flashVec, flashVecReduce, fusedMatVec, fusedDp4aMatVec, moeExpertGateUpShader, moeSharedExpertGateUpShader,
  EMBED_TERNARY, EMBED_ROWS_TERNARY, TAKE_OUTLIERS, TERNARY_COLUMNS, ROTATE_QUANTIZE, UNROTATE,
  embedBlocks,
} as const satisfies Named<(typeof ENGINE_SHADERS)[number] | (typeof TERNARY_SHADERS)[number] | (typeof BLOCK_SHADERS)[number]>;
