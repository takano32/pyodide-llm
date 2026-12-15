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
import { SHORT_CONV, CONV_STATE, DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET, OUTPUT_GATE, HEAD_GATE } from "./stateful.ts";
import { flashTile } from "./attention.ts";
import { flashVec, flashVecReduce } from "./attentionvec.ts";
import { TOKEN_ROPE, fusedMatVec, FUSED_INPUTS, FUSED_OUTPUTS } from "./fused.ts";
import { NORM_QUANTIZE, fusedDp4aMatVec } from "./fuseddp4a.ts";
import { EMBED, EMBED_ROWS, EMBED_TERNARY, EMBED_ROWS_TERNARY, TAKE_OUTLIERS, TERNARY_COLUMNS, embedBlocks, BATCH_CLASSIFIER_WGSL } from "./run.ts";
import { SAMPLE } from "./sample.ts";
import { ROTATE_QUANTIZE, UNROTATE } from "./rotate.ts";
import { BLOCK_PACKINGS } from "./common.ts";
import { MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_EXPERT_DOWN_ACCUM, moeExpertGateUpShader } from "./moe.ts";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN } from "./sparse-attn.ts";
import { GATED_RESIDUAL_MIX, ERGO_PER_DIM_RESIDUAL } from "./gated-residual.ts";
import { MXFP4_MATVEC, MXFP4_MATMUL, MXFP4_INTERLEAVED_MATVEC } from "./mxfp4.ts";
import { KV_Q8_0_ATTN } from "./kv-q8-0.ts";

// rows of texts, each under its own name ({ RMSNORM, ADD }: the names are the object's keys, in its order)
const texts = <Name extends string>(named: Record<Name, string>) =>
  (Object.keys(named) as Name[]).map((name) => ({ name, shader: named[name], text: () => named[name] }));
// a row of a maker under its own name ({ flashTile }), with the arguments of one of its texts. (T379.2) One maker a
// row: two names ({ flashVec, flashVecReduce }) would make a row of the first alone, so the type takes no arguments
// for more than one (One<Name> is never where Name is a union)
type One<Name extends string> = { [Each in Name]: [Name] extends [Each] ? Each : never }[Name];
const made = <Name extends string, Given extends object>(named: Record<Name, (given: Given) => string>, given: One<Name> extends never ? never : NoInfer<Given>) => {
  const [name] = Object.keys(named) as Name[];
  return { name, shader: named[name], given, text: () => named[name](given) };
};
// what the names of some rows are: each name's text or maker
type Named<Row extends { name: string; shader: unknown }> = { [Each in Row as Each["name"]]: Each["shader"] };

const EITHER = [false, true];
/** every model's shaders */
export const ENGINE_SHADERS = [
  ...texts({ RMSNORM, HEAD_NORM, ADD, ROPE, SWIGLU, QUANTIZE, LAYER_NORM, GELU, EMBED, EMBED_ROWS, SAMPLE, NORM_QUANTIZE, TOKEN_ROPE, WIDEN_SIX, RMSNORM_ADD, GEGLU, SHORT_CONV, CONV_STATE,
    DELTA_GATES, DELTA_CONV, DELTA_CONV_STATE, DELTA_NET, OUTPUT_GATE, SCALE, PER_LAYER_INPUTS, SOFTCAP,
    // (T344: a Spark-X2.5's exact GELU in its gate and its gate of each head of the attention's output)
    GEGLU_ERF, HEAD_GATE, MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_EXPERT_DOWN_ACCUM, SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN, GATED_RESIDUAL_MIX, ERGO_PER_DIM_RESIDUAL, MXFP4_MATVEC, MXFP4_MATMUL, MXFP4_INTERLEAVED_MATVEC, KV_Q8_0_ATTN, BATCH_CLASSIFIER_WGSL }),
  ...EITHER.flatMap((subgroups) => EITHER.flatMap((half) => EITHER.map((sinks) => made({ flashTile }, { headSize: 64, half, subgroups, wgSize: 32, kvTile: 8, minSubgroup: 4, sinks })))),
  ...EITHER.flatMap((subgroups) => EITHER.map((sinks) => made({ flashVec }, { headSize: 64, subgroups, wgSize: 32, kvTile: 32, dSplit: 16, sinks }))),
  ...EITHER.flatMap((subgroups) => EITHER.map((sinks) => made({ flashVecReduce }, { headSize: 64, subgroups, reduceSize: 32, sinks }))),
  ...EITHER.flatMap((subgroups) => FUSED_INPUTS.flatMap((input) => FUSED_OUTPUTS.map((output) => made({ fusedMatVec }, { input, output, subgroups })))),
  ...FUSED_OUTPUTS.map((output) => made({ fusedDp4aMatVec }, { output, weights: "int8" })),
  ...(["silu", "gelu", "relu2", "gpt_oss_swiglu"] as const).map((activation) => made({ moeExpertGateUpShader }, { activation }))];
/** T232: and those of a model of ternary weights alone, after them (its tiles: devicePromptForms' ternary) */
export const TERNARY_SHADERS = [
  ...FUSED_OUTPUTS.map((output) => made({ fusedDp4aMatVec }, { output, weights: "ternary" })),
  ...texts({ EMBED_TERNARY, EMBED_ROWS_TERNARY, TAKE_OUTLIERS, TERNARY_COLUMNS }),
  // T271.1: a rotated basis's (T237: Ternary Bonsai 2 27B's, whose weights are ternary)
  ...texts({ ROTATE_QUANTIZE, UNROTATE })];
/** T547.2.4: and those of a model of int8 matrices and llama.cpp's blocks alone, after every model's (its tiles:
 * devicePromptForms' blocks, each with a text a type), T547.3.3: a type after another, in BLOCK_PACKINGS' order */
export const BLOCK_SHADERS = [...BLOCK_PACKINGS.flatMap((weights) => FUSED_OUTPUTS.map((output) => made({ fusedDp4aMatVec }, { output, weights }))),
  // T547.3.6: the embedding's row of a table of each type
  // (T547.3.7: and a prompt's rows of it, for a model on the GPU alone)
  ...EITHER.flatMap((rows) => BLOCK_PACKINGS.map((weights) => made({ embedBlocks }, { weights, rows })))];
/** the shaders by name, for the worker: a text, or a maker to call with a model's own numbers */
export const ENGINE = Object.fromEntries([...ENGINE_SHADERS, ...TERNARY_SHADERS, ...BLOCK_SHADERS].map(({ name, shader }) => [name, shader] as const)) as
  Named<(typeof ENGINE_SHADERS)[number] | (typeof TERNARY_SHADERS)[number] | (typeof BLOCK_SHADERS)[number]>;
