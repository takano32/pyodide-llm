import type { GatedResidual, Moe, NgramPle, SparseAttn } from "../contracts/form.ts";
// forward/gpufit.ts (T457.1, from forward/gpuside.ts): what the GPU would hold of one engine's model and why it would not
// take it (T349), and the types of what createForward() (engine.ts) hands it and gpuside.ts.
// A module of src/runtime/forward.ts; it reads jobs.ts and its neighbours by static imports.

import { PACKED, packingOf } from "../jobs.ts";
import { gpuWeightBytes } from "./alone.ts";
import { REASONS } from "./reasons.ts";
import { rotatedBlockUnfit, isGated } from "./alone.ts";
import type { Held } from "./kinds.ts";
import type { Direct } from "./alone.ts";
import type { KindNumbers, Vector, Vectors } from "../contracts/gpu/protocol.ts";
import type { Activation, LayerKind, Tensor, TensorName } from "../contracts/plan.ts";

// T334.1: a layer's heads and places (Shape's layerShapes)
export type LayerShape = { head: number; kvHeads: number; wide: boolean; stack: number; kept: number; reads: number; double: boolean; turned: number };
// T334.1: the last layer a prompt's block runs: the last that keeps keys and values of its own or a state (a Gemma 4's
// layers after it read another layer's keys and values, and leave nothing a later position reads: a block, which leaves
// the keys and values alone, need not run them)
export const lastKept = ({ layerShapes, kinds }: Pick<Shape, "layerShapes" | "kinds">) =>
  layerShapes.reduce((last, { kept }, l) => (kinds[l] !== "attention" || kept >= 0 ? l : last), -1);
// ---- (T368.4, the types) what createForward() (engine.ts) makes once and hands gpuFit() and gpuSide() (gpuside.ts)
// the model's facts
export type Shape = {
  dim: number; hidden: number; layers: number; heads: number; kvHeads: number; headSize: number; kvDim: number; qDim: number; vocab: number; seqLen: number;
  // the bytes of a token's row; whether the cache is float16 (T334.2: a position's bytes of each layer are the cache's
  // places', cpuSide.places(); the layers RoPE leaves alone are each layer's shape's, layerShapes)
  D: number; halfKV: boolean;
  eps: number; rotary: number; kvStart: number; turning: boolean; layerNorm: boolean; gatedFfn: boolean; parallel: boolean;
  // T261: the FFN's activation, and whether some layer attends a window or is turned by tables of its own; T261.4: and
  // every layer's window (0: every position) and the layers turned by those tables; extras: what the GPU's layers have
  // not (T283: a BitNet's norms in front of wo and w2)
  activation: Activation; local: boolean; windows: number[]; locals: number[]; extras: boolean;
  // T334.1: every layer's heads (their size; whether they are the wide ones', whose tensors are the stacks named _wide),
  // its places in its stacks (stack: of q, o and the norm of q's heads; kept: of k, v and the norm of k's heads, -1 where
  // it reads another layer's keys and values; reads: the place among the attending layers of the layer whose it reads),
  // whether its FFN is the wider one (_double), and the values of a head RoPE turns in it (0: none)
  layerShapes: LayerShape[];
  // T334.1: what a Gemma 4 has besides: the heads of v normalized (by weights of ones), the logits capped (0: not), the
  // inputs of every layer of a table of their own (their width; null: none)
  valueNorm: boolean; softcap: number; perLayer: { width: number } | null;
  // T334.1: the layers each stack of the model's is of, by the tensor's name (a Gemma 4's narrow and wide stacks are each
  // of some of its layers)
  counts: Partial<Record<TensorName, number>>;
  // T334.1: every layer's place in the stacks of a Gemma 4's that are of some of its layers (-1: none of it), by the
  // tensor's name (none: a model whose stacks are every layer's or its kind's)
  stackPlaces: Partial<Record<TensorName, number[]>>;
  // T941.1: Gemma 2 attention score softcap (0: none); supported in flashTile & flashVec shaders
  scoreSoftcap: number;
  // T568.4: what the GPU's side reads of each kind of the model's layers that the GPU's worker has a step for, in the table's
  // order (forward/kinds.ts's gpu): the names of the tensors of its layers alone, why the GPU would not take them (null:
  // it would), its numbers in the GPU's plan
  gpuKinds: { kind: LayerKind; names: string[]; unfit: string | null; plan: Partial<KindNumbers> }[];
  // T375.2: some layer keeps a state in place of keys and values, of whatever kind (the plan's layers say)
  stateful: boolean;
  // the block of a rotated basis (0: the model's own basis)
  rotated: number;
  sharedClassifier: boolean;
  // T545: every layer's kind and its place among the layers of its kind; how many layers keep keys and values in the
  // cache (every one, but an LFM2's convolution layers and a Qwen3.5's linear-attention layers); and the bytes of the
  // state the GPU's worker goes on from, as it goes up and comes back (an LFM2's convolution layers' rows, T271.2 a
  // Qwen3.5's linear-attention layers' states and rows; 0: none)
  kinds: LayerKind[]; places: number[]; attending: number; stateBytes: number;
  moe?: Moe | null;
  sparseAttn?: SparseAttn | null;
  gatedResidual?: GatedResidual | null;
  ngramPle?: NgramPle | null;
};
// T375.4, T375.5: whether the GPU takes a matrix as it is packed: its packing's line of jobs.ts's PACKED says how the GPU
// holds it (gpu.ts widens int6 to int8, T155, and takes ternary as it is, T232), in the groups that line says. A
// matrix that is not packed, or whose packing the GPU has not, stays on the CPU. (T547.3.1: a stack whose layers are each
// of a kind of their own, where the GPU takes every layer's)
const onGpuAs = (m: Held): boolean => {
  if (m.kind === "layers") return Boolean(m.layers?.every(onGpuAs));
  const packing = packingOf(m.kind);
  return Boolean(packing?.gpu) && m.group === packing?.group;
};
// T545: the kind of the layers a matrix or a vector of the GPU's is of, where it is not every layer's (its places index
// those layers alone: an LFM2's attending layers are some of its layers). T568.4: the kind of the model's that names it
// (forward/kinds.ts's gpu: an attending layer's q, k, v and o; T271.2 a Qwen3.5's linear-attention layers'; wout and conv
// are those of the kind that keeps a state, whichever the model has: no model has both, and one that did would be the
// first of the table's)
export const kindOf = (name: string, { gpuKinds }: { gpuKinds: Shape["gpuKinds"] }) => gpuKinds.find(({ names }) => names.includes(name))?.kind;
// where the model's tensors are in the memory: the matrices (null: the model has none of that name), and the addresses
// of the vectors and the tables (0: none)
export type Placed = {
  base: number; embedding: Tensor;
  wq: Held | null; wk: Held | null; wv: Held | null; wo: Held | null; w1: Held | null; w2: Held | null; w3: Held | null; wcls: Held | null;
  attW: number; ffnW: number; attB: number; ffnB: number; finalW: number; finalB: number; bo: number; b1: number; b2: number; bq: number; bk: number; bv: number;
  qNorm: number; kNorm: number; cosTable: number; sinTable: number; positions: number; channels: number[];
  // T261: the norms behind the attention and behind the FFN (0: the model has none); T261.4: RoPE's tables of the
  // local layers (0: none)
  attPost: number; ffnPost: number; localCos: number; localSin: number;
  // T271.1: the signs of a rotated basis by the width a matrix reads (their addresses: null in the model's own basis)
  signs: Record<number, number> | null;
  // T334.1: the number every layer ends by multiplying the stream by (0: none), and a Gemma 4's tensors that no other
  // model has, by the GPU's names: the attention of its layers of wide heads and what every layer makes of its input of
  // a table of its own (the gate, the projection back, its norm), and the norms of the wide heads and the layer's number
  layerScale: number;
  sized: { matrices: Record<string, Held>; qNormWide: number; kNormWide: number; perLayerNorm: number; plePost: number };
  // T547.3.4: the codebooks of llama.cpp's blocks, the checkpoint's row (its address: 0, a file with no such rows)
  codebooks: number;
  // T568.4: the matrices and vectors the kinds of its layers have of their own on the GPU, by the GPU's names (forward/kinds.ts's
  // gpu: T545 an LFM2's matrices in and out of its convolution layers and their taps; T271.2 a Qwen3.5's linear-attention
  // layers' matrices and their gates' vectors, and the gate of its full-attention layers' output), where the model has them
  own: { matrices: Record<string, Held>; vectors: Record<string, Vector> };
  moeRouterBias?: number; moeB1?: number; moeB2?: number; moeB3?: number; moeSharedGate?: number;
};
// what the GPU is to take of the model (gpuFit()'s matrices and vectors), why it would take none or no steps, and the
// places in the memory it answers into (0: none)
// (T334.1: inputs, a Gemma 4's inputs of every layer of a block's tokens)
export type Taken = { matrices(steps?: boolean): Record<string, Held>; vectors(): Vectors; whyNot: string | null; tokensWhyNot: string | null; staging: number; rows: number; ids: number;
  inputs: number };

/** T349: what the GPU would hold of one engine's model, and why it would not take it (createForward() asks before it
 * allocates the places the GPU writes to).
 * T378.2: shape, the model's facts, and weights, where its tensors are in the memory (createForward() makes both once,
 * for this and for gpuSide()); device: { gpuRoom, sharedMemory, oneThread }, what the device and the page give;
 * direct: the model is on the GPU alone (T156). */
// T941.2: Safari (navigator.deviceMemory === undefined) bounds small-model GPU table placement by adapter.limits.maxBufferSize.
// Canonical policy mirrors src/python/engine/gpufit.py.
/** T3139.2.1: Stateful layer kinds with WebGPU kernels and dispatch support. */
export const GPU_SUPPORTED_STATEFUL_KINDS: ReadonlySet<string> = new Set(["linear", "convolution", "mamba2", "rwkv7"]);

export const SAFARI_GPU_TABLE_BUDGET_RATIO = 0.65;
export const SAFARI_SINGLE_BUFFER_RATIO = 0.5;
export function safariTablesFit({ totalGpuBytes, tableBytes, embeddingBytes = 0, maxBufferSize, deviceMemory, sharedClassifier = true,
  safetyRatio = SAFARI_GPU_TABLE_BUDGET_RATIO, singleBufferRatio = SAFARI_SINGLE_BUFFER_RATIO }: {
  totalGpuBytes: number; tableBytes: number; embeddingBytes?: number; maxBufferSize: number | undefined;
  deviceMemory?: number; sharedClassifier?: boolean; safetyRatio?: number; singleBufferRatio?: number;
}): boolean {
  if (deviceMemory !== undefined) return true;
  if (maxBufferSize === undefined || maxBufferSize <= 0) return false;
  if (totalGpuBytes < 0 || tableBytes < 0 || embeddingBytes < 0) return false;
  const budget = Math.floor(maxBufferSize * safetyRatio);
  const singleLimit = Math.floor(maxBufferSize * singleBufferRatio);
  if (totalGpuBytes > budget || tableBytes > singleLimit) return false;
  return sharedClassifier || embeddingBytes <= singleLimit;
}

export function gpuFit({ shape, weights, device, direct }:
  { shape: Shape; weights: Placed; device: { gpuRoom: number | undefined; sharedMemory: boolean; oneThread?: boolean; deviceMemory?: number; maxBufferSize?: number }; direct: Direct | undefined }) {
  const { dim, layers, headSize, vocab, seqLen, hidden, kvDim, qDim, D, layerNorm, gatedFfn, activation, local, extras, gpuKinds, stateful,
    rotated, sharedClassifier, kinds, stateBytes, layerShapes, perLayer, counts, stackPlaces, moe } = shape;
  const { embedding, wq, wk, wv, wo, w1, w2, w3, wcls, attW, ffnW, attB, ffnB, bo, b1, b2, bq, bk, bv, qNorm, kNorm, positions, attPost, ffnPost, own, sized,
    layerScale, channels, moeRouterBias = 0, moeB1 = 0, moeB2 = 0, moeB3 = 0, moeSharedGate = 0 } = weights;
  // (T334.1: the size of a Gemma 4's wide heads)
  const wideHead = Math.max(headSize, ...layerShapes.map(({ head }) => head));
  // T545: how many layers a matrix or a vector of that name is of (every layer, or those of its kind: kindOf()); T334.1:
  // a matrix's stack says it (a Gemma 4's narrow and wide ones are each of some of its layers)
  const countOf = (name: string) => Object.entries(counts).find(([k]) => k === name)?.[1] ?? (kindOf(name, shape) ? kinds.filter((kind) => kind === kindOf(name, shape)).length : layers);
  const { gpuRoom, sharedMemory, oneThread } = device;
  // why this model's prompt stays on the CPU, or null: the first stage (T135) takes Llama's layers of int8 weights
  // (T153: with Qwen2's biases, Qwen3's norms of the heads and heads of another size than dim / heads as well; T154:
  // GPT-2's and GPT-NeoX's as well, whose FFN has no gate: w3 is null; T155: int6 weights and 64-bit memories too)
  // (a function, not a const: gpuUnfit runs before this line, AGENTS.md)
  // T334.2: steps, those of a generation's steps too: a matrix no layer a prompt's block runs has (a Gemma 4's wider FFN,
  // whose layers come after the last that keeps keys and values: its stacks' places of those layers are all -1) goes to
  // the GPU only where the steps do (E2B's are some 1.1 GB, which a device of 8 GB's room for the prompts' layers
  // had not, models.yml's run 44647159901)
  function gpuMatrices(steps = false) {
    const block = lastKept(shape) + 1, blockless = (name: string) => Object.entries(stackPlaces).find(([k]) => k === name)?.[1]?.slice(0, block).every((place) => place < 0) ?? false;
    // (T568.4: and the kinds' own, after every model's)
    // (T334.1: and a Gemma 4's own)
    const out: Record<string, Held> = {};
    for (const [name, m] of Object.entries({ wq, wk, wv, wo, w1, w2, w3, ...own.matrices, ...sized.matrices })) {
      if (m && (steps || !blockless(name))) out[name] = m;
    }
    return out;
  }
  // (T155: int6 weights too, widened to int8 on the GPU, and a model in a 64-bit memory: gpu.ts; T232: ternary weights
  // as they are, in their groups of 128. The 27B, T233, is ternary in a rotated basis with linear-attention layers: the
  // GPU's worker has both since T271.2 and T271.1, a rotated basis the packed forms' alone, which it chooses among)
  function gpuUnfit() {
    // (T568.4: why the GPU would not take the layers of a kind, the kind's to say: T229, a Qwen3.5's linear-attention
    // layers were kept off here until T271.2, and those of heads wider than the delta rule takes still are)
    const kindUnfit = gpuKinds.find(({ unfit }) => unfit)?.unfit;
    if (kindUnfit) return kindUnfit;
    // (T260: an LFM2's convolution layers were kept off here until T545, which gave the GPU's worker a step for them and
    // the state they go on from. T375.2: and a kind of layer that keeps a state which the engine comes to have, and the
    // GPU's worker has no step for: on the CPU until the GPU has it too)
    const hasSupportedStateful = kinds.some((k) => GPU_SUPPORTED_STATEFUL_KINDS.has(k))
      && kinds.every((k) => k === "attention" || GPU_SUPPORTED_STATEFUL_KINDS.has(k));
    if (stateful && !hasSupportedStateful) return REASONS.stateful;
    // (T271.1: a rotated basis whose blocks the GPU's shader takes)
    if (rotatedBlockUnfit(rotated)) return REASONS.rotatedBlock;
    // T375.5 (T484): the GPU's layers are of two pairs, RMSNorms with a gated FFN (a Llama's) and LayerNorms with
    // GPT-2's FFN (T154); gpu.ts picks between them by the norms and by whether there is a third matrix. An
    // architecture of another pair, which the CPU's engine runs by its facts (T375.2), stays there
    // T3139.2.2: LayerNorm + gated FFN (StableLM, Cohere, Cohere2, OLMo, DBRX) is supported on WebGPU.
    if (!layerNorm && !gatedFfn) return REASONS.pair;
    // T261.4: and what a Gemma 3 has besides, which the GPU's layers have now: a GELU in the gate of its FFN (GEGLU), a
    // norm behind the attention and behind the FFN (RMSNORM_ADD), layers that attend a window (the flash tiles' window)
    // or are turned by tables of their own (a second table of angles); T344: the exact GELU in the gate (GEGLU_ERF, a
    // Spark-X2.5's, whose gate of each head of the attention's output is HEAD_GATE). Not an activation no shader has (a
    // BitNet's squared ReLU), nor norms behind LayerNorms, nor what a Gemma 4 has besides (T261: until T261.4 a Gemma 3
    // was kept off by this line too). An FFN without a gate is GELU's on the GPU, as it was (T154)
    if ((gatedFfn && !isGated(activation)) || extras) return REASONS.pair;
    // T884.2.1, T3012, T3139.2.2: routed Sparse MoE (<= 256 experts) and shared-expert MoE (shared > 0) fit on GPU
    // when their required MoE matrices (moe_router, moe_w1..3, and moe_shared_w1..3 when shared > 0) are present.
    if (shape.moe) {
      if (shape.moe.experts < 2 || shape.moe.experts > 256 || shape.moe.top_k < 1) return REASONS.pair;
      const mats = gpuMatrices();
      if (!mats.moe_router || !mats.moe_w1 || !mats.moe_w2 || !mats.moe_w3) return REASONS.pair;
      if (shape.moe.shared > 0 && (shape.moe.shared_dim < 1 || !mats.moe_shared_w1 || !mats.moe_shared_w2 || !mats.moe_shared_w3)) {
        return REASONS.pair;
      }
    }
    // T3139.2.3: Qwen4 N-gram PLE, weighted Sparse Attention, and Hyper-Connections are supported on WebGPU.
    if (
      shape.ngramPle &&
      (shape.ngramPle.dim < 1 ||
        shape.ngramPle.n < 1 ||
        shape.ngramPle.buckets < 1 ||
        shape.ngramPle.target_layer < 0 ||
        shape.ngramPle.target_layer >= layers)
    ) {
      return REASONS.pair;
    }
    if (
      shape.sparseAttn &&
      (shape.sparseAttn.index_heads < 1 ||
        shape.sparseAttn.index_dim < 1 ||
        shape.sparseAttn.block_size < 1 ||
        shape.sparseAttn.top_blocks < 1)
    ) {
      return REASONS.pair;
    }
    if (shape.gatedResidual?.hyper_connections && (shape.gatedResidual.streams < 1 || shape.gatedResidual.streams > 16 || shape.gatedResidual.rank < 1)) {
      return REASONS.pair;
    }
    if ((attPost || ffnPost) && layerNorm) return REASONS.pair;
    // T334.1: a Gemma 4's layers are on the GPU's blocks (heads of their sizes, keys and values of another layer's, the
    // heads of v normalized, an input of every layer, the layer's number), but for an FFN of its wider ones in a layer a
    // block runs (none of the E2B's: its wider ones are those of the layers after the last that keeps keys and values),
    // and for layers of one table of RoPE with heads of two sizes (the tables are of one head's angles: no Gemma 4's)
    // (and none of its layers that read another's keys and values comes before the last that keeps its own: no Gemma 4's)
    if (layerShapes.slice(0, lastKept(shape) + 1).some(({ double, kept }) => double || kept < 0)) return REASONS.pair;
    if ([true, false].some((isLocal) => new Set(layerShapes.filter((_, l) => shape.locals.includes(l) === isLocal).map(({ head }) => head)).size > 1)) return REASONS.pair;
    // (T371, the owner's choice C: a memory not shared on an isolated page is ?threads=1's, or one the browser would
    // not share, or a 64-bit one with no shared kernels for it)
    if (!sharedMemory) return !globalThis.crossOriginIsolated ? REASONS.notIsolated : oneThread ? REASONS.oneThread : REASONS.notShared;
    if (headSize <= 0 || headSize % 4 || layerShapes.some(({ head }) => head <= 0 || head % 4)) return REASONS.heads;
    if (!Object.values(gpuMatrices()).every(onGpuAs)) return REASONS.floats;
    // T148: the layers twice, in this memory and on the GPU (T156 will keep one): a device with too little memory
    // for both keeps the CPU's alone (a phone or an Apple shares its memory between the two)
    // (T153, the review: with the GPU's own keys and values, float16, as the prompt may fill the whole context: Qwen3
    // 0.6B's are 0.47 GB at 4096 positions, 95% of its layers')
    const onGpu = layersOnGpu();
    if (gpuRoom !== undefined && onGpu > gpuRoom && !direct) return REASONS.layersRoom(onGpu);
    return null;
  }
  // the bytes of the layers on the GPU, and its own keys and values (T334.2: steps, with what only the steps read)
  // (T334.2's review: the keys and values of each attending layer that keeps its own, of its own heads, as the GPU's
  // worker makes them (block.ts's grow()) and alone.ts's gpuBytes() counts them: a Gemma 4's layers that read another's
  // keep none, and its narrow layers' are narrower than kvDim, the widest heads'. E2B's were counted 3.9 times over)
  const keptWidth = layerShapes.reduce((sum, { head, kvHeads: lKvHeads, kept }, l) => sum + (kinds[l] === "attention" && kept >= 0 ? lKvHeads * head : 0), 0);
  function layersOnGpu(steps = false) {
    // (T545: each of the layers it is of, and the keys and values of the attending ones; and the state the convolution
    // layers go on from, with its copy where a block's comes back; T271.2: the linear-attention layers' too)
    // (T547.3.1: a stack whose layers are each of a kind of their own, each layer's as its kind)
    return Object.entries(gpuMatrices(steps)).reduce((bytes, [name, m]) => bytes + m.rows * m.n *
      (m.layers ? m.layers.reduce((sum, layer) => sum + gpuWeightBytes(layer.kind), 0) : countOf(name) * gpuWeightBytes(m.kind)), 0) +
      Object.entries(gpuVectors()).reduce((bytes, [name, { size }]) => bytes + countOf(name) * size * 4, 0) + 2 * keptWidth * seqLen * 2 +
      2 * stateBytes;
  }
  // T152: why a generation's steps stay on the CPU, or null. A step on the GPU is T150's and T175's fused layer (gpu.ts):
  // Llama's (RMSNorm, RoPE on whole heads, SwiGLU), and T226: with what the prompt's blocks take besides (T153: Qwen2's
  // biases of q, k and v, Qwen3's norms of the heads and heads of another size than dim / heads; T154: GPT-2's and
  // GPT-NeoX's LayerNorm, biases, GELU, learned positions, RoPE on a part of a head, parallel residual), and T92's
  // outlier channels (the GPU's classifier multiplies floats for such a model, and needs no columns apart); T261.4.2: a
  // Gemma 3's windows, GELU gate and norms behind; T545.2: an LFM2's convolution layers; T271.3: a Qwen3.5's
  // linear-attention layers; T547: matrices of llama.cpp's blocks. The keys and values are float16 as the GPU's, or
  // float32 where the CPU keeps them so (T160, widened on the way back and narrowed on the way up). What is left: a
  // classifier and an embedding of int8 or int6 in groups of 32 (T232: or ternary in groups of 128; of a ternary
  // classifier the GPU takes the outlier channels apart as this does, shaders.ts's TAKE_OUTLIERS; T547.3.6: or each of
  // its own packing where one is of llama.cpp's blocks); and the memory for the classifier, the embedding where it is
  // another table, RoPE's table and the vocabulary's three arrays of the sampling, besides the layers
  function tokensUnfit() {
    // (T545: an LFM2's steps stayed on the CPU here until T545.2, which gave a token's fused layer its convolution layers)
    // (T271.2: a Qwen3.5's steps stayed on the CPU here until T271.3, which gave a token's layer its linear-attention layers)
    // (the embedding as the GPU holds the classifier: in the same packing there, and in its groups)
    // (T547.2.3: and a packing of a scale a group: no EMBED reads llama.cpp's blocks, Q4_K's. T547.3.6: each table in a
    // packing of its own where one of them is of llama.cpp's blocks, which the GPU embeds and multiplies by its type's
    // shaders (Saluki's: an embedding of IQ1_M, a classifier of IQ3_S); not with outlier channels, whose classifier is
    // multiplied as floats of int8)
    // (T334.1: a Gemma 4's steps stayed here until T334.2, which gave a token's layer what its layers have besides, which a
    // prompt's block has, and the cap of its logits; its inputs of every layer read a token's rows of a table the CPU
    // keeps, a step a request (gpuside.ts's tokensMost). T334.3: on the GPU alone too, whose table stays where the CPU
    // reads its rows)
    // (T334.2's review: and the matrices of the steps' alone as they are packed, as gpuUnfit() asks of the prompts': a
    // Gemma 4's wider FFN, which no layer of a block has)
    if (!Object.values(gpuMatrices(true)).every(onGpuAs)) return REASONS.floats;
    const held = wcls && onGpuAs(wcls) ? packingOf(wcls.kind)?.gpu?.as ?? null : null;
    const embPacking = packingOf(embedding.kind);
    const embedded = embPacking?.gpu && embedding.group === embPacking.group ? embPacking.gpu.as : null;
    const blocks = Boolean(held && embedded && (!PACKED[held].scale || !PACKED[embedded].scale));
    if (!wcls || !held || !embedded || (blocks ? channels.length > 0 : !PACKED[held].scale || embedded !== held)) {
      const isFloat = (kind: string) => kind === "f32" || kind === "f16" || kind === "float32" || kind === "float16";
      const floats = !wcls || isFloat(wcls.kind) || isFloat(embedding.kind);
      return floats ? REASONS.floatClassifier : REASONS.packedClassifier;
    }
    // (T548, the owner's choice: a browser that does not say the device's memory (Safari, Firefox) takes them too; T205
    // kept them off it after an iPhone's tab went down in /benchmark/'s model section with the classifier and the
    // embedding on the GPU as well. Undone for Safari if the owner's iPhone goes down)
    // (T547.3.6's review: each table as it is packed: Saluki's embedding of IQ1_M is half the bytes of its classifier)
    const table = vocab * dim * gpuWeightBytes(wcls.kind), embeddingBytes = vocab * dim * gpuWeightBytes(embedding.kind);
    // (GPT-2's positions on the GPU as well, a row a position)
    // (T261.4.2: a Gemma 3's local layers' table of RoPE as well; T334.2: a Gemma 4's first table is of its wide heads)
    // (T545.2: and the state as the last step of a request leaves it, read back with its ids)
    const onGpu = layersOnGpu(true) + table + (sharedClassifier ? 0 : embeddingBytes) + (wideHead + (local ? headSize : 0)) * seqLen * 4 + 3 * vocab * 4 + (positions ? seqLen * D : 0) +
      stateBytes;
    if (gpuRoom !== undefined && onGpu > gpuRoom) return REASONS.classifierRoom(onGpu);
    // T941.2: when navigator.deviceMemory is hidden (Safari), bound small-model embedding/classifier GPU placement
    // using adapter.limits.maxBufferSize with a safety margin so small models run on GPU without iOS Jetsam OOM.
    if ("deviceMemory" in device && device.deviceMemory === undefined && !safariTablesFit({
      totalGpuBytes: onGpu, tableBytes: table, embeddingBytes, maxBufferSize: device.maxBufferSize,
      deviceMemory: device.deviceMemory, sharedClassifier,
    })) return REASONS.classifierRoom(onGpu);
    return null;
  }
  // the vectors of every layer the GPU reads (gpu.ts's plan.vectors): the norms' weights; T153: Qwen2's biases of q,
  // k and v, Qwen3's norms of a head of q and of k; T154: GPT-2's and GPT-NeoX's biases of the two LayerNorms, of q,
  // k and v and of o, w1 and w2. Each one's address here and its floats a layer
  function gpuVectors(): Vectors {
    return { attention: { at: attW, size: dim }, ffn: { at: ffnW, size: dim },
      ...(layerNorm ? { attentionBias: { at: attB, size: dim }, ffnBias: { at: ffnB, size: dim } } : {}),
      ...(bq ? { bq: { at: bq, size: qDim } } : {}),
      ...(bk ? { bk: { at: bk, size: kvDim } } : {}),
      ...(bv ? { bv: { at: bv, size: kvDim } } : {}),
      // (T334.1: of the layers of their stacks, where those are some of the layers: a Gemma 4's narrow ones)
      ...(qNorm ? { qNorm: { at: qNorm, size: headSize, ...stacked("q_norm") }, kNorm: { at: kNorm, size: headSize, ...stacked("k_norm") } } : {}),
      ...(bo ? { bo: { at: bo, size: dim } } : {}),
      ...(b1 ? { b1: { at: b1, size: hidden } } : {}),
      ...(b2 ? { b2: { at: b2, size: dim } } : {}),
      ...(attPost ? { attentionPost: { at: attPost, size: dim } } : {}), ...(ffnPost ? { ffnPost: { at: ffnPost, size: dim } } : {}),
      // T568.4: the kinds' own (forward/kinds.ts's gpu: T545 an LFM2's taps; T271.2 a Qwen3.5's taps, its gates' two
      // small matrices, their biases, decays and the norm of a value head)
      ...own.vectors,
      // T334.1: a Gemma 4's own: the norms of its wide heads (of their stacks' layers), the norm of what every layer makes of
      // its input of a table of its own, and every layer's number
      ...(sized.qNormWide ? { qNormWide: { at: sized.qNormWide, size: wideHead, ...stacked("q_norm_wide") }, kNormWide: { at: sized.kNormWide, size: wideHead, ...stacked("k_norm_wide") } } : {}),
      // (T334.1: and the norm of the projection of the embedded rows into the inputs of every layer, one, every layer's)
      ...(perLayer ? { perLayerNorm: { at: sized.perLayerNorm, size: perLayer.width, count: 1 } } : {}),
      ...(sized.plePost ? { plePost: { at: sized.plePost, size: dim } } : {}), ...(layerScale ? { layerScale: { at: layerScale, size: 1 } } : {}),
      ...(moeRouterBias && moe ? { moeRouterBias: { at: moeRouterBias, size: moe.experts } } : {}),
      ...(moeB1 && moe ? { moeB1: { at: moeB1, size: moe.experts * moe.expert_dim } } : {}),
      ...(moeB2 && moe ? { moeB2: { at: moeB2, size: moe.experts * dim } } : {}),
      ...(moeB3 && moe ? { moeB3: { at: moeB3, size: moe.experts * moe.expert_dim } } : {}),
      ...(moeSharedGate && moe && moe.shared > 0 ? { moeSharedGate: { at: moeSharedGate, size: dim } } : {}) };
  }
  // (a vector's count of layers where its stack is of some of them alone, as its tensor counts them)
  function stacked(tensor: TensorName) {
    const count = counts[tensor];
    return count !== undefined && count !== layers ? { count } : {};
  }
  // T545: the same, each with the kind of the layers it is of where it is not every layer's (kindOf()), for the plan
  function gpuVectorsOf(): Vectors {
    const base = gpuVectors();
    const isVectorKey = (k: string): k is keyof Vectors => k in base;
    const out: Vectors = { ...base };
    for (const [name, vector] of Object.entries(base)) {
      const of = kindOf(name, shape);
      if (of && isVectorKey(name)) out[name] = { ...vector, of };
    }
    return out;
  }
  return { matrices: gpuMatrices, vectors: gpuVectorsOf, unfit: gpuUnfit, tokensUnfit };

}
