import type { GatedResidual, Moe, NgramPle, SparseAttn } from "../form.ts";
// contracts/gpu/protocol.ts (T368.2): what forward.ts and the model's GPU worker say to one another. Types alone:
// nothing of this file is in what a browser gets (it is read with `import type`).
//
// The worker is src/runtime/gpu.ts (its head says what each message does), which forward.ts makes
// (src/runtime/forward/gpuside.ts) and hands the model in a plan: Started, of { type: "start" }, a model whose layers are
// in the shared memory too; Opened, of { type: "open" } (src/runtime/forward/alone.ts's gpuOnlyPlan(), posted by
// src/runtime/worker/weights.ts), a model on the GPU alone (T156), whose bytes follow as { type: "weights" }.
// A prompt's block, a generation's steps and the keys and values are asked for by a message and answered in the control
// area: the words of that answer are src/runtime/jobs.ts's constants (GPU_DONE, GPU_FAILED, GPU_BEAT, GPU_WANTED), which
// the plan carries as words. They are numbers there, and stay that.
//
// Both ends are JavaScript still, which no compiler reads: tests/contracts/plan-keys-check.ts holds the plans' keys written
// (forward/) to the keys read (gpu/) and to these types, and the messages' kinds and keys to ToGpu and FromGpu.

import type { Activation, LayerKind, TensorName } from "../plan.ts";

/** Quantization/packing encoding supported by GPU weight buffers (native int8/int6/ternary/binary or GGUF K/IQ blocks). */
export type GpuPacking = "int8" | "int6" | "ternary" | "binary" | "Q4_K" | "Q2_K" | "Q3_K" | "Q5_K" | "Q6_K" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ3_XXS" | "IQ3_S" | "IQ1_S" | "IQ1_M" | "IQ4_XS";

/** Per-layer weight matrix descriptor (`rows x n`, packing, and `[values, scales]` offsets per layer; `at[l] === -1` skips layer `l`). */
export type Matrix = { rows: number; n: number; packing: GpuPacking | "layers"; packings?: GpuPacking[]; layers: [number, number][]; of?: LayerKind; at?: number[] };

/** Single 2D lookup/projection table descriptor (classifier or embedding) with `[values, scales]` byte offsets. */
export type Table = { rows: number; n: number; packing: GpuPacking; at: [number, number] };

/** Contiguous float32 vector stack descriptor with base byte offset `at`, per-layer element `size`, and optional layer kind/count. */
export type Vector = { at: number; size: number; of?: LayerKind; count?: number };

/** Collection of norm, bias, convolution, gate, and per-layer vector descriptors uploaded to the GPU worker. */
export type Vectors = {
  attention: Vector;
  ffn: Vector;
  attentionBias?: Vector;
  ffnBias?: Vector;
  bq?: Vector;
  bk?: Vector;
  bv?: Vector;
  qNorm?: Vector;
  kNorm?: Vector;
  bo?: Vector;
  b1?: Vector;
  b2?: Vector;
  // T261.4: a Gemma 3's norms behind the attention and behind the FFN
  attentionPost?: Vector;
  ffnPost?: Vector;
  // T545: the taps of an LFM2's convolution layers (taps rows of dim a layer; T271.2: a Qwen3.5's linear-attention
  // layers', taps rows of their mixed q, k and v)
  conv?: Vector;
  // T271.2: a Qwen3.5's linear-attention layers' gates: their two small matrices (float32, a row of dim a value head),
  // dt_bias and the decay (one a value head), and the norm of a value head
  wb?: Vector;
  wa?: Vector;
  dtBias?: Vector;
  decay?: Vector;
  deltaNorm?: Vector;
  // T334.1: a Gemma 4's norms of the heads of q and k of its layers of wide heads, the norm of what every layer makes of
  // its input of a table of its own, and the number every layer ends by multiplying the stream by (one a layer)
  qNormWide?: Vector;
  kNormWide?: Vector;
  // (and the norm of the projection of the embedded rows into those inputs, one of every layer's width: its count 1)
  perLayerNorm?: Vector;
  plePost?: Vector;
  layerScale?: Vector;
  // T3007.2: optional gpt-oss MoE router bias and per-expert additive biases
  moeRouterBias?: Vector;
  moeB1?: Vector;
  moeB2?: Vector;
  moeB3?: Vector;
  // T3139.2.2: optional shared-expert sigmoid gate vector ([dim] f32 per layer)
  moeSharedGate?: Vector;
  // T3007.1: learned per-head attention sinks ([n_heads] f32 per attending layer)
  attnSinks?: Vector;
};

/** Partial map of GPU-resident `Matrix` descriptors keyed by canonical `TensorName`. */
export type Matrices = Partial<Record<TensorName, Matrix>>;

/** GPU token-generation plan describing classifier/embedding tables, final norm, outlier channels, output `ids` offset, and `most` steps per submission. */
export type Tokens = {
  classifier: Table;
  embedding: Table | null;
  final: number;
  finalBias: number;
  positions: number;
  outliers: boolean;
  channels: number[];
  ids: number;
  most: number;
  softcap: number;
};

/** Classifier and optional separate embedding `Table` descriptors for GPU-only (`direct`) checkpoint streaming. */
export type Tables = { classifier: Table; embedding: Table | null };

/** Int32 word indices in the shared control area (`done`, `failed`, `beat`, `wanted`) synchronizing `forward.ts` with the GPU worker. */
export type Words = { done: number; failed: number; beat: number; wanted: number };

/** Test/diagnostic override flags (`?gpuTest=`); all fields are unset in normal user sessions. */
export type Force = {
  fallback?: boolean;
  always?: boolean;
  quick?: boolean;
  only?: boolean;
  matrices?: string;
  attention?: string;
  tokens?: string;
  tokenAttention?: string;
  pieceBytes?: number;
  tablePieceBytes?: number;
  // T565: the most bytes of a bundle of a linear-attention layer's states (gpu/linear.ts), so that a small model's go
  // in bundles as the 27B's past a buffer of the device do
  stateBytes?: number;
};

/** Cached shader-selection choices persisted per adapter `key` across visits to skip redundant shader timing. */
export type Remembered = { key?: string; matrices?: string; attention?: string; tokens?: string; tokenAttention?: string; alone?: unknown };

/** Stateful-layer sizing numbers (`convolution`, `linear`) carried on `Started`; `null` when absent from the model. */
export type KindNumbers = {
  convolution: { taps: number } | null;
  linear: { keyHeads: number; valueHeads: number; keyDim: number; valueDim: number; taps: number; normGate?: "silu" | "sigmoid" } | null;
};

/** Complete GPU worker initialization plan sent with `{ type: "start" }`, holding geometry, shared-memory offsets, and control words. */
export type Started = KindNumbers & {
  dim: number;
  hidden: number;
  layers: number;
  heads: number;
  kvHeads: number;
  headSize: number;
  // the values of a head RoPE turns (0: a GPT-2; T255's layers it leaves alone, and T334.1's of their own heads, are each
  // layer's shape's turned: shapes)
  turned: number;
  seqLen: number;
  kvStart: number;
  eps: number;
  layerNorm: boolean;
  parallel: boolean;
  // T261.4: the activation of the FFN (its gate's, where it has one: a Gemma 3's GELU); every layer's window, the last
  // positions it attends (0: every one); the layers RoPE turns by the local tables, and where those are (0: none)
  activation: Activation;
  windows: number[];
  scoreSoftcap?: number;
  local: number[];
  localCos: number;
  localSin: number;
  // T545: every layer's kind ("attention", or "convolution": an LFM2's; T271.2 "linear": a Qwen3.5's) and its place
  // among the layers of its kind; of the convolution layers, the taps; T271.2: of the linear-attention layers, their
  // heads and their sizes and the taps of their convolution; null where the model has none. The state of those layers
  // is staged after the keys and values (staging), as the CPU's kinds put it there (forward/convolution.ts, linear.ts:
  // the convolution layers' rows; the linear-attention layers' states, then their rows). The GPU's own keys and values,
  // and the places a block's come back to, are the attending layers' alone
  kinds: LayerKind[];
  places: number[];
  // T271.1: a rotated basis (T237): its block, and where the signs of each width a matrix reads are (float32, Python's,
  // each times 1 / sqrt(block)); null: the model's own basis
  rotated: { block: number; signs: { width: number; at: number }[] } | null;
  // T334.1: every layer's heads (their size, and whether they are the wide ones', whose tensors are the matrices named
  // _wide and the vectors qNormWide and kNormWide), its places in its stacks (stack: of q, o and the norm of q's heads;
  // kept: of k, v and the norm of k's heads, -1 where it reads another layer's keys and values; reads: the place among
  // the attending layers of the layer whose keys and values it attends over), whether its FFN is the wider one (no block
  // runs such a layer: forward/gpufit.ts), and the values of a head RoPE turns in it (0: none). A prompt's block runs the
  // layers up to the last that keeps keys and values of its own or a state (forward/gpufit.ts's lastKept)
  shapes: LayerShape[];
  blockLayers: number;
  // T334.1: the heads of v normalized (an RMSNorm of weights of ones: a Gemma 4's), and the inputs of every layer of a
  // table of their own (a Gemma 4's: their width, and where the CPU puts a block's rows of the table, [tokens][layers]
  // [width] floats; null: none): the GPU projects the embedded rows (per_layer_projection), norms them (perLayerNorm)
  // and adds the rows, and every layer gates them by the stream, projects back and adds them to it normed (plePost)
  valueNorm: boolean;
  perLayer: { width: number; inputs: number } | null;
  // the most tokens of a block
  batch: number;
  matrices: Matrices;
  // T547.3.4: where the codebooks of llama.cpp's blocks are (the checkpoint's row "codebooks", engine/dtypes.py's
  // CODEBOOKS bytes: convert/grids.py's codebooks()); 0: the model has none
  codebooks: number;
  vectors: Vectors;
  rows: number;
  tokens: Tokens | null;
  cos: number;
  sin: number;
  staging: number;
  force: Force;
  remembered: Remembered | undefined;
  // the model is on the GPU alone (it was opened first)
  direct: boolean;
  words: Words;
  moe?: Moe | null;
  sparseAttn?: SparseAttn | null;
  gatedResidual?: GatedResidual | null;
  ngramPle?: NgramPle | null;
};

/** Pre-download GPU-only plan sent with `{ type: "open" }` so buffers can be allocated before checkpoint weights stream in. */
export type Opened = { layers: number; matrices: Matrices; tables: Tables; force: Force; remembered: Remembered | undefined; kinds?: LayerKind[];
  places?: number[] };

/** Shared-memory KV-cache location for one attending layer (`ring === 0` is linear; otherwise ring-buffered mod `ring`). */
export type CachePlace = { keys: number; values: number; ring: number; row: number };

/** Per-layer head geometry, stack indices, and RoPE width carried inside `Started.shapes`. */
export type LayerShape = { head: number; kvHeads: number; wide: boolean; stack: number; kept: number; reads: number; double: boolean; turned: number };

/** CPU KV-cache layout (`places` per attending layer and float16 `half` flag) uploaded before GPU token steps. */
export type Cache = { places: CachePlace[]; half: boolean };

/** Token-sampling parameters forwarded to the GPU sampler (`topK`, `minP`, `presence` are `0` when disabled). */
export type Sampling = { temperature: number; topp: number; penalty: number; topK: number; minP: number; presence: number; stops: number[] };

/** Discriminated union of all messages sent from `forward.ts` / `worker/weights.ts` to `src/runtime/gpu.ts`. */
export type ToGpu =
  | { type: "open"; plan: Opened; flow: SharedArrayBuffer }
  | { type: "weights"; offset: number; bytes: Uint8Array }
  | { type: "start"; memory: WebAssembly.Memory; plan: Started }
  // T210: tokens, the ids of a model on the GPU alone, which embeds them there. T271.2: fresh, the request goes on from
  // the GPU's own state of the layers that keep one (none, or false: from the CPU's, staged; position 0: none)
  | { type: "prompt"; serial: number; count: number; pos: number; fresh?: boolean; tokens?: number[] }
  | { type: "tokens"; serial: number; count: number; pos: number; fresh?: boolean; from: number; token: number; history: number[]; length: number;
      written: number; cache: Cache | null; settings: Sampling; randoms: number[] }
  | { type: "keys"; serial: number; count: number; pos: number }
  | { type: "stop" };

/** Outcome of evaluating one candidate shader form during startup (`ms`, `remembered`, or `none` rejection reason). */
export type Tried = { name: string; ms?: number; remembered?: boolean; none?: string };

/** Selected GPU token-generation layer/attention shader forms, timing, and diagnostic trial summaries. */
export type TokensChosen = { form: string; ms: number | undefined; forms: Tried[]; remembered: boolean; pieces: number; attention: string; attentions: Tried[] };

/** Discriminated union of all status, readiness, error, and shutdown messages posted by `src/runtime/gpu.ts`. */
export type FromGpu =
  | { type: "progress" }
  // form, attention, forms, remembered: gpu/forms.ts's formsSaid(); blocks: what a whole block of count tokens takes
  | { type: "ready"; adapter: string; key: string; bytes: number; seconds: number; form: string; attention: string; forms: Tried[];
      remembered: boolean; blocks: { count: number; ms: number }[]; tokens: TokensChosen | null; tokensWhy: string | null | undefined }
  | { type: "unusable"; reason: string }
  | { type: "failed"; reason: string }
  | { type: "lost"; reason: string }
  | { type: "ended" };
