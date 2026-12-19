// T759: exported configuration types and constants split from forward/engine.ts.
import type { Arch, Dtype, Form, Moe, Rotated, Stateful } from "../contracts/form.ts";
import type { Force, FromGpu, KindNumbers, Remembered, ToGpu } from "../contracts/gpu/protocol.ts";
import type { Alone, CpuSpeed, Usage } from "../contracts/messages.ts";
import type { Derived, Layer, Plan, TensorName, Widths } from "../contracts/plan.ts";
import type { Kernels, Packed, Ready } from "../jobs.ts";
import type { AlibiConfig, ClassicOpsConfig, XieluParams } from "./classic-ops.ts";
export type { AlibiConfig, ClassicOpsConfig, XieluParams };
import type { NgramPleReader } from "./ngram-ple.ts";
import type { Spawn } from "./threads.ts";

// Leaf shared types for src/runtime/forward/ (consolidated here to keep the module graph acyclic).
export type Header = number[];
export type Local = { layers: number[]; window: number };
export type Footprint = {
  dtype?: Dtype;
  arch?: Arch;
  int8?: boolean;
  relaxed?: boolean;
  halfKV?: boolean;
  shared?: boolean;
  outliers?: number;
  head_dim?: number;
  gpu?: boolean;
  direct?: boolean;
  hidden?: boolean;
  rotated?: Rotated | null;
  kinds?: Form["kinds"];
  weights?: number;
  local?: Local | null;
  wide?: Form["wide"];
  double?: Form["double"];
  kv_shared?: Form["kv_shared"];
  per_layer?: Form["per_layer"];
  moe?: Form["moe"];
  sparse_attn?: Form["sparse_attn"];
  gated_residual?: Form["gated_residual"];
  ngram_ple?: Form["ngram_ple"];
  rope_scaling?: Record<string, unknown> | null;
} & Stateful;
export type Framed = [string, number];
export type KindFrame = { arrays: Framed[]; widest?: number };
export type CacheForm = Pick<Footprint, "head_dim" | "local" | "wide" | "kv_shared">;
export type Rows = (offset: number, bytes: number, to: number) => void;
export type Direct = {
  stored: number;
  size: number;
  place(offset: number): number;
  rows?: Rows;
  layerWeights: number;
  cpu: CpuSpeed | undefined;
  usage: Usage;
  onLost?(why: string): void;
  verdict?: Alone;
};
export type GpuWorker = {
  postMessage(message: ToGpu): void;
  onmessage: ((event: MessageEvent<FromGpu>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  terminate?(): void;
};
export type Sizes = {
  dim: number;
  hidden: number;
  heads: number;
  kvHeads: number;
  seqLen: number;
  kinds: string[];
  widths: Widths;
  gate: boolean;
  headGate: boolean;
  numbers: Stateful;
};
export type Formed = {
  arch?: string;
  head_dim?: number;
  wide?: { layers: number[]; head_dim: number; kv_heads?: number; k_eq_v?: boolean } | null;
  double?: number[] | null;
  moe?: Moe | null;
} & Stateful;
export type Ring = { size: number; keys: number; values: number; row: number; latest: number };
export type Cache = {
  KV: number;
  half: boolean;
  hold(count: number, windows?: number[], wide?: number[]): number;
  ring: (place: number) => Ring | null;
  index: (place: number) => number;
  width: (place: number) => number;
  row: (place: number) => number;
  offset: (index: number) => number;
  place(): void;
  readonly capacity: number;
  readonly keys: number;
  readonly values: number;
  grow(pos: number): void;
  put(pos: number, keyAt: number, valueAt: number, key: number, value: number, width?: number): void;
  written(pos: number): void;
  unfiniteBy: (pos: number) => boolean;
  putHalves(keyAt: number, valueAt: number, key: number, value: number, width?: number): void;
  reset(): void;
  read(from: number, count: number): { keys: Float32Array; values: Float32Array };
};
export type Held = { rows: number; n: number; kind: "f32" | Packed | "layers"; group?: number; onGpu?: boolean; layer(l: number): number[]; job?: number; ready?: Ready | null; unrounded?: number; layers?: Held[] };
export type Product = [Held | null, number, number, number];
export type Room = { alloc(bytes: number): number; readonly F: Float32Array; readonly U: Uint8Array; readonly H: Uint16Array };
export type CachedExpertAddrs = {
  w1: number;
  w1Scales: number;
  w2: number;
  w2Scales: number;
  w3: number;
  w3Scales: number;
  b1?: number;
  b2?: number;
  b3?: number;
};
export type ExpertCacheStats = {
  hits: number;
  misses: number;
  evictions: number;
  prefetches: number;
  hitRate: number;
  resident: number;
  capacity: number;
  budgetBytes: number;
};
export type ExpertCacheHandle = {
  isBackedBy(room: Room): boolean;
  get(layer: number, expert: number): CachedExpertAddrs;
  recordPicked(layer: number, picked: ArrayLike<number>): void;
  hotExperts(layer: number): number[];
  prefetchLayer(layer: number, experts: readonly number[]): number;
  stats(): ExpertCacheStats;
};
export type Core = {
  plan: Plan; sizes: Sizes; eps: number; k: Kernels; room: Room;
  floats(name: TensorName | keyof Derived): number; matrix(name: TensorName): Held | null;
  at: Record<string, number>; S: number;
  matmuls(input: number, count: number, list: Product[]): void; phase(jobs: number[][]): void;
  cache: Cache;
  extensions?: ForwardExtensions;
};
export type Step = (count: number, pos0: number) => void;
export type Staging = { bytes: number; put(to: number): void; take(from: number): void };
export type Layers = { layer(place: number, fact: Layer): Step; clear?(): void; staging?: Staging };
export type AloneLayers = { matrices(sizes: Sizes, form: CacheForm, l: number): Partial<Record<TensorName, number>>; held?(sizes: Sizes): number; state?(sizes: Sizes): number };
export type OnGpu = {
  names: string[]; matrices?: TensorName[]; vectors?(sizes: Sizes): Record<string, [TensorName, number]>; unfit?(sizes: Sizes): string | null;
  plan?(sizes: Sizes): Partial<KindNumbers>; alone?: AloneLayers;
};
export type Kind = {
  frame(sizes: Sizes): KindFrame & { apart?: Framed[] }; state?(sizes: Sizes, count: number): number[];
  cached?(sizes: Sizes, form: CacheForm, layers: number[]): { widths: number[]; windows: number[] }; staged?(sizes: Sizes, count: number): number;
  layers?(form: Stateful, count: number): boolean[] | null; widths?(form: Stateful): Partial<Widths>;
  make(core: Core, count: number, facts?: Layer[]): Layers;
  gpu?: OnGpu;
};
export type Kinds = Record<string, Kind>;
export type ExtraLayerKind = "mamba2" | "lightning_attn" | "cross_attention";

export type SparseAttnHook = {
  qIndex: (layer: number, xb: Float32Array) => Float32Array;
  kIndex: (layer: number, pos: number) => Float32Array;
};

export type GatedResidualWeights = {
  wDown: Float32Array[];
  wRead: Float32Array[];
  wWrite: Float32Array[];
  wMix: Float32Array[];
};

export type ErgoWeights = {
  routerBias?: (Float32Array | null)[];
  expertNorms?: (Float32Array | null)[];
  residualNorms?: (Float32Array | null)[];
  residualGates?: (Float32Array | null)[];
  useSigmoid?: boolean;
};

export type Mamba2LayerWeights = {
  /** (2 * dInner + 2 * nGroups * stateSize + nHeads, dModel) row-major float32. */
  inProj: Float32Array;
  inProjBias?: Float32Array | null;
  /** (convKernel, convDim) or (convDim, convKernel) row-major float32. */
  conv1dWeight: Float32Array;
  /** True when conv1dWeight is laid out as (convDim, convKernel) (HF/PyTorch layout). */
  conv1dTransposed?: boolean;
  conv1dBias?: Float32Array | null;
  /** (nHeads,) */
  dtBias: Float32Array;
  /** (nHeads,) continuous decay log-parameter (A = -exp(aLog)). */
  aLog: Float32Array;
  /** (nHeads,) or (nHeads * headDim,) skip connection weight. */
  skipD: Float32Array;
  /** (dInner,) group RMSNorm weight. */
  normWeight: Float32Array;
  /** (dModel, dInner) row-major float32. */
  outProj: Float32Array;
  outProjBias?: Float32Array | null;
};

export type Mamba2ExtensionConfig = {
  dModel: number;
  nHeads: number;
  headDim: number;
  stateSize: number;
  nGroups?: number;
  convKernel?: number;
  rmsNormEps?: number;
  normBeforeGate?: boolean;
  dtLimit?: readonly [number, number] | null;
  /** Per-Mamba2-layer weights indexed by layer place (0..count-1). */
  layers: Mamba2LayerWeights[];
};

export type LightningAttnLayerWeights = {
  /** (nHeads * headDim, dim) row-major float32. */
  wq?: Float32Array | null;
  /** (kvHeads * headDim, dim) row-major float32. */
  wk?: Float32Array | null;
  /** (kvHeads * headDim, dim) row-major float32. */
  wv?: Float32Array | null;
  /** (dim, nHeads * headDim) row-major float32. */
  wo?: Float32Array | null;
  bq?: Float32Array | null;
  bk?: Float32Array | null;
  bv?: Float32Array | null;
  bo?: Float32Array | null;
  /** Optional per-head slopes (nHeads,); overrides geometric schedule when provided. */
  slopes?: Float32Array | null;
  /** Optional global layer index for (1 - layerIdx / numLayers) slope scaling. */
  layerIdx?: number;
};

export type LightningAttnExtensionConfig = {
  nHeads?: number;
  kvHeads?: number;
  headDim?: number;
  /** Total model layers for (1 - layerIdx / numLayers) slope scaling. */
  numLayers?: number;
  /** Attention output scale; defaults to 1 / sqrt(headDim). */
  scale?: number;
  /** Optional shared per-head slopes (nHeads,). */
  slopes?: Float32Array | null;
  /** Optional per-layer weights indexed by layer place (0..count-1). */
  layers?: LightningAttnLayerWeights[];
};

export type CrossAttentionLayerWeights = {
  /** (nHeads * headDim, dim) row-major float32. */
  wq?: Float32Array | null;
  /** (kvHeads * headDim, encDim) row-major float32. */
  wk?: Float32Array | null;
  /** (kvHeads * headDim, encDim) row-major float32. */
  wv?: Float32Array | null;
  /** (dim, nHeads * headDim) row-major float32. */
  wo?: Float32Array | null;
  bq?: Float32Array | null;
  bk?: Float32Array | null;
  bv?: Float32Array | null;
  bo?: Float32Array | null;
  /** Optional precomputed encoder keys (encLen * kvHeads * headDim). */
  encK?: Float32Array | null;
  /** Optional precomputed encoder values (encLen * kvHeads * headDim). */
  encV?: Float32Array | null;
};

export type CrossAttentionExtensionConfig = {
  nHeads?: number;
  kvHeads?: number;
  headDim?: number;
  /** Encoder hidden dimension (defaults to dim). */
  encDim?: number;
  /** Number of valid encoder tokens. */
  encLen: number;
  /** Optional encoder hidden states (encLen * encDim) projected via wk/wv on first step and cached. */
  encoderHidden?: Float32Array | null;
  /** Attention score scale; defaults to 1 / sqrt(headDim) (use 1.0 for T5). */
  scale?: number;
  /** Per-layer weights / precomputed encoder KV indexed by layer place (0..count-1). */
  layers?: CrossAttentionLayerWeights[];
};

export type ForwardExtensions = {
  ngramPle?: NgramPleReader | null;
  expertCache?: ExpertCacheHandle | null;
  expertCacheFactory?: ((room: Room) => ExpertCacheHandle) | null;
  sparseAttn?: SparseAttnHook | null;
  gatedResidual?: GatedResidualWeights | null;
  ergo?: ErgoWeights | null;
  classic?: ClassicOpsConfig | null;
  mamba2?: Mamba2ExtensionConfig | null;
  lightningAttn?: LightningAttnExtensionConfig | null;
  crossAttention?: CrossAttentionExtensionConfig | null;
};

export const STACKED_VECTORS = ["q_norm", "k_norm", "q_norm_wide", "k_norm_wide"] as const;
export type StackedVectorName = (typeof STACKED_VECTORS)[number];

// ---- (T368.4, the types)
// The kernels of one build as modules (forward.ts's compileKernels()): relaxed: null where the browser has no relaxed
// SIMD; wide: the build for a 64-bit memory; blocks (T363.5): the same build of the kernels of llama.cpp's blocks
// (blockkernel_*.wasm), which an engine has only for a model with such rows (forward.ts's blockKernels())
export type Compiled = {
  plain: WebAssembly.Module;
  relaxed: WebAssembly.Module | null;
  wide?: boolean;
  blocks?: Blocks | null;
};
export type Blocks = { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null };
// what createForward() is made with for the tests alone, to hold every form of a kernel to the others: signed, whether
// the tile of the signed dot product is taken (left out: where the engine's relaxed SIMD multiplies so, signed_dots);
// pairs (T686), whether the ternary matrices take the kernels with the sums in int16 (left out: where they time faster
// on x86, pairs.ts)
export type Trying = { signed?: boolean; pairs?: boolean };
// What an engine is made of (the comments above createForward() say each)
export type Made = {
  memory: WebAssembly.Memory;
  base: number;
  size: number;
  kernels: Compiled;
  plan: Plan;
  spawn?: Spawn | null;
  gpu?: () => GpuWorker;
  gpuRoom?: number;
  deviceMemory?: number;
  maxBufferSize?: number;
  gpuRemembered?: Remembered;
  gpuForce?: Force;
  halfKeys?: boolean;
  direct?: Direct;
  rows?: Rows;
  oneThread?: boolean;
  wrap?: (exports: Kernels) => Kernels;
  stalledMs?: number;
  clock?: () => number;
  kinds?: Kinds;
  trying?: Trying;
  extensions?: ForwardExtensions;
};

// T120: no phase comes near this without progress (the longest token measured, Qwen2.5 7B's on CI, took 286 ms in
// all): a count that has not moved for so long means a software thread the browser stopped in the middle of its chunk
export const STALLED_MS = 10000;

export function isStackedVectorName(name: string): name is StackedVectorName {
  return STACKED_VECTORS.some((candidate) => candidate === name);
}

function assertFiniteFloat32Array(arr: Float32Array, label: string, requireNonEmpty: boolean): void {
  if (!(arr instanceof Float32Array)) {
    throw new Error(`${label} must be a Float32Array`);
  }
  if (requireNonEmpty && arr.length === 0) {
    throw new Error(`${label} must be non-empty`);
  }
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) {
      throw new Error(`${label}[${i}] must be finite, got ${arr[i]}`);
    }
  }
}

function assertOptionalLayerCount(layers: number | undefined): void {
  if (layers !== undefined && (!Number.isSafeInteger(layers) || layers < 0)) {
    throw new Error(`layers must be a non-negative safe integer, got ${layers}`);
  }
}

export function validateGatedResidualWeights(weights: GatedResidualWeights, layers?: number): void {
  assertOptionalLayerCount(layers);
  const fields: readonly [string, Float32Array[]][] = [
    ["wDown", weights.wDown],
    ["wRead", weights.wRead],
    ["wWrite", weights.wWrite],
    ["wMix", weights.wMix],
  ];
  const expectedLength = layers ?? weights.wDown.length;
  for (const [name, list] of fields) {
    if (!Array.isArray(list)) {
      throw new Error(`gatedResidual.${name} must be an array`);
    }
    if (list.length !== expectedLength) {
      throw new Error(`gatedResidual.${name} length (${list.length}) does not match expected ${expectedLength}`);
    }
    for (let i = 0; i < list.length; i++) {
      assertFiniteFloat32Array(list[i], `gatedResidual.${name}[${i}]`, true);
    }
  }
}

export function validateErgoWeights(weights: ErgoWeights, layers?: number): void {
  assertOptionalLayerCount(layers);
  const optionalFields: readonly [string, (Float32Array | null)[] | undefined][] = [
    ["routerBias", weights.routerBias],
    ["expertNorms", weights.expertNorms],
    ["residualNorms", weights.residualNorms],
    ["residualGates", weights.residualGates],
  ];
  for (const [name, list] of optionalFields) {
    if (list === undefined) continue;
    if (!Array.isArray(list)) {
      throw new Error(`ergo.${name} must be an array`);
    }
    if (layers !== undefined && list.length !== layers) {
      throw new Error(`ergo.${name} length (${list.length}) does not match expected ${layers}`);
    }
    for (let i = 0; i < list.length; i++) {
      const entry = list[i];
      if (entry !== null) {
        assertFiniteFloat32Array(entry, `ergo.${name}[${i}]`, true);
      }
    }
  }
}

export function validateForwardExtensions(extensions: ForwardExtensions | undefined, layers?: number): void {
  assertOptionalLayerCount(layers);
  if (!extensions) return;
  if (extensions.gatedResidual) {
    validateGatedResidualWeights(extensions.gatedResidual, layers);
  }
  if (extensions.ergo) {
    validateErgoWeights(extensions.ergo, layers);
  }
  if (extensions.sparseAttn) {
    if (typeof extensions.sparseAttn.qIndex !== "function" || typeof extensions.sparseAttn.kIndex !== "function") {
      throw new Error("extensions.sparseAttn must provide qIndex and kIndex functions");
    }
  }
  if (extensions.expertCacheFactory !== undefined && extensions.expertCacheFactory !== null) {
    if (typeof extensions.expertCacheFactory !== "function") {
      throw new Error("extensions.expertCacheFactory must be a function");
    }
  }
}

export function resolveStalledMs(stalledMs?: number): number {
  if (stalledMs === undefined) return STALLED_MS;
  if (!Number.isFinite(stalledMs) || stalledMs <= 0) {
    throw new Error(`stalledMs must be a finite positive number, got ${stalledMs}`);
  }
  return stalledMs;
}

export type MadeBounds = Pick<
  Made,
  "memory" | "base" | "size" | "gpuRoom" | "deviceMemory" | "maxBufferSize" | "stalledMs" | "extensions"
>;

export function validateMadeBounds(config: MadeBounds, layers?: number): void {
  if (!Number.isSafeInteger(config.base) || config.base < 0) {
    throw new Error(`base must be a non-negative safe integer, got ${config.base}`);
  }
  if (!Number.isSafeInteger(config.size) || config.size < 0) {
    throw new Error(`size must be a non-negative safe integer, got ${config.size}`);
  }
  if (config.base + config.size > config.memory.buffer.byteLength) {
    throw new Error(
      `memory span [${config.base}, ${config.base + config.size}) exceeds buffer length ${config.memory.buffer.byteLength}`,
    );
  }
  if (config.gpuRoom !== undefined && (!Number.isFinite(config.gpuRoom) || config.gpuRoom < 0)) {
    throw new Error(`gpuRoom must be a finite non-negative number, got ${config.gpuRoom}`);
  }
  if (config.deviceMemory !== undefined && (!Number.isFinite(config.deviceMemory) || config.deviceMemory <= 0)) {
    throw new Error(`deviceMemory must be a finite positive number, got ${config.deviceMemory}`);
  }
  if (config.maxBufferSize !== undefined && (!Number.isFinite(config.maxBufferSize) || config.maxBufferSize <= 0)) {
    throw new Error(`maxBufferSize must be a finite positive number, got ${config.maxBufferSize}`);
  }
  resolveStalledMs(config.stalledMs);
  validateForwardExtensions(config.extensions, layers);
}

/** spawn (stage 2, a shared memory only): starts one helper thread with { memory, plain, relaxed } and resolves once
 * it is ready; the result has terminate(). Without it, or on a memory that is not shared, everything runs here. */
/** gpu (T135; T148: wherever the worker has WebGPU): makes the GPU's worker (gpu.ts, not started: a Worker, or what
 * posts and listens as one). A prompt's blocks then go through the layers there where the model allows it and the GPU
 * is faster; see forwardMany. gpuRoom (T148): the bytes this device can give the GPU's copy of the layers (the
 * worker's reckoning from navigator.deviceMemory, 4 GB where the browser does not say; none handed in: no limit).
 * gpuRemembered: what the page kept of the GPU's shaders on an earlier visit ({ key, matrices, attention, tokens,
 * tokenAttention }: gpu/forms.ts, tokenforms.ts, tokenattention.ts). */
/** wrap (tests/bench/profile.ts only): gets the kernels' exports and returns what to call instead, to time the forward
 * pass with some kernels replaced by functions that do nothing. */
/** stalledMs (tests only): how long a phase may make no progress before its software threads are given up (T120) */
/** clock (tests only, T199): the time the engine reads, in ms (a made-up one slows a block of its choice): the threads'
 * search, and (T455) the GPU's side, its blocks and steps and the CPU's steps timed against them */
/** halfKeys (T160): keysInHalf's answer for this model on the memory it got (T130: a shared one refused, the
 * worker asks again for the plain one). Left out (the tests, the benchmark's own model): float16 on a shared memory
 * where every head has keys of its own, which keysInHalf answers for every model that fits a 32-bit memory with
 * float32 keys and values. */
/** gpuForce (tests only, T147): { matrices, attention }, the names of the GPU's shaders to take (shaders/prompt.ts's
 * promptForms, gpu/forms.ts's chooseAttention()), without timing the others. T148: fallback, a fallback adapter taken as a GPU
 * (SwiftShader and lavapipe: the only WebGPU of CI and the development machine); always, every block the GPU can take
 * goes there, whatever the CPU's time (a fallback adapter is far slower than the CPU); quick (the page's tests), the
 * first right shader of the matrices untimed, and no block timed (SwiftShader timing Llama 3.2 1B's took more than
 * gpu/device.ts's STEP_MS in CI, T147); pieceBytes (T155), the most bytes of a piece of a matrix on the GPU, so that a small
 * model goes in pieces as a matrix past a buffer of the device does */
/** kinds (tests only, T375.3): the table of the kinds of layers there is a step for (forward/kinds.ts's LAYER_KINDS):
 * a test hands in one with a kind of its own */
/** trying (tests only, T363.5): the forms of a kernel to take whatever the engine would choose (Trying) */
/** rows (T329.2): what reads a token's row of a table every layer has an input of (a Gemma 4's embedding of every
 * layer: perlayer.ts's Rows), at once. Left out, the row is copied from the checkpoint in this memory; the worker hands
 * in one that reads it from the kept checkpoint where the memory holds no table (T329.2.2) */
/** oneThread (T371): the page asked for one thread (?threads=1), which is why an isolated page's memory is not shared:
 * the GPU's side says so, not that the page is not isolated */
/** direct (T156, external()): the layers' matrices (T210: and the tables) are on the GPU alone: nothing runs on the CPU,
 * every block and step goes to the GPU (as gpuForce.always), and one the GPU cannot take throws (the worker loads the
 * model again on the CPU). T210: no cache of keys and values here either; the GPU embeds a prompt's tokens itself */
