// What every part of the model's GPU worker stands on: what the parts share (the model's record, whether a stop was
// asked, a device lost), the time a step may take, the device and why there is none, the worker's end, and buffers:
// made, written from the shared memory, read back, bound and dispatched.
// (T352: a module of the model's GPU worker, gpu.ts, which a bundler links it into: T367.3)
// (T367.5: the WGSL is no module handed round any more. Every module of this worker takes the names it uses from the
// shaders' parts, src/runtime/shaders/<part>.ts, as it takes its neighbours': linked into the worker's file, with
// nothing to fetch after it and nothing of /benchmark/'s own shaders in it. The device's key is key.ts's, the same
// text the model's worker reads its key from: tests/checks/dist-check.ts holds the two built files to one key.)
// (T379.1: the shaders themselves, the texts and their makers, are taken from one catalogue, shaders/engine.ts's
// ENGINE, which is what the key hashes: a module compiles ENGINE.<name> and imports no shader of a part;
// what is no WGSL, as halves.ts's readers and a part's maker of a uniform's bytes (T642.6), it takes from the part)
import { halvesOf, floatOfHalf } from "../shaders/halves.ts";
import { normParams } from "../shaders/steps.ts";
import { deviceKey, deviceFeatures } from "../shaders/key.ts";
import { Failure, kindOf, errorMessage } from "../failure.ts";
import { REASONS } from "../forward/reasons.ts";
import { PACKINGS, packingsOf, isBlock, asTernary, spreadBits } from "./packings.ts";
import { layoutCacheFor, compilePipelinesParallel, withGpuErrorScope, attachUncapturedErrorLogger, stagingPoolFor, bindGroupCacheFor } from "./pipeline-cache.ts";
import { registerStoppingReader } from "./timing.ts";
import type { PipelineCompileStats, GpuBufferPoolStats } from "./pipeline-cache.ts";
import type { GatedResidual, Moe, NgramPle, SparseAttn } from "../contracts/form.ts";
import type { FromGpu, GpuPacking, Matrices, Matrix, Opened, Remembered, Started, Tables, Tokens as TokensPlan, Tried, Vectors } from "../contracts/gpu/protocol.ts";
import type { LayerKind, TensorName } from "../contracts/plan.ts";
import type { SparseAttnGpuThresholds } from "../forward/sparse-attn.ts";
import type { FlashShape, FlashVecShape } from "../shaders/attention.ts";
import type { BlockPacking } from "../shaders/common.ts";
import type { Features } from "../shaders/key.ts";
import type { Own, PromptForm } from "../shaders/prompt.ts";
import type { ExtensionChunkName, ShaderFamily } from "./lazy-extensions.ts";
import type { Up } from "./packings.ts";

// T368.6: the types of what the parts of this worker hand one another. They say the shapes as they are (the record's
// own notes are below, at model).
//
// What the adapter said of itself, where it says anything (adapter.info is missing in an older browser, which said
// whether it is a fallback on the adapter itself)
type Info = Partial<Pick<GPUAdapterInfo, "vendor" | "architecture" | "device" | "description" | "isFallbackAdapter" | "subgroupMinSize" | "subgroupMaxSize">>;
type Adapter = GPUAdapter & { isFallbackAdapter?: boolean };
// the plan a model on the GPU alone is opened with (start.ts's open(): its layers are joined for a token always)
type Opening = Opened & { tokens: true };
// The record of the model on the GPU, as its readers hold it: what openDevice() puts in it, and the six records of
// the other modules. plan is start()'s: a model on the GPU alone is opened with another (Opening) before its
// checkpoint comes, of which only what the two plans share is read (matrices, layers, force, remembered, whether
// there are tokens; the tables through weights.ts's tablesOf()) until handed() puts start()'s in, with the memory
// (null till then; T626: what runs then takes the record as Open, below, whose type holds it to that). weights, block and forms are set by their owners before another module reads them, in start()'s
// order; tokens, tokenAttention and tokenForm are set as a token's are chosen (T466), with the form null (or the
// records unset, T467) where no form of them is right here (the two that may meet it ask for the form: requests.ts's generate(), tokenforms.ts's
// tokensSaid()). T479: the type says those three may be missing, and their readers take them once at their heads with `!`,
// after the form's check where there is one
type Base = {
  device: GPUDevice;
  plan: Started;
  memory: WebAssembly.Memory;
  owned: GPUBuffer[];
  held: GPUBuffer[] | null;
  limit: number;
  info: Info;
  fallback: boolean;
  remembered: Remembered | null;
  adapter: Adapter;
  key: string;
  // T547.2.3: the shaders the model has of its own (ternary's, or Q4_K's beside int8), which its key holds
  // (T642.3: "ternary" is a ternary model's, or a binary one's, which goes up as ternary codes: there is no other field
  // that says it)
  own: Own;
  // T642.3: what the device and the browser's WGSL have, taken once here for the parts to read (T642.16: shaders/key.ts's
  // deviceFeatures, which the key reads too): half (shader-f16), shuffles (the device's subgroups: the prompt's tiles),
  // subgroups (the device's and WGSL's subgroup_id: the attention and a token's matrices), packed (WGSL's DP4A)
  features: Features;
  // T642.4: the clock the timings that choose a form read (timing.ts, for forms.ts, tokenattention.ts, block.ts, tokenforms.ts):
  // performance.now, but where a check hands openDevice() another (createForward()'s clock is the CPU's, the same way)
  now: () => number;
};
type Model = Base & { weights: Weights; block: Block; forms: Forms; tokens?: TokenBuffers; tokenAttention?: TokenAttentionChosen; tokenForm?: TokenChoice };
// T626: the record of a model, or of one on the GPU alone as it opens, before handed() puts start()'s plan and the
// memory in (its memory null till then says which): what runs then (start.ts's open(), and routed() as the checkpoint's
// bytes come) takes this, and reads only what the two plans share where it is not told which
type Open = Model | (Omit<Model, "plan" | "memory"> & { plan: Opening; memory: null });
// (the record as openDevice() makes it: its literal is held to this, then taken as the Model it becomes)
type Made = Omit<Base, "plan" | "memory"> & { plan: Started | Opening; memory: null };
function isModelRecord(record: Made | Model): record is Model {
  return Boolean(record.device && record.plan && Array.isArray(record.owned));
}
function createModelRecord(_target: null, record: Made): Model {
  const candidate: Made | Model = record;
  if (!isModelRecord(candidate)) throw new Error("Invalid GPU model record");
  return candidate;
}
// a buffer, or a part of one ({ buffer, offset, size }), as bind() takes either (the whole one has no .buffer to ask)
type Whole = GPUBuffer & { buffer?: undefined; offset?: undefined };
type Bound = Whole | GPUBufferBinding;
// a dispatch: [pipeline, bind group, x, y]
type Pass = [GPUComputePipeline, GPUBindGroup, number, number];

// ---- Consolidated GPU worker record & kind types (defined in device.ts to keep src/runtime/gpu/ acyclic)
export type Product = { rows: number; group: GPUBindGroup; pipeline: GPUComputePipeline }[];
export type Quantizing = { pipeline: GPUComputePipeline; group: GPUBindGroup; x: number };
export type Added = { group: GPUBindGroup; x: number };
export type Binding = {
  l: number; place: number;
  product(name: string, from: GPUBuffer, to: GPUBuffer, add?: boolean, at?: number): Product;
  out(name: string, from: GPUBuffer, at?: number): Product;
  added(to: GPUBuffer, name: keyof Vectors): Added | undefined;
};
export type Running = {
  pass: GPUComputePassEncoder; count: number; last: boolean;
  multiplied(pieces: Product): void; quantized(input: Quantizing): void; biased(bias: Added | undefined): void; ffnNorm(): void;
};
export type BlockStep = (running: Running) => boolean;
export type State = { buffer: GPUBuffer; bytes: number };
export type TokenRole = "qkv" | "add" | "glu" | "write" | "mix" | "classifier";
export type Entry = [number, Bound];
export type Held = [Bound, Bound | null, GpuPacking?];
export type Feed = { norm: Pass[]; quantize: Pass[]; input: Entry[] };
export type Stepping = {
  l: number; place: number;
  matrix(role: TokenRole, weights: Held, input: Entry[], params: GPUBuffer, count: number, output: Entry[]): Pass;
  plain(x: GPUBuffer, params: GPUBuffer, n: number): Omit<Feed, "norm">;
  joining(post: GPUBuffer | undefined, weights: Held, input: Entry[], params: GPUBuffer): Pass[];
  normed: Feed; ffnNorm: Pass[]; biased(to: GPUBuffer, name: "bo", l: number): Pass[]; positions: number;
  bindAt(pipeline: GPUComputePipeline, entries: Entry[]): GPUBindGroup;
};
export type Making = {
  params(rows: number, n: number, second?: number, normAt?: number, turned?: number, head?: number, kvHeads?: number): GPUBuffer;
  norm(at: number, size?: number, first?: number): GPUBuffer;
  layers: number[];
};
export type Steps = { step(stepping: Stepping): Pass[] };
export type Checking = {
  x0: Float64Array; xn: Float64Array; pos: number; line: number;
  row0: [Float64Array, Float64Array]; got: [Float64Array, Float64Array]; held(x: Float64Array, got: ArrayLike<number>): Float64Array;
  matmul(name: string, x: ArrayLike<number>): Float64Array;
  vectorOf(name: keyof Vectors): Float64Array | undefined;
  plus(x: Float64Array, name: keyof Vectors): Float64Array;
  rms(x: Float64Array, weights: Float64Array): Float64Array;
  behind(x: Float64Array, name: keyof Vectors): Float64Array;
  largest(xs: ArrayLike<number> & { reduce(step: (sum: number, value: number) => number, from: number): number }): number;
  off(got: ArrayLike<number>, want: Float64Array): number;
};
export type First = {
  copies(encoder: GPUCommandEncoder): void;
  then(checking: Checking): Promise<{ o: Float64Array; k?: Float64Array; v?: Float64Array; wrong: string | null }>;
};
export type KindBlock = {
  states: State[];
  layer(binding: Binding): BlockStep;
  tokens(making: Making): Promise<Steps>;
  first(owned: GPUBuffer[]): First;
};
export type GpuKind = {
  cached?: boolean;
  widest?(plan: Started): number;
  matrices(plan: Pick<Started, "matrices">): Partial<Record<"qkv" | "mix" | "write" | "join", TensorName[]>>;
  block(m: Model): Promise<KindBlock>;
};

export type Widen = { into(values: Bound, address: number, groups: number): void; done(): void };
export type Way = Up | "halves";
export type Route = [number, number, GPUBuffer, number, Way];
export type Piece = { first: number; rows: number; layers: [Bound, Bound | null, GpuPacking][] };
export type MatrixOn = { rows: number; n: number; packing: Matrix["packing"]; packings?: GpuPacking[]; pieces: Piece[] };
export type Home = { joined: string; at: [number, number] };
export type Together = { homes: Partial<Record<TensorName, Home>>; sizes: { [joined: string]: [number, number] }; vAt: number; kAt: number; up: boolean };
export type GpuVectors = { [name in keyof Vectors]: GPUBuffer };
export type Joined = { [joined: string]: [GPUBuffer, GPUBuffer | null, GpuPacking] };
export type TablePiece = { first: number; rows: number; values: GPUBuffer; scales: GPUBuffer | null };
export type Weights = {
  matrices: Partial<Record<TensorName, MatrixOn>>;
  together: Together | null;
  unjoined: string | null;
  joined: Joined[];
  widen: Widen | null;
  routes: Route[] | null;
  partial: Map<GPUBuffer, Map<number, { bytes: Uint8Array<ArrayBuffer>; there: number }>> | null;
  vectors: GpuVectors | null;
  tables: { classifier: TablePiece[]; embedding: TablePiece[] } | null;
  finalNorm: GPUBuffer | null;
  finalBias: GPUBuffer | null;
  positions: GPUBuffer | null;
  angleTable: GPUBuffer | null;
  localAngleTable: GPUBuffer | null;
  signs: Record<number, GPUBuffer> | null;
};

export type Kept = {
  capacity: number;
  owned: GPUBuffer[];
  keys: GPUBuffer[];
  values: GPUBuffer[];
  rope: GPUBindGroup[];
  attention: GPUBindGroup[];
};
export type PerLayerStep = {
  gate: Product;
  activation: GPUBindGroup;
  projection: Product;
  post: GPUBindGroup;
};
export type MoeGpuState = {
  moe: Moe;
  dim: number;
  batch: number;
  routerPipe: GPUComputePipeline;
  ergoRouter: boolean;
  groupRouterPipe?: GPUComputePipeline;
  emptyBias: GPUBuffer | null;
  gateUpPipe: GPUComputePipeline;
  downAccumPipe: GPUComputePipeline;
  sharedGateUpPipe?: GPUComputePipeline;
  sharedDownAccumPipe?: GPUComputePipeline;
  topkIdx: GPUBuffer;
  topkWeight: GPUBuffer;
  expertHidden: GPUBuffer;
  moeOut: GPUBuffer;
  sharedHidden?: GPUBuffer;
};
export type Layer = {
  step: BlockStep;
  attentionNorm: GPUBindGroup;
  attentionPost: GPUBindGroup | null;
  ffnNorm: GPUBindGroup;
  cpuFfn: boolean;
  gate: Product | null;
  gateBias: Added | undefined;
  up: Product | null;
  down: Product | null;
  downBias: Added | undefined;
  ffnPost: GPUBindGroup | null;
  perLayer: PerLayerStep | null;
  moe?: MoeGpuState;
  scale: GPUBindGroup | null;
};
export type BatchLogitsState = {
  maxBatch: number;
  dim: number;
  vocab: number;
  hiddenOut: GPUBuffer;
  classifierW: GPUBuffer;
  logitsOut: GPUBuffer;
  logitsReadback: GPUBuffer;
  paramsBuf: GPUBuffer;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
};
export type Mxfp4GpuState = {
  matvecPipe: GPUComputePipeline;
  matmulPipe: GPUComputePipeline;
  interleavedPipe: GPUComputePipeline;
};
export type ExtendedShadersGpuState = {
  depthwiseCausalConv1d?: GPUComputePipeline;
  wkv7Step?: GPUComputePipeline;
  bitnetTernaryDequantDot?: GPUComputePipeline;
  mlaCompressedKvProj?: GPUComputePipeline;
  moeSigmoidGroupTopk?: GPUComputePipeline;
  bidirectionalAttnMask?: GPUComputePipeline;
  vitPatchEmbedProj?: GPUComputePipeline;
};
export type Mlx4GpuState = {
  matvecPipe: GPUComputePipeline;
  group: number;
};
export type MlaAttnGpuState = {
  attnPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
  subgroups: boolean;
};
export type Llama4AttnGpuState = {
  attnPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
};
export type Mamba2GpuState = {
  stepPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
};
export type SparseAttnGpuState = {
  spec: SparseAttn;
  blockIndexerPipe: GPUComputePipeline;
  sparseAttnPipe: GPUComputePipeline;
  indexerProjectPipe?: GPUComputePipeline;
  indexerParamsBuf?: GPUBuffer;
  qIndexBuf?: GPUBuffer;
  kCacheBuf?: GPUBuffer;
  blockScores: GPUBuffer;
  selectedBlocks: GPUBuffer;
  idxParamsBuf: GPUBuffer;
  attnParamsBuf: GPUBuffer;
  maxBlocks: number;
};
export type GatedResidualGpuState = {
  spec: GatedResidual;
  mixPipe: GPUComputePipeline;
  streamsOut: GPUBuffer;
  hcMixPipe?: GPUComputePipeline;
  hcCombinePipe?: GPUComputePipeline;
  hcMixedOut?: GPUBuffer;
  hcInjectOut?: GPUBuffer;
};
export type NgramPleGpuState = {
  spec: NgramPle;
  stepPipe: GPUComputePipeline;
  convState: GPUBuffer;
  outBuf: GPUBuffer;
  paramsBuf: GPUBuffer;
  pleDim: number;
  vDim: number;
  embedDim: number;
  convKernel: number;
};
export type ErgoResidualGpuState = {
  residualPipe: GPUComputePipeline;
};
export type KvQ8AttnGpuState = {
  attnPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
};
export type KvQ4AttnGpuState = {
  attnPipe: GPUComputePipeline;
  quantizePipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
  quantizeParamsBuf: GPUBuffer;
};
export type GpuExtensionBindings = {
  sparseAttn?: {
    qIndexBuf: Bound;
    kBlocksBuf: Bound;
    selectedBuf?: Bound;
    indexerWeights?: {
      xbBuf: Bound;
      qProjBuf: Bound;
      kProjBuf: Bound;
      qkNormBuf: Bound;
      hasQNorm?: boolean;
      hasKNorm?: boolean;
    };
    autoRoute?: boolean;
    measuredGpuToCpuRatio?: number | null;
    forceBackend?: "cpu" | "gpu";
    thresholds?: Partial<SparseAttnGpuThresholds>;
  };
  gatedResidual?: { streamsIn: Bound; betaBuf: Bound; mixBuf: Bound; streamsOut?: GPUBuffer };
  hyperConnections?: {
    streamsBuf: Bound;
    hcNormBuf: Bound;
    hcDownInjectBuf: Bound;
    hcUpBuf: Bound;
    hasInject?: boolean;
    mixedOutBuf?: GPUBuffer;
    injectOutBuf?: GPUBuffer;
    streamsOutBuf?: GPUBuffer;
  };
  ngramPle?: {
    pleEmbBuf: Bound;
    pleKvBuf: Bound;
    pleConv1dBuf: Bound;
    pleNormsBuf: Bound;
    convStateBuf?: GPUBuffer;
    outBuf?: GPUBuffer;
  };
  mamba2?: {
    bBuf: Bound;
    cBuf: Bound;
    dtBuf: Bound;
    aLogBuf: Bound;
    skipDBuf: Bound;
    stateBuf: GPUBuffer;
    nHeads: number;
    headDim: number;
    stateDim: number;
    nGroups?: number;
  };
  rwkv7?: {
    stateBuf: GPUBuffer;
    wBuf: Bound;
    kkBuf: Bound;
    aBuf: Bound;
    vBuf: Bound;
    kTildeBuf: Bound;
    rBuf: Bound;
    nHeads: number;
    headDim: number;
  };
  ergoResidual?: { normOutBuf: Bound; gateBuf: Bound; useSigmoid?: boolean };
  mxfp4?: { blocksBuf: Bound; scalesBuf: Bound; rows: number; cols: number; addResidual?: boolean };
  mxfp4Interleaved?: { rawBuf: Bound; rows: number; cols: number; expert?: number; baseByteOffset?: number; addResidual?: boolean };
  mlx4?: { wBuf: Bound; scalesBuf: Bound; biasesBuf: Bound; rows: number; cols: number };
  kvQ8Attn?: { kQuantsBuf: Bound; kScalesBuf: Bound; vQuantsBuf: Bound; vScalesBuf: Bound };
  kvQ4Attn?: {
    kQuantsBuf: Bound;
    kScalesBuf: Bound;
    vQuantsBuf: Bound;
    vScalesBuf: Bound;
    kSrcBuf?: Bound;
    vSrcBuf?: Bound;
  };
  mlaAttn?: {
    qAbsBuf: Bound;
    qRopeBuf: Bound;
    kvCacheBuf: Bound;
    latentOutBuf: GPUBuffer;
    nHeads: number;
    kvLoraRank: number;
    qkRopeHeadDim: number;
    qkHeadDim: number;
  };
  llama4Attn?: {
    kCacheBuf: Bound;
    vCacheBuf: Bound;
    chunkSize: number;
    isNope: boolean;
    floorScale?: number;
    attnScale?: number;
  };
};
export type LazyExtensionFallback = {
  readonly chunk: ExtensionChunkName;
  readonly reason: string;
  readonly userMessage: string;
  readonly fallback: "cpu";
};
export type GpuExtensionsState = {
  families?: ShaderFamily[];
  sparseAttn?: SparseAttnGpuState;
  gatedResidual?: GatedResidualGpuState;
  ergoResidual?: ErgoResidualGpuState;
  mxfp4?: Mxfp4GpuState;
  mlx4?: Mlx4GpuState;
  kvQ8Attn?: KvQ8AttnGpuState;
  kvQ4Attn?: KvQ4AttnGpuState;
  mlaAttn?: MlaAttnGpuState;
  llama4Attn?: Llama4AttnGpuState;
  ngramPle?: NgramPleGpuState;
  mamba2?: Mamba2GpuState;
  extended?: ExtendedShadersGpuState;
  lazyFallbacks?: readonly LazyExtensionFallback[];
  bindings?: GpuExtensionBindings;
};
export type Timed = [TensorName, GPUBuffer, GPUBuffer | null, boolean?, Quantizing?];
export type Block = {
  norm: GPUComputePipeline;
  headNorm: GPUComputePipeline;
  add: GPUComputePipeline;
  rope: GPUComputePipeline;
  activation: GPUComputePipeline;
  quantize: GPUComputePipeline;
  normAdd: GPUComputePipeline | null;
  x: GPUBuffer;
  xb: GPUBuffer;
  q: GPUBuffer;
  k: GPUBuffer;
  v: GPUBuffer;
  gate: GPUBuffer;
  up: GPUBuffer | null;
  ffnInput: GPUBuffer;
  xq: GPUBuffer;
  xs: GPUBuffer;
  angles: GPUBuffer;
  anglesLocal: GPUBuffer | null;
  step: GPUBuffer;
  readback: GPUBuffer;
  rows: Float32Array<ArrayBuffer>;
  turns: Float32Array<ArrayBuffer>;
  turnsLocal: Float32Array<ArrayBuffer> | null;
  angleHeads: [number, number];
  ropeOf(l: number): GPUBuffer;
  activationGroup: GPUBindGroup;
  quantizeXb: Quantizing;
  quantizeHeads: Record<number, Quantizing>;
  quantizeFfn: Quantizing;
  quantizeGate: Quantizing;
  quantizing(from: GPUBuffer, n: number): Quantizing;
  rotate: { quantize: GPUComputePipeline; unrotate: GPUComputePipeline } | null;
  ones: GPUBuffer | null;
  perLayer: { rows: GPUBuffer; projected: GPUBuffer; inputs: GPUBuffer; gate: GPUBuffer; stride: number; quantizeStream: Quantizing; quantizeGate: Quantizing;
    pipeline: GPUComputePipeline; group: GPUBindGroup; project: Product | null } | null;
  scale: GPUComputePipeline | null;
  unrotateRows: Quantizing | null;
  embedRows: GPUComputePipeline | null;
  ids: GPUBuffer | null;
  embedGroups: GPUBindGroup[] | null;
  positionsBias: Added | undefined;
  layers: Layer[] | null;
  cache: Kept | null;
  kinds: Partial<Record<LayerKind, KindBlock>>;
  states: State[];
  stateBytes: number;
  products: Timed[];
  moe?: MoeGpuState;
  extensions?: GpuExtensionsState;
  batchLogits?: BatchLogitsState;
};

export type Attention = { name: string; pipeline: GPUComputePipeline; shape: FlashShape; pipelines: Record<number, GPUComputePipeline> };
export type Tiled = PromptForm & { pipeline: GPUComputePipeline; blockPipelines: Partial<Record<BlockPacking, GPUComputePipeline>>; remembered?: boolean };
export type Forms = { attention: Attention; form: Tiled | null; tried: Tried[] };

export type Candidate = { name: string; dp4a: boolean; subgroups: boolean; normApart?: boolean };
export type TokenForm = Candidate & { pipes: { [key: string]: GPUComputePipeline }; steps?: { cache: Kept | null; lists: Map<string, Pass[]> } };
export type Uniforms = {
  embed: GPUBuffer[];
  down: Record<number, GPUBuffer>;
  gateUp: GPUBuffer[];
  norm: GPUBuffer[];
  final: GPUBuffer;
  classifier: GPUBuffer[];
  quantizeGate: Record<number, GPUBuffer>;
  quantizeNormed: GPUBuffer;
  biases?: { [name: string]: GPUBuffer }[];
  positions?: GPUBuffer;
  take?: GPUBuffer;
  columns?: GPUBuffer[];
  hidden: Record<number, GPUBuffer>;
  softcap?: GPUBuffer;
  scales?: GPUBuffer[];
  rotate?: Record<number, GPUBuffer>;
};
export type PerLayerToken = { rows: GPUBuffer; projected: GPUBuffer; inputs: GPUBuffer; gate: GPUBuffer; width: number; stride: number;
  u: { project: GPUBuffer; gate: GPUBuffer; back: GPUBuffer; norm: GPUBuffer; quantize: GPUBuffer; size: GPUBuffer } };
export type TokenBuffers = {
  embed: GPUComputePipeline;
  sample: GPUComputePipeline;
  most: number;
  vocab: number;
  h: GPUBuffer;
  q: GPUBuffer;
  att: GPUBuffer;
  gate: GPUBuffer;
  up: GPUBuffer | null;
  logits: GPUBuffer;
  probs: GPUBuffer;
  order: GPUBuffer;
  state: GPUBuffer;
  chosen: GPUBuffer;
  randoms: GPUBuffer;
  step: GPUBuffer;
  settings: GPUBuffer;
  xq: GPUBuffer;
  xs: GPUBuffer;
  xb: GPUBuffer;
  readback: GPUBuffer;
  u: Uniforms;
  take: GPUComputePipeline | null;
  columns: GPUComputePipeline | null;
  picked: GPUBuffer | null;
  kinds: Partial<Record<LayerKind, Steps>>;
  softcap: GPUComputePipeline | null;
  perLayer: PerLayerToken | null;
};

export type Sized = { shape: FlashVecShape; pipeline?: GPUComputePipeline; reduce?: GPUComputePipeline };
export type Vec = { name: string; tiles?: undefined; shape: FlashVecShape; sizes: Record<number, Sized> };
export type Tiles = { name: string; tiles: true; shape?: undefined; pipeline: GPUComputePipeline; reduce?: undefined };
export type TokenAttention = Vec | Tiles;
export type TokenAttentionChosen = { attention: TokenAttention; attentions: Tried[]; parts: GPUBuffer | undefined; params: ((nwg: number, window: number, head: number, kvHeads?: number, sinkOffset?: number) => GPUBuffer) | undefined };
export type TokenChoice = { form: TokenForm | null; ms: number | undefined; forms: Tried[] | null };
// what is caught, as it is read: an Error's message, and within()'s late
// (T479: what a caught value says, as the worker tells it: its message, else the value itself)
const whyOf = (error: unknown) => errorMessage(error);

// GPUBufferUsage's values (the name itself is missing where there is no WebGPU)
const STORAGE = 0x80, COPY_DST = 0x8, COPY_SRC = 0x4, MAP_READ = 0x1, UNIFORM = 0x40, INDIRECT = 0x100;
// the bytes that go to the GPU through a copy of their own at a time (writeBuffer takes no view of a shared memory
// everywhere, and copies what it is given at once)
const CHUNK = 8 << 20;


// T232: the bytes of a row of a matrix or a table ({ n, packing }) on the GPU (T547.2.1: its packing's, packings.ts)
const rowBytes = ({ n, packing }: { n: number; packing: GpuPacking }) => PACKINGS[packing].row(n);
// (whether the model's weights are ternary: a ternary checkpoint's matrices are all ternary, llm's dtype, and no
// other model has a ternary one)
// (T547.3.1's review: a layer's of a stack whose layers are each of a packing of their own too)
// (T634.3: or binary, which goes up as ternary codes)
const ternaryPlan = (plan: { matrices: Matrices }) => Object.values(plan.matrices).some((matrix) => packingsOf(matrix).some(asTernary));
// T547.2.3: the shaders a model has of its own: ternary's, or (a matrix of llama.cpp's blocks among int8 ones) Q4_K's
// (T547.3.1: a layer's of a stack whose layers are each of a packing of their own too)
// (T547.3.6's review: and a table's, the classifier's or the embedding's, of a model whose matrices are no blocks)
const ownOf = (plan: { matrices: Matrices; tokens?: TokensPlan | null | true; tables?: Tables }): Own => {
  const tables = plan.tables ?? (plan.tokens === true ? null : plan.tokens);
  return ternaryPlan(plan) ? "ternary"
  : [...Object.values(plan.matrices), ...[tables?.classifier, tables?.embedding].filter((table) => table !== null && table !== undefined)]
    .some((matrix) => packingsOf(matrix).some(isBlock)) ? "blocks" : null;
};
// (T255's turnedAt(), how many values of a head RoPE turns in a layer, is a layer's shape's turned since T334.2: Started's shapes)
// T334.1: the heads of the layers RoPE turns by each table ([the first table's, the local one's]: a Gemma 4's wide ones by
// the first, its narrow by the local), which a position's angles of that table are as many as (a block's, block.ts; a
// token's table of every position, weights.ts). T334.2: here, where both read it
const angleHeadsOf = (plan: Pick<Started, "shapes" | "local" | "headSize">) =>
  ((headFor: (local: boolean) => number): [number, number] => [headFor(false), headFor(true)])((local) => plan.shapes.find((_, l) => plan.local.includes(l) === local)?.head ?? plan.headSize);
// T334.1: the size of the widest heads of the layers (a Gemma 4's wide ones'; the model's heads where they are all alike),
// which the buffers of a block's or a token's q, k and v and a position of the keys and values in the staging place are
// sized by (T334.2: here, where block.ts and tokens.ts read it)
const widestHead = (plan: Pick<Started, "headSize" | "shapes">) => Math.max(plan.headSize, ...plan.shapes.map(({ head }) => head));

// T378.4: what the parts of this worker read and this one alone sets (a static import is the live binding: the others
// take the names and read them, and say what happened where they have something to say: stopAsked(), handed(),
// held()). They were the fields of one object, common, that any part could set (T352)
//
// model is the record of what is on the GPU for the model. What openDevice() puts in it is this module's and is read
// by all: the device, the plan and the shared memory, the buffers that live as long as the model (owned), and what
// the adapter said of itself. The rest is six records, each made and set by one module and read by the others:
//   model.weights  weights.ts   the layers' matrices and vectors and a token's tables, as buffers
//   model.block    block.ts     the small steps' pipelines, a block's buffers and bind groups, the keys and values
//   model.forms    forms.ts     the prompt's attention and tiled shader chosen here, and what each one tried came to
//   model.tokens   tokenforms.ts  a token's buffers and pipelines (tokens.ts's tokenBuffers() declares them, T466)
//   model.tokenAttention  tokenattention.ts  the attention of a token chosen here, and what each one tried came to
//   model.tokenForm  tokenforms.ts  the form of a token's layer chosen here, its ms a step and what each form came to
// (tests/gpu/gpu-modules-check.ts holds every field read to one its owner declares, and every write to its owner)
let model: Model | null = null;
let detachUncapturedError: (() => void) | null = null;
let stopping = false;  // a stop was asked: start() ends at its next step
registerStoppingReader(() => stopping);
let lost: string | null = null;  // why the device was lost, once it is
// a stop was asked (start.ts's stop(): the worker ends at once, or start() does at its next step)
function stopAsked() {
  stopping = true;
}
// start() was asked: the shared memory the model's weights and requests are read from, and the plan that says where
// (a model on the GPU alone was opened with another, before its checkpoint came: T156)
function handed(memory: WebAssembly.Memory, plan: Started) {
  if (!model) throw new Error("GPU model is not open");
  model.memory = memory;
  model.plan = plan;
}
// the buffers of what is made again as it grows (block.ts's keys and values): end() lets go of the ones held last,
// after the model's own (the ones before them went as they were replaced)
function held(m: Model, buffers: GPUBuffer[]) {
  m.held = buffers;
}


// The most a step of putting the model on the GPU may take: a shader's compilation, a check, the timing, a layer's
// weights. SwiftShader took up to 90 s to compile llama.cpp's 64×64 tiles on the development machine (T147), a GPU
// compiles in far less; twice that is a GPU that hangs. The worker then gives the GPU up (the prompt stays on the
// CPU), and says { type: "progress" } after every step meanwhile (forward.ts gives up a worker that says nothing for
// longer than this: one the browser ended)
const STEP_MS = 180000;
// (T380.1: a step past its time is a Failure of the kind "late": whoever tries one shader after another asks isLate()
// of what it caught, and throws that on: it is not a shader that is wrong, it ends the whole attempt)
const isLate = (error: unknown) => kindOf(error) === "late";
function within<T>(promise: Promise<T>, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const late = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Failure("late", `${what} took more than ${STEP_MS / 1000} s`)), STEP_MS);
  });
  return Promise.race([promise, late]).finally(() => {
    clearTimeout(timer);
    postMessage({ type: "progress" } satisfies FromGpu);
  });
}

// The device, the model's record (model), and the error scopes the layers' buffers go up in; undefined where there is
// none (say(why): unusable() by default) or the worker is stopping
// (T642.4: the clock of the record, a check's where one hands it: performance.now otherwise)
const clock = () => performance.now();
// T1071: Pure initialization / capability-eligibility / error-formatting helpers separated from WebGPU API calls.
type AdapterLimitsInput = Pick<
  GPUSupportedLimits,
  | "maxStorageBufferBindingSize"
  | "maxBufferSize"
  | "maxComputeWorkgroupStorageSize"
  | "maxComputeInvocationsPerWorkgroup"
  | "maxComputeWorkgroupSizeX"
>;
type AdapterEligibility = { ok: true; fallback: boolean; own: Own } | { ok: false; reason: string };

function evaluateAdapterEligibility(
  info: Info,
  fallbackAdapterFlag: boolean | undefined,
  plan: Pick<Started | Opening, "force" | "matrices"> & { tokens?: TokensPlan | null | true; tables?: Tables },
  features: Pick<Features, "packed">,
): AdapterEligibility {
  // T148: a fallback adapter is the CPU doing the GPU's work (SwiftShader, lavapipe): never faster than the CPU's
  // own kernels, and its compilation of the shaders alone took 2 to 4 minutes (T147). Refused before anything is
  // made on it, but where a test asks for it (it is the only WebGPU of CI and of the development machine)
  const fallback = Boolean(info.isFallbackAdapter ?? fallbackAdapterFlag);
  if (fallback && !plan.force.fallback) return { ok: false, reason: REASONS.fallback };
  // T232: ternary weights are multiplied as packed int8 alone (shaders/prompt.ts's TERNARY_PACKED; T547.2.3: and Q4_K's
  // blocks, packings.ts's dot): said before anything goes up
  const own = ownOf(plan);
  const dotted = Object.values(plan.matrices).flatMap(packingsOf).find((packing) => PACKINGS[packing].dot);
  if (dotted && !features.packed) {
    return { ok: false, reason: REASONS.packed(dotted) };
  }
  return { ok: true, fallback, own };
}

function selectDeviceRequest(
  adapterFeatures: { has(name: string): boolean },
  limits: AdapterLimitsInput,
): { requiredFeatures: GPUFeatureName[]; requiredLimits: AdapterLimitsInput; limit: number } {
  const {
    maxStorageBufferBindingSize,
    maxBufferSize,
    maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX,
  } = limits;
  const requiredFeatures = (["shader-f16", "subgroups"] satisfies GPUFeatureName[]).filter((name) =>
    adapterFeatures.has(name),
  );
  const requiredLimits: AdapterLimitsInput = {
    maxStorageBufferBindingSize,
    maxBufferSize,
    maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX,
  };
  // the largest buffer the device binds (T155: a matrix larger than it goes in pieces, piecesOf)
  const limit = Math.min(maxStorageBufferBindingSize, maxBufferSize);
  return { requiredFeatures, requiredLimits, limit };
}

function formatDeviceLostReason(reason: string, message?: string): string {
  return `the GPU was lost (${reason}${message ? `: ${message}` : ""})`;
}

function resolveRemembered(remembered: Remembered | null | undefined, key: string): Remembered | null {
  return remembered?.key === key ? remembered : null;
}

function formatAdapterDescription(info: Info, fallbackAdapterFlag?: boolean): string {
  const name = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ") || "a GPU";
  return (info.isFallbackAdapter ?? fallbackAdapterFlag)
    ? `${name} (a fallback adapter: the CPU in the GPU's place)`
    : name;
}

async function openDevice(plan: Started | Opening, say: (reason: string) => void = unusable, now: () => number = clock): Promise<Model | void> {
    if (!self.navigator?.gpu) return say(REASONS.noWebGpu);
    // the browser's own adapter (T148, the review: "high-performance" would keep a laptop's second GPU awake for the
    // whole visit, for prompts that are mostly short; the device measures whichever it gets against its CPU anyway)
    const adapter: Adapter | null = await navigator.gpu.requestAdapter();
    if (stopping) return end();
    if (!adapter) return say(REASONS.noAdapter);
    const info: Info = adapter.info ?? {};
    const eligibility = evaluateAdapterEligibility(info, adapter.isFallbackAdapter, plan, deviceFeatures(adapter));
    if (!eligibility.ok) return say(eligibility.reason);
    const { fallback, own } = eligibility;
    // shader-f16 and subgroups where the adapter has them (a device refuses a feature it lacks), and the adapter's
    // workgroup memory and threads (the tiles and the attention size themselves by them)
    const { requiredFeatures, requiredLimits, limit } = selectDeviceRequest(adapter.features, adapter.limits);
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    device.lost.then((info) => {
      lost = formatDeviceLostReason(info.reason, info.message);
      if (!stopping && info.reason !== "destroyed") postMessage({ type: "lost", reason: lost } satisfies FromGpu);
    });
    detachUncapturedError = attachUncapturedErrorLogger(device);
    // T148: what the page keeps of an earlier visit counts only for the same adapter and browser
    // (and the shaders of this deployment: a site whose shaders changed chooses anew, the review of T148)
    // (T232: a ternary model's key holds its own shaders too; T547.2.3: and a model of Q4_K blocks its own)
    const key = deviceKey(adapter, device, own);
    const remembered = resolveRemembered(plan.remembered, key);
    const features = deviceFeatures(device);
    const made = (model = createModelRecord(null, { device, plan, memory: null, owned: [], held: null, limit, info, fallback, remembered, adapter, key, own, features, now } satisfies Made));
    if (stopping) return end();
    // a buffer the device cannot give fails quietly, as an error of these scopes
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    return made;
}

function describe(adapter: Adapter) {
  return formatAdapterDescription(adapter.info ?? {}, adapter.isFallbackAdapter);
}

function unusable(reason: string) {
  postMessage({ type: "unusable", reason } satisfies FromGpu);
  end();
}

// every buffer and the device let go (T94: a model changed for another leaves nothing on the GPU), and this worker ends.
// T205: it says { type: "ended" } first, for src/runtime/forward/engine.ts's release() to read the next model after it. Every way out of
// start() comes here (a stop in the middle of it at its next step), and a stop before or after start() at once
function end() {
  if (model) {
    try {
      try { detachUncapturedError?.(); } catch (err) { console.warn(`gpu end: uncaptured error detach failed: ${whyOf(err)}`); }
      detachUncapturedError = null;
      try { bindGroupCacheFor(model.device).clear(); } catch (err) { console.warn(`gpu end: bind group cache clear failed: ${whyOf(err)}`); }
      try { stagingPoolFor(model.device).destroyAll(); } catch (err) { console.warn(`gpu end: staging pool cleanup failed: ${whyOf(err)}`); }
      for (const buf of model.owned) {
        try { buf.destroy(); } catch (err) { console.warn(`gpu end: owned buffer destroy failed: ${whyOf(err)}`); }
      }
      model.owned.length = 0;
      if (model.held) {
        for (const buf of model.held) {
          try { buf.destroy(); } catch (err) { console.warn(`gpu end: held buffer destroy failed: ${whyOf(err)}`); }
        }
        model.held = null;
      }
      try { model.device.destroy(); } catch (err) { console.warn(`gpu end: device destroy failed: ${whyOf(err)}`); }
    } finally {
      model = null;
    }
  }
  postMessage({ type: "ended" } satisfies FromGpu);
  self.close();
}

// ---- buffers
function buffer(m: Open, bytes: number, usage: number = STORAGE, owned: GPUBuffer[] = m.owned) {
  if (!Number.isFinite(bytes) || bytes < 0) throw new Error(`buffer: invalid byte size (${bytes})`);
  const made = m.device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });
  owned.push(made);
  return made;
}
function uniform(m: Model, data: GPUAllowSharedBufferSource, owned: GPUBuffer[] = m.owned) {
  const made = buffer(m, data.byteLength, UNIFORM | COPY_DST, owned);
  m.device.queue.writeBuffer(made, 0, data);
  return made;
}
// bytes of the shared memory at address onto the GPU (at offset of target), a CHUNK at a time through a copy
let scratch: Uint8Array<ArrayBuffer> | undefined;
function copyIn(m: Model, target: GPUBuffer, address: number, bytes: number, offset = 0) {
  scratch ??= new Uint8Array(CHUNK);
  for (let done = 0; done < bytes; done += CHUNK) {
    const n = Math.min(CHUNK, bytes - done);
    scratch.set(new Uint8Array(m.memory.buffer, address + done, n));
    m.device.queue.writeBuffer(target, offset + done, scratch, 0, n);
  }
}
// T634.3: bytes of binary weights of the shared memory at address (whole groups of 16) onto the GPU as ternary's codes,
// twice as many (at offset of target), a CHUNK of codes at a time (packings.ts's spreadBits)
let spreadOut: Uint8Array<ArrayBuffer> | undefined;
function spreadIn(m: Model, target: GPUBuffer, address: number, bytes: number, offset = 0) {
  spreadOut ??= new Uint8Array(CHUNK);
  for (let done = 0; done < bytes; done += CHUNK / 2) {
    const n = Math.min(CHUNK / 2, bytes - done);
    spreadBits(new Uint8Array(m.memory.buffer, address + done, n), spreadOut);
    m.device.queue.writeBuffer(target, offset + 2 * done, spreadOut, 0, 2 * n);
  }
}
// T152's review (T160): values float32 of the shared memory at address narrowed to float16 onto the GPU (at offset
// of target, in bytes of float16), a CHUNK of them at a time: a float32 cache's keys and values going up
let narrowed: Uint16Array<ArrayBuffer> | undefined;
function narrowIn(m: Model, target: GPUBuffer, address: number, values: number, offset = 0) {
  narrowed ??= new Uint16Array(CHUNK / 2);
  for (let done = 0; done < values; done += narrowed.length) {
    const n = Math.min(narrowed.length, values - done);
    halvesOf(new Float32Array(m.memory.buffer, address + done * 4, n), narrowed);
    m.device.queue.writeBuffer(target, offset + done * 2, narrowed, 0, n);
  }
}
// T533: float16 scales of the shared memory at address (halves of them) widened to float32 onto the GPU (at offset of
// target, in bytes), a CHUNK at a time: ternary's scales, which the checkpoint holds as float16s and the shaders read
// as float32s (exactly: every finite half is a float32's). widenedHalves (the same of bytes as they come, routed())
let widened: Float32Array<ArrayBuffer> | undefined;
function widenIn(m: Model, target: GPUBuffer, address: number, halves: number, offset = 0) {
  widened ??= new Float32Array(CHUNK / 4);
  for (let done = 0; done < halves; done += widened.length) {
    const n = Math.min(widened.length, halves - done);
    widenedHalves(new Uint16Array(m.memory.buffer, address + done * 2, n), widened);
    m.device.queue.writeBuffer(target, offset + done * 4, widened, 0, n);
  }
}
/** float16s (their bits) as float32s into out */
function widenedHalves(halves: Uint16Array, out: Float32Array) {
  if (out.length < halves.length) throw new Error(`widenedHalves: output too short (${out.length} < ${halves.length})`);
  for (let i = 0; i < halves.length; i++) out[i] = floatOfHalf(halves[i]);
  return out;
}
async function readBack(m: Model, source: GPUBuffer, bytes: number, from = 0) {
  if (!Number.isFinite(bytes) || bytes < 0) throw new Error(`readBack: invalid byte length (${bytes})`);
  if (!Number.isInteger(from) || from < 0 || from % 4 !== 0) throw new Error(`readBack: invalid 4-byte aligned offset (${from})`);
  if (bytes === 0) return new ArrayBuffer(0);
  const copyBytes = Math.ceil(bytes / 4) * 4;
  const pool = stagingPoolFor(m.device);
  const { buffer: target, capacity } = pool.acquire(copyBytes);
  let reusable = false;
  try {
    const encoder = m.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, from, target, 0, copyBytes);
    m.device.queue.submit([encoder.finish()]);
    await target.mapAsync(MAP_READ);
    try {
      const out = target.getMappedRange(0, copyBytes).slice(0, bytes);
      reusable = true;
      return out;
    } finally {
      target.unmap();
    }
  } finally {
    pool.release(target, capacity, reusable);
  }
}
const stagingPoolStatsOf = (m: Model): GpuBufferPoolStats => stagingPoolFor(m.device).stats();
// what fn does on the GPU, validation and out-of-memory errors thrown with diagnostics (T1053)
function validated<T>(m: Model, fn: () => T, label = "GPU pipeline/dispatch"): Promise<Awaited<T>> {
  return withGpuErrorScope(m.device, label, fn);
}
const pipelineOf = (m: Model, code: string, constants?: Record<string, number>) =>
  layoutCacheFor(m.device).createPipelineAsync(code, constants);
const pipelineCompileStatsOf = (m: Model): PipelineCompileStats => layoutCacheFor(m.device).getStats();
// RMSNORM's, HEAD_NORM's and NORM_QUANTIZE's Norm: the size of what it norms, at (of its weights), eps, and first (HEAD_NORM's:
// the rows before its first)
function normShape(m: Model, size: number, at: number, eps: number, first = 0) {
  return uniform(m, normParams(size, at, eps, first));
}
// (a buffer, or { buffer, offset, size }: a part of one, T155's pieces of a matrix writing into their rows of the output)
// (a buffer's binding is its place among them; T547.2.3: null, none there: the scales of a matrix whose blocks hold them)
const bind = (m: Model, pipeline: GPUComputePipeline, buffers: (Bound | null)[]) =>
  bindGroupCacheFor(m.device).getOrCreate(
    pipeline,
    buffers.flatMap((entry, binding) =>
      entry ? [{ binding, buffer: entry.buffer ?? entry, offset: entry.buffer ? entry.offset : undefined, size: entry.buffer ? entry.size : undefined }] : [],
    ),
  );
function dispatch(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1, z = 1) {
  if (!Number.isInteger(x) || x < 0 || !Number.isInteger(y) || y < 0 || !Number.isInteger(z) || z < 0) {
    throw new Error(`dispatch: invalid workgroup counts (${x}, ${y}, ${z})`);
  }
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(x, y, z);
}
function dispatchDynamic(
  pass: GPUComputePassEncoder,
  pipeline: GPUComputePipeline,
  group: GPUBindGroup,
  dynamicOffsets: readonly number[],
  x: number,
  y = 1,
  z = 1,
) {
  if (!Number.isInteger(x) || x < 0 || !Number.isInteger(y) || y < 0 || !Number.isInteger(z) || z < 0) {
    throw new Error(`dispatchDynamic: invalid workgroup counts (${x}, ${y}, ${z})`);
  }
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group, dynamicOffsets);
  pass.dispatchWorkgroups(x, y, z);
}
function dispatchIndirect(
  pass: GPUComputePassEncoder,
  pipeline: GPUComputePipeline,
  group: GPUBindGroup,
  indirectBuffer: GPUBuffer,
  indirectOffset = 0,
  dynamicOffsets?: readonly number[],
) {
  if (!Number.isInteger(indirectOffset) || indirectOffset < 0 || indirectOffset % 4 !== 0) {
    throw new Error(`dispatchIndirect: indirectOffset must be a non-negative 4-byte aligned integer, got ${indirectOffset}`);
  }
  pass.setPipeline(pipeline);
  if (dynamicOffsets && dynamicOffsets.length > 0) {
    pass.setBindGroup(0, group, dynamicOffsets);
  } else {
    pass.setBindGroup(0, group);
  }
  pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset);
}

export { STORAGE, COPY_DST, COPY_SRC, MAP_READ, UNIFORM, INDIRECT, CHUNK, rowBytes, angleHeadsOf, widestHead, model, stopping, lost, stopAsked, handed, held, within, isLate, clock, openDevice,
  evaluateAdapterEligibility, selectDeviceRequest, formatDeviceLostReason, resolveRemembered, formatAdapterDescription,
  describe, unusable, end, whyOf, buffer, uniform, normShape, copyIn, spreadIn, narrowIn, widenIn, widenedHalves, readBack, validated, pipelineOf, pipelineCompileStatsOf, stagingPoolStatsOf, compilePipelinesParallel, bind, dispatch, dispatchDynamic, dispatchIndirect };
export type { Model, Open, Bound, Whole, Pass, Opening };
