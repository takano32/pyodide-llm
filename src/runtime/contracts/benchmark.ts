// contracts/benchmark.ts (T368.7): what /benchmark/'s page and the workers of its sections say to one another. Types
// alone: nothing of this file is in what a browser gets (it is read with `import type`).
//
// The page (src/benchmark/*.ts) starts a worker for a section and ends it after. The workers are
// src/runtime/benchmark/sections.ts (the browser, the CPU, the line), storage.ts, memory.ts, gpu.ts (and waiter.ts, its
// bridge's other end); each one's head says what its steps do. A step is asked by one message and answered by one
// (Answer: its result, or the words of what failed); while it runs a worker may say other things, which answer nothing
// (Aside: the stage it is at, that it is alive, that the GPU's device was lost) and which the page's ask() leaves out.
// Both ends are TypeScript and read these types: a key one end writes and the other does not read is the compiler's
// to say. What the tables of src/benchmark/tables/ (JavaScript) read of a result is not held to them.

// ---- what answers nothing
/** Progress aside announcing the current benchmark `stage`, optional `at`/`of` counters, and fractional `part` in `[0, 1]`. */
export type Staged = { stage: string; at?: number; of?: number; part?: number; alive?: undefined; lost?: undefined };

/** Heartbeat aside posted periodically so the benchmark page does not time out an active worker after 5 minutes. */
export type Alive = { alive: true; stage?: undefined; lost?: undefined };

/** Out-of-band WebGPU device-loss notification formatted as `"<reason>: <message>"` (always non-empty). */
export type Lost = { lost: `${string}: ${string}`; stage?: undefined; alive?: undefined };

/** Union of non-terminal worker notifications filtered out by the page's `ask()` helper. */
export type Aside = Staged | Alive | Lost;

// ---- an answer: the step it answers (the workers that say it), and its result or what failed
type Answering = { step?: string; stage?: undefined; alive?: undefined; lost?: undefined };

/** Successful benchmark step response carrying `result` and `error: undefined`. */
export type Answered<Result> = Answering & { result: Result; error?: undefined };

/** Failed benchmark step response carrying an `error` message and `result: undefined`. */
export type Failed = Answering & { error: string; result?: undefined };

/** Terminal response to a benchmark step: either `Answered<Result>` or `Failed`. */
export type Answer<Result> = Answered<Result> | Failed;

/** Any message posted by a benchmark worker: a terminal `Answer<Result>` or a non-terminal `Aside`. */
export type Said<Result> = Answer<Result> | Aside;

// ---- sections.ts: this browser, the CPU, the line
/** Target asset descriptor (`url`, expected `bytes`, optional `range: false` capability flag) for network line tests. */
export type Fetched = { url: string; bytes: number; range?: boolean };

/** Command union accepted by `benchmark/sections.ts` (`device`, `cpu`, and `line` probes). */
export type ToSections = { step: "device" } | { step: "cpu"; threads?: number[] } | { step: "line"; site: Fetched; hf: Fetched; rates?: number[]; seconds?: number };

/** Browser capability and hardware snapshot returned by the `"device"` benchmark step. */
export type DeviceFound = { crossOriginIsolated: boolean; sharedMemory: boolean; simd: boolean; relaxedSimd: boolean; memory64: boolean; webgpu: boolean;
  opfs: boolean; syncHandle: boolean; waitAsync: boolean; cores: number | null; memoryGB: number | null; usage?: number; quota?: number };

/** Single CPU micro-benchmark ceiling measurement keyed by unit `Rate`, or an `error` / `none` explanation. */
export type CpuCeiling<Rate extends string> = ({ [Key in Rate]: number } & { passes: number; ratio: number; unsteady?: boolean; error?: undefined; none?: undefined; cutShort?: undefined })
  | ({ [Key in Rate]?: undefined } & { error: string; cutShort?: boolean; none?: undefined })
  | ({ [Key in Rate]?: undefined } & { none: string; error?: undefined; cutShort?: undefined });

/** Aggregate CPU memory-read (`GBps`) and SIMD compute (`GMACs`) ceiling measurements. */
export type CpuCeilings = { read?: ({ threads: number } & CpuCeiling<"GBps">)[]; dot?: CpuCeiling<"GMACs">; dotRegisters?: CpuCeiling<"GMACs">; fma?: CpuCeiling<"GMACs">; error?: string };

/** CPU scaling measurement row for `asked` threads: measured latencies/bandwidth or `none` if unavailable. */
export type CpuRow = { asked: number; threads: number; none: string; msPerToken?: undefined; GBps?: undefined; finite?: undefined; promptMsPerToken?: undefined }
  | { asked: number; threads: number; msPerToken: number; GBps: number; promptMsPerToken: number; finite: boolean; none?: undefined };

/** Single-thread WASM SIMD kernel micro-benchmark row (`int8`, `ternary`, or `rotate` weights) with timing or skip/error status. */
export type CpuKernelRow = { kernel: string; weights: "int8" | "ternary" | "rotate"; relaxed: boolean; tokens: number; values: number; bytes: number; copies: number;
  ms?: number; passes?: number; ratio?: number; unsteady?: boolean; none?: string; error?: string; cutShort?: boolean };

/** Collection of single-thread CPU kernel benchmark rows and their shared matrix `[rows, n]` shape. */
export type CpuKernels = { shape?: [rows: number, n: number]; rows: CpuKernelRow[]; error?: string };

/** Result of the `"cpu"` benchmark step: either a `none` reason or full scaling rows, ceilings, and optional kernel timings. */
export type CpuFound = { none: string; rows?: undefined; ceilings?: undefined; kernels?: undefined }
  | { backend: string; shared: boolean; megabytes: number; tokenMegabytes: number; layerWeights: number; rows: CpuRow[]; ceilings: CpuCeilings; kernels?: CpuKernels; none?: undefined };

/** Measured HTTP transfer latency/throughput for a line benchmark probe, or an `error` string. */
export type LineFetched = { status: number; headersMs: number; firstByteMs: number; bytes: number; MBps: number; error?: undefined }
  | { error: string; status?: undefined; headersMs?: undefined; firstByteMs?: undefined; bytes?: undefined; MBps?: undefined };

/** Rate-paced download probe result at target `rate`, either `slower: true` or a `LineFetched` measurement. */
export type LinePaced = { rate: number; slower: true; error?: undefined } | ({ rate: number; slower?: undefined } & LineFetched);

/** Combined `"line"` benchmark result covering site origin, Hugging Face origin, and paced transfer probes. */
export type LineFound = { site: LineFetched | null; hf: LineFetched | null; paced: LinePaced[] };

/** Result map indexed by `ToSections["step"]` for `benchmark/sections.js`. */
export type SectionsResults = { device: DeviceFound; cpu: CpuFound; line: LineFound };

// ---- storage.ts: the private file system
/** Command union accepted by `benchmark/storage.ts` (`info` probe or `run` OPFS I/O test of `mib` MiB). */
export type ToStorage = { step: "info" } | { step: "run"; mib: number };

/** OPFS availability, `SyncAccessHandle` support, and storage quota/usage snapshot. */
export type StorageInfo = { opfs: boolean; syncHandle: boolean; usage?: number; quota?: number; estimate?: string };

/** Elapsed write and flush durations in seconds for one OPFS write pattern. */
export type StorageWrites = { seconds: number; flushSeconds: number };

/** Full OPFS read/write/flush/reopen benchmark result for a `mib`-sized file (`read.wrong === 0` verifies integrity). */
export type StorageRun = { mib: number; pieces: number; openSeconds: number; secondHandle: string; truncateSeconds: number; sequential: StorageWrites;
  scattered: StorageWrites; scatteredFlushEach: StorageWrites; read: { seconds: number; wrong: number }; reopen: string };

/** Result map indexed by `ToStorage["step"]` for `benchmark/storage.js`. */
export type StorageResults = { info: StorageInfo; run: StorageRun };

// ---- memory.ts: how much this page can hold (src/benchmark/page-memory.ts asks)
/** Command requesting `benchmark/memory.ts` to grow WASM/buffer allocations up to `to` (capped by `limit`). */
export type ToMemory = { step: "grow"; to: number; limit: number };

/** Outcome of a memory-growth probe reporting bytes `held`, observed `maximum`, and optional `refused` message. */
export type MemoryGrown = { held: number; maximum: number | null; refused?: string };

/** Result map indexed by `ToMemory["step"]` for `benchmark/memory.js`. */
export type MemoryResults = { grow: MemoryGrown };

// ---- waiter.ts: the other end of the GPU worker's bridge; it is told once and answers once, with no step
/** One-shot message starting the Atomics bridge waiter over `memory` for `rounds` iterations with optional `timeoutMs`. */
export type ToWaiter = { memory: SharedArrayBuffer; rounds: number; timeoutMs?: number };

/** Round-trip latency result from `benchmark/waiter.ts` in `microseconds` plus optional timeout metadata. */
export type Waited = { microseconds: number; timedOut?: boolean; completedRounds?: number };

// ---- gpu.ts: the GPU, a step at a time (its head says what each does)
/** Supported reference model presets for the `/benchmark/` GPU token benchmark. */
export type GpuModel = "llm-jp-3 150M" | "Llama 3.2 1B" | "Llama 3.2 3B";

/** Command union accepted by `benchmark/gpu.ts` covering adapter info, correctness checks, and micro/macro benchmarks. */
export type ToBenchGpu = { step: "info" } | { step: "check" } | { step: "bandwidth"; shape: [rows: number, n: number] }
  | { step: "token"; model: GpuModel; kind?: "widen" | "packed"; sample?: boolean } | { step: "layer" } | { step: "layer steps" } | { step: "generate" }
  | { step: "overhead" } | { step: "prompt"; counts?: number[] } | { step: "ceilings" } | { step: "ternary" } | { step: "nan" } | { step: "bridge"; memory: SharedArrayBuffer; rounds: number };

/** Timing clock source reported by GPU profiling (`"timestamp-query"` native GPU timestamps vs `"wall-clock"` fallback). */
export type GpuTimingSource = "timestamp-query" | "wall-clock";

/** WebGPU adapter identity, buffer/workgroup limits, subgroup size range, enabled features, and packed-int8 capability. */
export type GpuAbout = { adapter: string; fallback: boolean | null; maxStorageBufferBindingSize: number; maxBufferSize: number; maxComputeWorkgroupsPerDimension: number;
  maxComputeWorkgroupStorageSize: number; maxComputeInvocationsPerWorkgroup: number; subgroupSizes: [number, number] | null; features: string[]; wgsl: string[]; packed: boolean;
  timingSource?: GpuTimingSource };

/** Result of the GPU `"info"` step indicating whether the worker exposes WebGPU plus partial `GpuAbout` details. */
export type GpuInfo = { worker: boolean } & Partial<GpuAbout>;

/** Numerical verification verdict for one shader or layer form, including `ok`, `worstRelative` error, and step-specific diagnostics. */
export type Verdict = { ok: boolean; worstRelative: number; error?: string;
  // a matrix × vector's (T149), a tiled shader's quantizing (T146)
  wrotePastTheRows?: boolean; apart?: number; far?: boolean;
  // a layer's (T175, T225)
  stages?: string; stream?: number; cache?: number; wroteOtherPositions?: boolean; sameAsNormsApart?: { ok: boolean; bitForBit: boolean; ulps: number; apart: number; stream: number };
  quantized?: { point: string; wrong: string | null; scale: number; apart: number; more: number; of: number }[];
  // a token's attention (T224): where it was farthest off
  at?: { headSize: number; positions: number };
  // the sampling's and the generated tokens' (T151, T225): the tokens checked, those right by an edge only, what was wrong,
  // the layer the tokens ran and how each step held
  tokens?: number; edge?: number; problems?: string[]; layer?: string; steps?: string };

/** Map from shader/form check name to its `Verdict`. */
export type Verdicts = Record<string, Verdict>;

/** Single transformer-layer benchmark row for one shader `form` with dispatch count, latency, bandwidth, or skip/error status. */
export type LayerRow = { form: string; check: string; base: string; fused: boolean; subgroups: boolean; normApart?: boolean; none?: string; error?: string;
  dispatches?: number; msPerLayer?: number; layers?: number; GBps?: number; ratio?: number; unsteady?: boolean };

/** Fixed per-token WebGPU submission and readback overhead breakdown in milliseconds. */
export type Overhead = { dispatches: number; emptyDispatches: number; submitOnly: number; submitAndWait: number; readToken: number; readLogits: number; vocab: number };

/** Single GPU hardware ceiling measurement (`GFLOPS`, `GOPS`, `GBps`, or `MiB`), or `none`/`error` if unmeasured. */
export type GpuCeiling = { none?: string; error?: string; unsteady?: boolean; GFLOPS?: number; GOPS?: number; GBps?: number; MiB?: number;
  shape?: string; shapes?: { shape: string; GFLOPS: number }[]; loops?: number; dispatches?: number; ratio?: number };

/** Aggregate GPU compute and memory ceilings (`f32`, `f16`, `dot4`, `shared`, `global`) with `fallback` adapter flag. */
export type GpuCeilings = { fallback: boolean; f32: GpuCeiling; f16: GpuCeiling; dot4: GpuCeiling; shared: GpuCeiling; global: GpuCeiling };

/** Single batched prompt-prefill measurement row for one tiled `shader` and `tokens` count. */
export type PromptRow = { shader: string; none?: string; error?: string; packed?: boolean; half?: boolean; again?: boolean;
  tokens?: number; ms?: number; msPerToken?: number; GFLOPS?: number };

/** Result of the GPU `"prompt"` step containing prefill rows and model weight-size context. */
export type PromptFound = { rows: PromptRow[]; layers: number; weights: number; GB: number };

/** Matrix-vector bandwidth row for one GPU shader with `GBps`, `msEach`, or skip/error diagnostics. */
export type BandwidthRow = { shader: string; check: string; again?: boolean; none?: string; error?: string;
  GBps?: number; msEach?: number; dispatches?: number; ratio?: number; unsteady?: boolean };

/** Reference CPU matrix-vector bandwidth measurement (`GBps`, `msEach`, `threads`) on the same bytes. */
export type CpuBandwidth = { GBps: number; msEach: number; threads: number };

/** Result of the GPU `"bandwidth"` step comparing all GPU mat-vec shaders against `cpu`. */
export type Bandwidth = { rows: BandwidthRow[]; copies?: number; quantize?: { msEach?: number; unsteady?: boolean; error?: string };
  widen?: BandwidthRow; packed?: BandwidthRow; cpu: CpuBandwidth };

/** Full-model single-token GPU benchmark result for `model` (or `error` when the device cannot fit/run it). */
export type TokenFound = { model: GpuModel; error?: string; kind?: "widen" | "packed"; sample?: boolean; GB?: number; msPerToken?: number;
  tokPerSecond?: number; GBps?: number; dispatches?: number };

/** Architecture-variant layer overhead row comparing dispatch count and `deltaMs` against the Llama baseline. */
export type LayerVariantRow = { variant: string; added: number; dispatches?: number; msPerLayer?: number; deltaMs?: number; layers?: number;
  GBps?: number; ratio?: number; unsteady?: boolean; error?: string };

/** WebGPU compute pipeline compilation timing and bind-group layout cache hit/miss statistics. */
export type PipelineCompileStats = { pipelineCount: number; compileMs: number; layoutHits?: number; layoutMisses?: number };

/** Result of the GPU `"layer"` step including form rows, optional architecture `variants`, and `compileStats`. */
export type LayerFound = { model: string; pos: number; layers: number; copies: number; GB: number; rows: LayerRow[];
  variants?: { form: string; rows: LayerVariantRow[] }; compileStats?: PipelineCompileStats };

/** Generic timing summary (`ms`, sample count `n`, spread `ratio`, `unsteady` flag, or `error`/`none`). */
export type Timing = { ms?: number; n?: number; ratio?: number; unsteady?: boolean; error?: string; none?: string };

/** Layer form entry in the `"layer steps"` breakdown including per-step dispatch counts. */
export type StepsForm = Timing & { form: string; check: string; normApart: boolean; dispatches?: number; steps?: { step: string; count: number }[] };

/** Isolated timing entry for a single layer sub-step (`kind` such as `"matrix"`, `"attention"`, `"small"`, `"alone"`, `"floor"`). */
export type StepTimed = Timing & { step: string; kind: string; matrix?: string };

/** Hardware GPU timestamp-query measurements for whole layer forms (or `none`/`error` when unsupported). */
export type Timestamps = { timingSource?: GpuTimingSource; disjoint?: boolean; none?: string; error?: string; layers?: number; rounds?: number; forms?: { form: string; ms: number; span: number }[] };

/** Single attention kernel timing row across increasing KV-cache sequence lengths. */
export type AttentionRow = { attention: string; tiles?: boolean; times: Timing[] };

/** Attention latency scaling results across `positions` lengths, with cache memory footprint metadata. */
export type AttentionLengths = { error?: string; positions?: number[]; rows?: AttentionRow[]; base?: number; MB?: number; bytes?: number[] };

/** Result of the `"layer steps"` step detailing chosen form, isolated sub-steps, optional GPU timestamps, and attention length scaling. */
export type LayerStepsFound = { model: string; pos: number; layers: number; copies: number; GB: number; dp4a: boolean; chosen: { by: string; why?: string; fastest?: string };
  forms: StepsForm[]; steps: StepTimed[]; cycleMB?: number; spares?: number; caches?: { count: number; MB: number }; timestamps?: Timestamps; lengths: AttentionLengths };

/** Pure GPU token-compute duration excluding CPU readback. */
export type TokenWork = { ms: number; tokens?: number; ratio?: number; unsteady?: boolean };

/** Timing summary for an isolated GPU sampling stage (`msEach`, `unsteady`, or `error`). */
export type SamplingTimed = { error?: string; msEach?: number; unsteady?: boolean };

/** Isolated GPU sampling benchmark combining single-workgroup and chunked (`pick`) sampler timings. */
export type SamplingAlone = SamplingTimed & { over: number; chunks: SamplingTimed & { pick: SamplingTimed } };

/** Result of the GPU `"generate"` step measuring multi-token submission batching and optional isolated `sampling`. */
export type GenerateFound = { model: string; layer: string; layers: number; vocab: number; GB: number; dispatches: number; chunkDispatches: number; tokens: number;
  settings: { temperature: number; topp: number; penalty: number }; work?: TokenWork; chunkWork?: TokenWork;
  rows: { perSubmission: number; msPerToken: number; fixedMs?: number; chunks: number }[]; sampling?: SamplingAlone & { vocab: number; flat: SamplingAlone } };

/** Side-by-side ternary vs int8 GPU benchmark row for a `"matrix"`, `"tile"`, or `"layer"` workload. */
export type TernaryRow = { what: "matrix" | "tile" | "layer"; form: string; ternary: boolean; shape: string; tokens: number; weights?: number; bytes?: number;
  copies?: number; layerDispatches?: number; none?: string; wrong?: string; error?: string; ms?: number; dispatches?: number; ratio?: number; unsteady?: boolean };

/** Result of the GPU `"ternary"` benchmark step. */
export type TernaryFound = { rows: TernaryRow[]; pos?: number; none?: string };

/** Single WebGPU NaN/infinity semantics probe outcome (`got` raw bits/flag, optional `stored` f32, or `none`/`error`). */
export type NanGot = { name: string; kind: "float" | "half" | "flag"; got?: number; stored?: number; none?: string; error?: string };

/** Result of the GPU `"nan"` compliance probe containing all `NanGot` cases. */
export type NanFound = { cases: NanGot[] };

/** Result of the GPU `"bridge"` step reporting whether `Atomics.waitAsync` is available in the worker. */
export type Bridged = { waitAsync: boolean };

/** Result map indexed by `ToBenchGpu["step"]` for `benchmark/gpu.js`. */
export type BenchGpuResults = { info: GpuInfo; check: Verdicts; bandwidth: Bandwidth; token: TokenFound; layer: LayerFound; "layer steps": LayerStepsFound;
  generate: GenerateFound; overhead: Overhead; prompt: PromptFound; ceilings: GpuCeilings; ternary: TernaryFound; nan: NanFound; bridge: Bridged };

// ---- nextgen.ts: MXFP4, Ergo MoE, Sparse Attention, and ViT WebGPU vs CPU micro-benchmarks (T895)
/** Command message accepted by `benchmark/nextgen.ts` with optional iteration `rounds`. */
export type ToNextgen = { step: "nextgen"; rounds?: number };

/** Identifier of a next-generation kernel micro-benchmark (`mxfp4`, `ergo-moe`, `sparse-attn`, or `vit`). */
export type NextgenKernel = "mxfp4" | "ergo-moe" | "sparse-attn" | "vit";

/** CPU vs WebGPU micro-benchmark comparison row for one `NextgenKernel` and tensor `shape`. */
export type NextgenRow = {
  kernel: NextgenKernel;
  label: string;
  shape: string;
  cpuMs?: number;
  cpuTokPerSec?: number;
  cpuGflops?: number;
  cpuError?: string;
  gpuMs?: number;
  gpuTokPerSec?: number;
  gpuGflops?: number;
  gpuNone?: string;
  gpuError?: string;
  speedup?: number;
};

/** Result of the `"nextgen"` benchmark step with adapter metadata, `webgpu` flag, and kernel `rows`. */
export type NextgenFound = {
  adapter?: string;
  fallback?: boolean | null;
  webgpu: boolean;
  rows: NextgenRow[];
};

/** Result map indexed by `ToNextgen["step"]` for `benchmark/nextgen.js`. */
export type NextgenResults = { nextgen: NextgenFound };

/** Master map pairing each benchmark worker script name with its `{ to, results }` request/response contract for `ask()`. */
export type Asked = { "benchmark/sections.js": { to: ToSections; results: SectionsResults }; "benchmark/storage.js": { to: ToStorage; results: StorageResults };
  "benchmark/memory.js": { to: ToMemory; results: MemoryResults }; "benchmark/gpu.js": { to: ToBenchGpu; results: BenchGpuResults };
  "benchmark/nextgen.js": { to: ToNextgen; results: NextgenResults } };
