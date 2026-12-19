// What every step of /benchmark/'s GPU worker stands on: the shaders' module, the device and its adapter, the models' shapes,
// buffers and random weights, the int8 shaders of a matrix and how one is bound and run, a read back, and how a time is
// taken (pairs of n and 2n, forms in turn, an error scope around a measured path).
// (T353: a module of /benchmark/'s GPU worker, benchmark/gpu.ts, which a bundler links it into: T367.3)

import { named } from "../../updated.ts";
import { resolveTimingSource } from "../../gpu/timing.ts";
const shaders = named(import.meta.url, () => import("../../shaders.ts"));
// (T442: handled here as well, where it fails before a step awaits it: no unhandled rejection; every step that awaits
// it gets the failure all the same)
shaders.catch(() => {});

import type * as Shaders from "../../shaders.ts";
import type { Features } from "../../shaders/key.ts";
import type { GpuAbout, Lost, GpuInfo, LayerRow, Verdict } from "../../contracts/benchmark.ts";
import { MODELS } from "./models.ts";
import type { ModelShape } from "./models.ts";
import {
  STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ, TERNARY_GROUP, ternaryBytes,
  destroyVectors, run, createShaderHelpers, createMatrixHelpers,
} from "./device-pipelines.ts";
import type {
  Shape, Weights, Dispatch, Vectors, Own, Kind, PromptShader, MatVecShader, Placed, Bound,
} from "./device-pipelines.ts";
import {
  PAIRS, DISPATCH_MS, SUBMISSION_MS, CEILING_GROUPS, FIRST_LOOPS, MOST_LOOPS, MOST_DISPATCHES, GLOBAL_BYTES,
  middle, createTiming,
} from "./device-timing.ts";
import type { Submission, Paired, Short, Timed } from "./device-timing.ts";

// What the steps share, as a step reads it: every step awaits load() (the shaders' module, its GROUP and TILE) and
// gpu() (the device and its adapter) before anything else, and reads them as there from then on.
type Shared = {
  WGSL: typeof Shaders; GROUP: number; TILE: number; device: GPUDevice; adapter: GPUAdapter; features: Features; fallback: boolean;
  layerVerdicts: Record<string, Verdict> | undefined; layerTimes: LayerRow[] | undefined;
};
type Unset = { [Field in keyof Shared]: Shared[Field] extends boolean ? boolean : undefined };

// what is destroyed after a scope (a buffer, or a query set by its own destroy)
export type Owned = { destroy(): void };
// a caught value, where its words are read
export type Thrown = { message?: string } | null | undefined;
export type { ModelShape, Shape, Weights, Dispatch, Vectors, Own, Kind, PromptShader, MatVecShader, Placed, Bound, Submission, Paired, Short, Timed };

function isShared(state: Shared | Unset): state is Shared {
  return typeof state === "object" && state !== null && "fallback" in state;
}
function createShared(_target: null, initial: Unset): Shared {
  const state: Shared | Unset = initial;
  if (!isShared(state)) throw new Error("Invalid benchmark GPU shared state");
  return state;
}
const shared: Shared = createShared(null, {
  WGSL: undefined, GROUP: undefined, TILE: undefined,
  device: undefined, adapter: undefined, features: undefined,
  fallback: false,
  layerVerdicts: undefined,
  layerTimes: undefined,
} satisfies Unset);

async function load(): Promise<void> {
  shared.WGSL ??= await shaders;
  ({ GROUP: shared.GROUP, TILE: shared.TILE } = shared.WGSL);
}

// the int8 matrices of a layer of a model, [rows, n] (the models the measurement stands for: gpu/models.ts's MODELS)
const layerMatrices = ({ dim, hidden, heads, kvHeads }: ModelShape): Shape[] => {
  const kvDim = (dim / heads) * kvHeads;
  return [[dim, dim], [kvDim, dim], [kvDim, dim], [dim, dim], [hidden, dim], [hidden, dim], [dim, hidden]];
};
const SMALL_PER_LAYER = 7;
const PROMPT_MODEL: ModelShape = { dim: 2048, hidden: 8192, layers: 2, heads: 32, kvHeads: 8 };
const matrixBytes = ([rows, n]: Shape) => rows * n + (rows * n / shared.GROUP) * 4;

// the adapter, asked for once (null: navigator.gpu gave none, which is no GPU here and no failure: T301)
async function adapterHere(): Promise<GPUAdapter | null> {
  if (!shared.adapter) { const got = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); if (got) shared.adapter = got; }
  return shared.adapter ?? null;
}
async function gpu(): Promise<GPUDevice> {
  if (shared.device) return shared.device;
  if (!self.navigator?.gpu) throw new Error("no navigator.gpu in a worker here");
  if (!(await adapterHere())) throw new Error("navigator.gpu gave no adapter");
  shared.fallback = Boolean(shared.adapter.info?.isFallbackAdapter ?? ("isFallbackAdapter" in shared.adapter ? shared.adapter.isFallbackAdapter : undefined));
  // as much of a buffer and of a binding as the adapter allows: the weights are the point. T146's tiled shaders use
  // shader-f16 and subgroups where the adapter has them (asked for only then: a device refuses a feature it lacks)
  shared.device = await shared.adapter.requestDevice({
    requiredFeatures: (["shader-f16", "subgroups", "timestamp-query"] satisfies GPUFeatureName[]).filter((name) => shared.adapter.features.has(name)),
    requiredLimits: {
      maxStorageBufferBindingSize: shared.adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: shared.adapter.limits.maxBufferSize,
    },
  });
  shared.features = shared.WGSL.deviceFeatures(shared.device);
  shared.device.lost.then((info) => postMessage({ lost: `${info.reason}: ${info.message}` } satisfies Lost));
  return shared.device;
}

async function info(): Promise<GpuInfo> {
  const found: GpuInfo = { worker: Boolean(self.navigator?.gpu) };
  if (!found.worker || !(await adapterHere())) return found;
  await gpu();
  const about = shared.adapter.info ?? {};
  Object.assign(found, {
    adapter: [about.vendor, about.architecture, about.device, about.description].filter(Boolean).join(" · ") || "(not told)",
    fallback: shared.adapter.info?.isFallbackAdapter ?? ("isFallbackAdapter" in shared.adapter ? shared.adapter.isFallbackAdapter : undefined) ?? null,
    maxStorageBufferBindingSize: shared.adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: shared.adapter.limits.maxBufferSize,
    maxComputeWorkgroupsPerDimension: shared.adapter.limits.maxComputeWorkgroupsPerDimension,
    maxComputeWorkgroupStorageSize: shared.adapter.limits.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: shared.adapter.limits.maxComputeInvocationsPerWorkgroup,
    subgroupSizes: shared.adapter.info?.subgroupMinSize ? [shared.adapter.info.subgroupMinSize, shared.adapter.info.subgroupMaxSize] : null,
    features: [...shared.adapter.features].sort(),
    wgsl: [...(navigator.gpu.wgslLanguageFeatures ?? [])].sort(),
    packed: shared.features.packed,
    timingSource: resolveTimingSource(shared.device),
  } satisfies GpuAbout);
  return found;
}

// ---- buffers & readback
function buffer(bytes: number, usage = STORAGE | COPY_DST): GPUBuffer {
  return shared.device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });
}
const noise = new Uint8Array(4 << 20).map(() => (Math.random() * 256) | 0);
function fill(target: GPUBuffer, bytes: number) {
  for (let at = 0; at < bytes; at += noise.length) shared.device.queue.writeBuffer(target, at, noise, 0, Math.min(noise.length, bytes - at) & ~3);
}
function floats(count: number, scale = 0.01) {
  const values = new Float32Array(count);
  for (let i = 0; i < count; i++) values[i] = (Math.random() - 0.5) * scale;
  return values;
}
async function readBack(encoder: GPUCommandEncoder, source: GPUBuffer, size: number, target?: GPUBuffer): Promise<ArrayBuffer> {
  const bytes = Math.ceil(size / 4) * 4, into = target ?? buffer(bytes, MAP_READ | COPY_DST);
  encoder.copyBufferToBuffer(source, 0, into, 0, bytes);
  shared.device.queue.submit([encoder.finish()]);
  await into.mapAsync(MAP_READ);
  const got = into.getMappedRange(0, bytes).slice(0);
  into.unmap();
  if (!target) into.destroy();
  return got;
}

// ---- error scopes
async function validated<Made>(fn: () => Made | Promise<Made>): Promise<Made> {
  shared.device.pushErrorScope("validation");
  try {
    return await fn();
  } finally {
    const invalid = await shared.device.popErrorScope();
    if (invalid) throw new Error(invalid.message);
  }
}
async function scoped<Made>(fn: (owned: Owned[]) => Made | Promise<Made>): Promise<Made> {
  const owned: Owned[] = [];
  shared.device.pushErrorScope("out-of-memory");
  shared.device.pushErrorScope("validation");
  let outcome: { ok: true; value: Made } | { ok: false; error: unknown };
  try {
    outcome = { ok: true, value: await fn(owned) };
  } catch (error) {
    outcome = { ok: false, error };
  }
  const invalid = await shared.device.popErrorScope(), outOfMemory = await shared.device.popErrorScope();
  owned.forEach((b) => b.destroy());
  const err = invalid ?? outOfMemory;
  if (err) throw new Error(err.message);
  if (!outcome.ok) throw outcome.error;
  return outcome.value;
}

const pipelineRuntime = {
  getDevice: () => shared.device,
  getWgsl: () => shared.WGSL,
  getGroup: () => shared.GROUP,
  getTile: () => shared.TILE,
  getFeatures: () => shared.features,
  buffer,
  fill,
  floats,
  matrixBytes,
  validated,
};
const { pipelinesFor, promptShaders, matVecShaders, kindOf, quantizer } = createShaderHelpers(pipelineRuntime);
const { matrix, placed, bound, vectors, argmaxOf } = createMatrixHelpers(pipelineRuntime, pipelinesFor);
const { median, paired, interleaved } = createTiming(() => shared.fallback);

export { shared, load, MODELS, layerMatrices, SMALL_PER_LAYER, PROMPT_MODEL, matrixBytes, TERNARY_GROUP, ternaryBytes, gpu, info, STORAGE,
  COPY_DST, COPY_SRC, UNIFORM, MAP_READ, buffer, noise, fill, floats, pipelinesFor, promptShaders, matVecShaders,
  kindOf, quantizer, matrix, placed, bound, vectors, destroyVectors, run, argmaxOf, readBack, median, validated,
  PAIRS, DISPATCH_MS, SUBMISSION_MS, CEILING_GROUPS, FIRST_LOOPS, MOST_LOOPS, MOST_DISPATCHES, GLOBAL_BYTES, middle,
  paired, interleaved, scoped };
