// device-pipelines.ts (T3162.2.3): compute pipeline caches, prompt/matvec shader descriptors, matrix placement/binding,
// vectors, and dispatch helpers split out of src/runtime/benchmark/gpu/device.ts. Zero imports from device.ts.

import { layoutCacheFor } from "../../gpu/pipeline-cache.ts";
import type * as Shaders from "../../shaders.ts";
import type { PromptForm } from "../../shaders/prompt.ts";
import type { Tile } from "../../shaders/prompttiles.ts";
import type { Features } from "../../shaders/key.ts";

// a matrix's [rows, n]; its weights where a check gives them
export type Shape = [rows: number, n: number];
export type Weights = { w: Uint8Array<ArrayBuffer>; s: Float32Array<ArrayBuffer> };
// a dispatch: what run() takes
export type Dispatch = [pipeline: GPUComputePipeline, group: GPUBindGroup | null, x: number, y: number, z?: number];
// the vectors every matrix reads and writes (vectors())
export type Vectors = { x: GPUBuffer; xq: GPUBuffer; xs: GPUBuffer; y: GPUBuffer; tokens: number; xStride: number; yStride: number; step: GPUBuffer };
// what matrix() takes for a shader: one of the worker's own three, or a pipeline of a shader with code of its own
export type Own = { pipeline: GPUComputePipeline; tile?: Tile; rows?: number; packed?: boolean; engine?: boolean };
export type Kind = "widen" | "packed" | "batched" | Own;
// a shader of a prompt (promptShaders()) and of a matrix times a vector (matVecShaders()), as kindOf() takes either
export type PromptShader = { name: string; kind: "batched"; code?: undefined; none?: undefined; tile?: undefined; packed?: undefined; half?: undefined; constants?: undefined } | (PromptForm & { kind?: undefined; rows?: undefined; check?: undefined; engine?: undefined });
export type MatVecShader = { name: string; kind?: "widen" | "packed"; check?: string; none?: string; code?: string; rows?: number; packed?: boolean; engine?: boolean; constants?: undefined; tile?: undefined };
export type Pipelines = { widen: GPUComputePipeline; packed: GPUComputePipeline | null; small: GPUComputePipeline; batched: GPUComputePipeline; argmax: GPUComputePipeline; empty: GPUComputePipeline };
// the weights of a matrix on the GPU (placed()), and a matrix bound (matrix())
export type Placed = { chunks: { w: GPUBuffer; s: GPUBuffer; shape: GPUBuffer; first: number; count: number }[]; owned: GPUBuffer[]; bytes: number };
export type Bound = { dispatches: Dispatch[]; owned: GPUBuffer[]; bytes: number };
export type Placing = { add?: boolean; chunk?: number; ternary?: boolean };

// GPUBufferUsage's values (the name itself is missing where there is no WebGPU)
export const STORAGE = 0x80, COPY_DST = 0x8, COPY_SRC = 0x4, MAP_READ = 0x1, UNIFORM = 0x40;
export const CHUNK_ROWS = 64, TERNARY_GROUP = 128;
export const ternaryBytes = ([rows, n]: Shape) => rows * n / 4 + (rows * n / TERNARY_GROUP) * 4;

export interface PipelineRuntime {
  getDevice(): GPUDevice;
  getWgsl(): typeof Shaders;
  getGroup(): number;
  getTile(): number;
  getFeatures(): Features;
  buffer(bytes: number, usage?: number): GPUBuffer;
  fill(target: GPUBuffer, bytes: number): void;
  floats(count: number, scale?: number): Float32Array<ArrayBuffer>;
  matrixBytes(shape: Shape): number;
  validated<Made>(fn: () => Made | Promise<Made>): Promise<Made>;
}

export const destroyVectors = (io: Vectors) => [io.x, io.xq, io.xs, io.y, io.step].forEach((b) => b.destroy());
export function run(pass: GPUComputePassEncoder, [pipeline, group, x, y, z = 1]: Dispatch) {
  pass.setPipeline(pipeline);
  if (group) pass.setBindGroup(0, group);  // none for the empty dispatch
  pass.dispatchWorkgroups(x, y, z);
}

/** Build cached pipeline and shader-catalog helpers bound to the benchmark GPU worker's runtime. */
export function createShaderHelpers(rt: PipelineRuntime) {
  let pipelines: Pipelines | undefined;
  function pipelinesFor(): Pipelines {
    if (pipelines) return pipelines;
    const device = rt.getDevice(), wgsl = rt.getWgsl();
    const make = (code: string) => device.createComputePipeline({ layout: layoutCacheFor(device).resolveLayout(code), compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
    pipelines = { widen: make(wgsl.WIDEN), packed: rt.getFeatures().packed ? make(wgsl.PACKED) : null, small: make(wgsl.SMALL),
                  batched: make(wgsl.BATCHED), argmax: make(wgsl.ARGMAX), empty: make(wgsl.EMPTY) };
    return pipelines;
  }

  const tiledPipelines = new Map<string, Promise<GPUComputePipeline>>();
  function promptShaders(): PromptShader[] {
    const { maxComputeWorkgroupStorageSize: memory, maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupSizeX } = rt.getDevice().limits;
    const features = rt.getFeatures();
    return [{ name: "batched (T135)", kind: "batched" }, ...rt.getWgsl().promptForms({ half: features.half,
      subgroups: features.shuffles, packed: features.packed, memory, threads: Math.min(maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupSizeX) })];
  }

  function matVecShaders(): MatVecShader[] {
    const features = rt.getFeatures(), wgsl = rt.getWgsl();
    const noPacked = features.packed ? undefined : "no packed int8 dot here";
    const subgroups = features.shuffles;
    const noSubgroupId = features.subgroups ? undefined : "no subgroup_id in this WGSL";
    const shaders: MatVecShader[] = [{ name: "widened (T134)", kind: "widen", check: "widen" },
      { name: "packed int8 (T134)", kind: "packed", check: "packed", none: noPacked }];
    for (const isPacked of [false, true]) {
      for (const withSubgroups of subgroups ? [false, true] : [false]) {
        const rows = wgsl.MUL_MAT_VEC_ROWS, which = `${rows} rows${withSubgroups ? ", subgroups" : ""}`;
        shaders.push(isPacked
          ? { name: `llama.cpp MMVQ, ${which}`, code: wgsl.mulMatVec({ subgroups: withSubgroups }), rows, packed: true,
              none: noPacked || (withSubgroups && noSubgroupId) || undefined }
          : { name: `llama.cpp mul_mat_vec (engine), ${which}`, code: wgsl.fusedMatVec({ input: "plain", output: "write", subgroups: withSubgroups }),
              rows, packed: false, engine: true, none: (withSubgroups && noSubgroupId) || undefined });
      }
    }
    shaders.push({ name: `ORT MatMulNBits, ${wgsl.ORT_MATVEC_ROWS} rows`, code: wgsl.ortMatVec, rows: wgsl.ORT_MATVEC_ROWS, packed: false });
    shaders.push({ name: `ORT DP4A small M (engine), ${wgsl.ORT_DP4A_MATVEC_ROWS} rows`, code: wgsl.fusedDp4aMatVec({ output: "write", weights: "int8" }),
      rows: wgsl.ORT_DP4A_MATVEC_ROWS, packed: true, engine: true, none: noPacked });
    return shaders;
  }

  async function kindOf(shader: PromptShader | MatVecShader): Promise<Kind | undefined> {
    const code = shader.code;
    if (!code) return shader.kind;
    if (!tiledPipelines.has(shader.name)) {
      const device = rt.getDevice();
      tiledPipelines.set(shader.name, rt.validated(() => device.createComputePipelineAsync({ layout: layoutCacheFor(device).resolveLayout(code),
        compute: { module: device.createShaderModule({ code }), entryPoint: "main", constants: shader.constants } })));
    }
    const pending = tiledPipelines.get(shader.name);
    if (!pending) throw new Error(`missing tiled pipeline: ${shader.name}`);
    return { pipeline: await pending, tile: shader.tile, rows: shader.rows, packed: shader.packed, engine: shader.engine };
  }

  let quantizePipeline: GPUComputePipeline | undefined;
  function quantizer(io: Vectors, n: number): { dispatch: Dispatch; owned: GPUBuffer[] } {
    const device = rt.getDevice(), wgsl = rt.getWgsl();
    quantizePipeline ??= device.createComputePipeline({ layout: layoutCacheFor(device).resolveLayout(wgsl.QUANTIZE), compute: { module: device.createShaderModule({ code: wgsl.QUANTIZE }), entryPoint: "main" } });
    const shape = rt.buffer(16, UNIFORM | COPY_DST);
    device.queue.writeBuffer(shape, 0, new Uint32Array([n, io.xStride, 0, 0]));
    const group = device.createBindGroup({ layout: quantizePipeline.getBindGroupLayout(0),
      entries: [io.x, io.xq, io.xs, shape, io.step].map((b, binding) => ({ binding, resource: { buffer: b } })) });
    return { dispatch: [quantizePipeline, group, Math.ceil(n / rt.getGroup() / 64), io.tokens, 1], owned: [shape] };
  }

  return { pipelinesFor, promptShaders, matVecShaders, kindOf, quantizer };
}

/** Build matrix placement, binding, vector allocation, and argmax dispatch helpers. */
export function createMatrixHelpers(rt: PipelineRuntime, pipelinesFor: () => Pipelines) {
  function placed([rows, n]: Shape, io: Vectors, data?: Weights, { add = false, chunk, ternary = false }: Placing = {}): Placed {
    const device = rt.getDevice();
    const words = n / 4, perRow = n / rt.getGroup(), rowBytes = ternary ? n / 4 : n, scales = ternary ? n / TERNARY_GROUP : perRow;
    const fit = Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / rowBytes);
    const most = chunk ?? (fit >= rows ? rows : Math.max(CHUNK_ROWS, Math.floor(fit / CHUNK_ROWS) * CHUNK_ROWS));
    const chunks: Placed["chunks"] = [], owned: GPUBuffer[] = [];
    for (let first = 0; first < rows; first += most) {
      const count = Math.min(most, rows - first);
      const w = rt.buffer(count * rowBytes), s = rt.buffer(count * scales * 4), shape = rt.buffer(48, UNIFORM | COPY_DST);
      owned.push(w, s, shape);
      if (data) {
        device.queue.writeBuffer(w, 0, data.w, first * rowBytes, count * rowBytes);
        device.queue.writeBuffer(s, 0, data.s, first * scales, count * scales);
      } else {
        rt.fill(w, count * rowBytes);
        device.queue.writeBuffer(s, 0, rt.floats(count * scales, 0.002));
      }
      device.queue.writeBuffer(shape, 0, new Uint32Array([count, words, perRow, first, io.xStride ?? 0, io.yStride ?? 0, add ? 1 : 0, 0, 0, 0, 0, 0]));
      chunks.push({ w, s, shape, first, count });
    }
    return { chunks, owned, bytes: ternary ? ternaryBytes([rows, n]) : rt.matrixBytes([rows, n]) };
  }

  function bound({ chunks }: Pick<Placed, "chunks">, io: Vectors, kind: Kind = "widen"): { dispatches: Dispatch[] } {
    const device = rt.getDevice();
    const own = typeof kind === "object", tiled = own && Boolean(kind.tile), matVec = own && Boolean(kind.rows), engine = own && Boolean(kind.engine);
    const { widen, packed: packedPipeline, batched } = pipelinesFor();
    const pipeline = own ? kind.pipeline : { widen, packed: packedPipeline, batched }[kind];
    if (!pipeline) throw new Error("missing GPU pipeline");
    const quantized = own ? kind.packed : kind === "packed";
    const dispatches: Dispatch[] = [];
    for (const { w, s, shape, first, count } of chunks) {
      const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: w } }, { binding: 1, resource: { buffer: s } },
        { binding: 2, resource: { buffer: quantized ? io.xq : io.x } }];
      if (engine) {
        const align = device.limits.minStorageBufferOffsetAlignment;
        if ((first * 4) % align) throw new Error(`a chunk from row ${first}: the engine's output is bound there, and this device binds at multiples of ${align} bytes`);
        entries.push({ binding: 3, resource: { buffer: shape } }, { binding: 5, resource: { buffer: io.y, offset: first * 4 } });
        if (quantized) entries.push({ binding: 4, resource: { buffer: io.xs } });
      } else {
        entries.push({ binding: 3, resource: { buffer: io.y } }, { binding: 4, resource: { buffer: shape } });
      }
      if (kind === "packed" || (matVec && quantized && !engine)) entries.push({ binding: 5, resource: { buffer: io.xs } });
      if (kind === "batched" || tiled) entries.push({ binding: 5, resource: { buffer: io.step } });
      if (tiled && quantized) entries.push({ binding: 6, resource: { buffer: io.xs } });
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      if (tiled) {
        const tile = kind.tile;
        const tiles = tile ? Math.ceil(count / tile.rows) * Math.ceil(io.tokens / tile.tokens) : 0;
        const across = Math.min(tiles, device.limits.maxComputeWorkgroupsPerDimension);
        dispatches.push([pipeline, group, across, Math.ceil(tiles / across)]);
      } else if (matVec) {
        const groups = Math.ceil(count / (kind.rows ?? 1)), across = Math.min(groups, device.limits.maxComputeWorkgroupsPerDimension);
        dispatches.push([pipeline, group, across, Math.ceil(groups / across)]);
      } else {
        const across = Math.min(count, device.limits.maxComputeWorkgroupsPerDimension);
        dispatches.push([pipeline, group, across, Math.ceil(count / across), kind === "batched" ? Math.ceil(io.tokens / rt.getTile()) : 1]);
      }
    }
    return { dispatches };
  }

  function matrix([rows, n]: Shape, io: Vectors, kind: Kind = "widen", data?: Weights, { add = false, chunk, ternary = false }: Placing = {}): Bound {
    const held = placed([rows, n], io, data, { add, chunk, ternary });
    return { ...bound(held, io, kind), owned: held.owned, bytes: held.bytes };
  }

  function vectors(longest: number, most: number, tokens = 1): Vectors {
    const device = rt.getDevice(), group = rt.getGroup();
    const io: Vectors = { x: rt.buffer(tokens * longest * 4), xq: rt.buffer(tokens * longest, STORAGE | COPY_DST | COPY_SRC),
                 xs: rt.buffer(tokens * (longest / group) * 4, STORAGE | COPY_DST | COPY_SRC),
                 y: rt.buffer(tokens * most * 4 + 16, STORAGE | COPY_DST | COPY_SRC), tokens, xStride: longest, yStride: most,
                 step: rt.buffer(16, UNIFORM | COPY_DST) };
    device.queue.writeBuffer(io.step, 0, new Uint32Array([tokens, 0, 0, 0]));
    device.queue.writeBuffer(io.x, 0, rt.floats(tokens * longest, 2));
    rt.fill(io.xq, tokens * longest);
    device.queue.writeBuffer(io.xs, 0, rt.floats(tokens * (longest / group), 0.1));
    return io;
  }

  function argmaxOf(io: Vectors, vocab: number): { dispatch: Dispatch; chosen: GPUBuffer; owned: GPUBuffer[] } {
    const device = rt.getDevice();
    const { argmax } = pipelinesFor();
    const chosen = rt.buffer(16, STORAGE | COPY_SRC), count = rt.buffer(16, UNIFORM | COPY_DST);
    device.queue.writeBuffer(count, 0, new Uint32Array([vocab, 0, 0, 0]));
    const group = device.createBindGroup({ layout: argmax.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: io.y } },
      { binding: 1, resource: { buffer: chosen } }, { binding: 2, resource: { buffer: count } }] });
    return { dispatch: [argmax, group, 1, 1], chosen, owned: [chosen, count] };
  }

  return { matrix, placed, bound, vectors, argmaxOf };
}
