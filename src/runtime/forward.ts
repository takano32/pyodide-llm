// forward.ts (T93): one token's forward pass in JavaScript, on the SIMD kernels of kernels/*.ts, on a WebAssembly
// memory of its own that holds the weights. Python (llm.Llama with external=) still reads the header, says
// where every tensor is, tokenizes, samples and runs the generation loop; this file does what the engine's kernel_forward()
// did until T93 retired it, in the same order with the same kernels. What it saves is the Python between the
// kernel calls (about 100 per token): 1.15 to 1.26 times the speed on int8 (T93, stage 1a).
//
// A plain ES module: the worker imports it, and so does Node (tests/smoke.ts).
//
//   const kernels = compileKernels(plainBytes, relaxedBytes);   // simdkernel_plain.wasm, simdkernel_relaxed_plain.wasm
//   const { memory, base } = weightsMemory(size);              // then write the checkpoint at base
//   const outside = external({ memory, base, size, kernels }); // what Llama(external=) takes

// T349: this file is the window of the forward pass: compileKernels(), external(), and every name it exported as one
// file. The rest is in the modules of forward/: engine.ts (createForward(): one model's forward pass), threads.ts (its
// software threads and the search for their number), gpuside.ts (its GPU's side), choice.ts (the GPU or the CPU, and
// its times), paths.ts (what /benchmark/ times of the page's path), memory.ts (the memory a model takes) and alone.ts
// (a model on the GPU alone). Each is a static import, as jobs.ts is: a bundler links them into
// one file (T367.3).
import { BATCH } from "./jobs.ts";
export { BATCH };
import { GPU_END_MS, GPU_BLOCK } from "./forward/choice.ts";
import { timePrompts, timedCell, SEARCH_SECONDS, endSearch } from "./forward/paths.ts";
import { memory64, footprint, moeOffloadResidentBytes, keysInHalf, needsWide, pastWide, longestFitting, automaticDtype, growMemory, weightsMemory, takesBlocks, KV_Q8_THRESHOLDS, kvBytesForMode, hybridKvMemoryBytes, shouldUseKvQ8_0, WASM32_HEAP_LIMIT_2G, WASM32_HEAP_LIMIT_4G, WASM32_SAFETY_HEADROOM, checkWasm32HeapFit, WASM64_HEAP_LIMIT, WASM64_RAM_WARN_RATIO, WASM64_RAM_CRITICAL_RATIO, WASM64_MIN_OS_RESERVE, checkWasm64MemoryPressure } from "./forward/memory.ts";
export type { KvCacheMode, KvQ8Decision, KvQ8PolicyInput, KvQ8Thresholds, Wasm32FitStatus, Wasm32FitOptions, Wasm32FitResult, Wasm64PressureLevel, Wasm64PressureOptions, Wasm64PressureResult } from "./forward/memory.ts";
import { aloneTakes, gpuBytes, gpuHoles, placer, weightsPlace, formatPlacementTelemetry, layerWeightsOf, USAGE_UNKNOWN, aloneVerdict, aloneHolds,
  keyKindOf, gpuOnlyUnfit, blocksForm, GPU_ALONE } from "./forward/alone.ts";
import { gpuOnlyWeights, gpuOnlyPlan, gpuOnlyFlowBytes, measureGpuOnlyPeakRamSavings } from "./forward/aloneplan.ts";
import { createForward } from "./forward/engine.ts";
import { LAYER_KINDS } from "./forward/kinds.ts";
import { tableHole } from "./forward/perlayer.ts";
import { aggregateKeyBlocksCpu, selectSparseBlocksCpu, sparseAttentionCpu, SPARSE_ATTN_GPU_THRESHOLDS, shouldUseSparseAttnGpu } from "./forward/sparse-attn.ts";
export type { SparseAttnGpuThresholds, SparseAttnRouteDecision, SparseAttnRouteOptions } from "./forward/sparse-attn.ts";
import { computeResidualGatesCpu, gatedResidualReadCpu, gatedResidualWriteCpu, hyperConnectionMixCpu, hyperConnectionCombineCpu } from "./forward/gated-residual.ts";
import { NgramPleReader, ngramBucket, pleRowStride, dequantizePleRow } from "./forward/ngram-ple.ts";
import { ergoRouteCpu, ergoMoeLayerCpu, ergoPerDimResidualAddCpu } from "./forward/ergo.ts";
import { ExpertLruCache, recommendExpertSlots } from "./forward/expert-cache.ts";
import { nopeTemperatureScale, chunkedAttentionStart, Llama4KvCacheCpu, llama4LayerForwardStepCpu, llama4ForwardStepCpu } from "./forward/llama4.ts";
import { defaultGemvCpu, MlaCompressedCacheCpu, mlaForwardStepCpu } from "./forward/mla.ts";
import { estimateRwkv7Memory, canRewindRwkv7Position, Rwkv7StateCpu, defaultRwkv7WkvCpu, rwkv7ForwardStepCpu } from "./forward/rwkv7.ts";
import type { Blocks, Compiled, Engine, Made } from "./forward/engine.ts";
import type { Plan } from "./contracts/plan.ts";
import type { Rows } from "./forward/perlayer.ts";
// (T368.4) the types of what this window hands out, for the worker, which reads the module's own through
// `import type * as Forward from "../forward.ts"`
export type { Blocks, Compiled, Engine, ErgoWeights, ForwardExtensions, GatedResidualWeights, Made, SparseAttnHook, Trying, Mamba2ExtensionConfig, Mamba2LayerWeights, LightningAttnExtensionConfig, LightningAttnLayerWeights, CrossAttentionExtensionConfig, CrossAttentionLayerWeights } from "./forward/engine.ts";
export type { Bound, CacheView, ForwardBackend, Ids } from "./forward/backend.ts";
export type { Core, Kind, Kinds, Layers, Room, Step } from "./forward/kinds.ts";
export type { Cache } from "./forward/cache.ts";
export type { Footprint, Header, Memory } from "./forward/memory.ts";
export type { Adapter, Direct, GpuForm, Hole, Place } from "./forward/alone.ts";
export type { GpuOnlyWeights } from "./forward/aloneplan.ts";
export type { Chosen, GpuWorker, Side } from "./forward/gpuside.ts";
export type { Spawn, Thread } from "./forward/threads.ts";
export type { Rows } from "./forward/perlayer.ts";
export type { CachedExpertAddrs, ExpertCacheStats, ExpertIndexEntry, ExpertReader, ExpertSpan } from "./forward/expert-cache.ts";
// What Python's Llama(external=) takes (external()): engine is there once Python called start(plan). The plan comes as
// Python's dict (a PyProxy, which toJs() makes an object of) or, from the tests, as the object
export type Outside = { size: number; read(offset: number, length: number): Uint8Array; start(plan: Handed): Engine; engine?: Engine };
type Handed = Plan & { toJs?(options: { dict_converter: typeof Object.fromEntries }): Plan };
// (T641.10: only the names the worker, the page's and the benchmark's code read; a test reads the rest of a part from
// the part, forward/choice.ts, paths.ts, memory.ts, alone.ts)
export { GPU_END_MS, GPU_BLOCK, timePrompts, timedCell, SEARCH_SECONDS, endSearch, memory64, footprint, moeOffloadResidentBytes, keysInHalf, KV_Q8_THRESHOLDS, kvBytesForMode, hybridKvMemoryBytes, shouldUseKvQ8_0, WASM32_HEAP_LIMIT_2G, WASM32_HEAP_LIMIT_4G, WASM32_SAFETY_HEADROOM, checkWasm32HeapFit, WASM64_HEAP_LIMIT, WASM64_RAM_WARN_RATIO, WASM64_RAM_CRITICAL_RATIO, WASM64_MIN_OS_RESERVE, checkWasm64MemoryPressure,
  aloneTakes, gpuBytes, gpuHoles, placer, weightsPlace, formatPlacementTelemetry, layerWeightsOf, USAGE_UNKNOWN, aloneVerdict, aloneHolds,
  keyKindOf, gpuOnlyUnfit, gpuOnlyWeights, gpuOnlyPlan, gpuOnlyFlowBytes, measureGpuOnlyPeakRamSavings, blocksForm, needsWide, pastWide, longestFitting, automaticDtype, growMemory, weightsMemory,
  createForward, LAYER_KINDS, takesBlocks, tableHole, aggregateKeyBlocksCpu, selectSparseBlocksCpu, sparseAttentionCpu, SPARSE_ATTN_GPU_THRESHOLDS, shouldUseSparseAttnGpu, computeResidualGatesCpu, gatedResidualReadCpu, gatedResidualWriteCpu, hyperConnectionMixCpu, hyperConnectionCombineCpu, NgramPleReader, ngramBucket, pleRowStride, dequantizePleRow, ergoRouteCpu, ergoMoeLayerCpu, ergoPerDimResidualAddCpu, ExpertLruCache, recommendExpertSlots, nopeTemperatureScale, chunkedAttentionStart, Llama4KvCacheCpu, llama4LayerForwardStepCpu, llama4ForwardStepCpu, defaultGemvCpu, MlaCompressedCacheCpu, mlaForwardStepCpu, estimateRwkv7Memory, canRewindRwkv7Position, Rwkv7StateCpu, defaultRwkv7WkvCpu, rwkv7ForwardStepCpu };
// T329.2.2: a model whose table of every layer's inputs is not in the memory (tableHole(): one stretch of the
// checkpoint), which holds the rest packed without it (stored bytes), a tensor at place(its offset in the checkpoint);
// rows reads the table's from where the checkpoint is kept (perlayer.ts's Rows)
export type Apart = { place(offset: number): number; stored: number; rows: Rows };

/** The kernels as WebAssembly modules. The relaxed one fails to compile where relaxed SIMD is missing (Safari):
 * then int8 runs on matmul_q8. wide (T101): the build for a 64-bit memory (simdkernel_*64.wasm). */
export function compileKernels(plain: BufferSource, relaxed?: BufferSource | null, wide = false): Compiled {
  let relaxedModule: WebAssembly.Module | null = null;
  try {
    relaxedModule = relaxed ? new WebAssembly.Module(relaxed) : null;
  } catch {
    relaxedModule = null;
  }
  return { plain: new WebAssembly.Module(plain), relaxed: relaxedModule, wide };
}

/** T363.5: the kernels of llama.cpp's blocks of one build (blockkernel_<kind>.wasm, blockkernel_relaxed_<kind>.wasm) as
 * modules: what a Compiled of the same build has as its blocks, for a model with such rows. The relaxed one is null
 * where relaxed SIMD is missing, as compileKernels()'s. */
export function compileBlocks(plain: BufferSource, relaxed?: BufferSource | null): Blocks {
  const compiled = compileKernels(plain, relaxed);
  return { plain: compiled.plain, relaxed: compiled.relaxed };
}

/** What Llama(external=) takes: the size of the checkpoint, read() for the few bytes Python looks at itself, and
 * start(plan), which builds the forward pass. */
/** T156 direct ({ place, stored, onLost }, gpuOnlyWeights()): the layers' matrices are on the GPU alone, memory holds
 * the rest of the checkpoint (stored bytes) packed without them, a tensor at place(its offset in the checkpoint);
 * onLost(why) is told where the GPU stops (the model has to be loaded again on the CPU). */
export function external({ memory, base, size, kernels, spawn, gpu, gpuRoom, deviceMemory, maxBufferSize, gpuRemembered, gpuForce, halfKeys, direct, trying, apart, oneThread, extensions }:
  Omit<Made, "plan" | "wrap" | "stalledMs" | "clock" | "kinds" | "rows"> & { apart?: Apart }) {
  if (!Number.isFinite(base) || base < 0 || !Number.isFinite(size) || size < 0) {
    throw new Error(`external checkpoint bounds must be non-negative and finite (base=${base}, size=${size})`);
  }
  const place = direct?.place ?? apart?.place ?? ((offset: number) => offset);
  const outside: Outside = {
    size,
    read: (offset, length) => {
      if (!Number.isInteger(offset) || offset < 0 || !Number.isInteger(length) || length < 0) {
        throw new Error(`external.read bounds must be non-negative integers (offset=${offset}, length=${length})`);
      }
      const mapped = base + place(offset);
      if (mapped < 0 || mapped + length > memory.buffer.byteLength) {
        throw new Error(`external.read out of memory bounds (mapped=${mapped}, length=${length}, byteLength=${memory.buffer.byteLength})`);
      }
      return new Uint8Array(memory.buffer, mapped, length).slice();
    },
    start: (plan) => {
      plan = plan.toJs ? plan.toJs({ dict_converter: Object.fromEntries }) : plan;
      // (T156: every tensor but those on the GPU alone where it is in memory; those keep their offsets in the
      // checkpoint, which only the GPU's worker reads)
      if (direct) {
        // (T477: the entries `as const`, tuples, which Object.fromEntries types; an array of two it reads as any)
        // (T334.3: and the table of every layer's inputs where it stays in the file, whose rows direct.rows reads by their
        // offsets there, as apart.rows does below)
        const GPU_ALONE_SET = new Set<string>(GPU_ALONE);
        const kept = (name: string) => GPU_ALONE_SET.has(name) || (Boolean(direct.rows) && name === "per_layer_table");
        const isTensorKey = (k: string): k is keyof Plan["tensors"] => k in plan.tensors;
        const next: Plan["tensors"] = {};
        for (const [name, t] of Object.entries(plan.tensors)) {
          if (isTensorKey(name)) {
            next[name] = kept(name) ? t : { ...t, offset: place(t.offset), ...(t.scales ? { scales: place(t.scales) } : {}) };
          }
        }
        plan.tensors = next;
      }
      // (T329.2.2: every tensor where it is in memory; the table of every layer's inputs is the hole, whose offsets
      // place() leaves as they are in the checkpoint, which only apart.rows reads)
      if (apart) {
        const isTensorKey = (k: string): k is keyof Plan["tensors"] => k in plan.tensors;
        const next: Plan["tensors"] = {};
        for (const [name, t] of Object.entries(plan.tensors)) {
          if (isTensorKey(name)) {
            next[name] = { ...t, offset: place(t.offset), ...(t.scales ? { scales: place(t.scales) } : {}),
              ...(t.layers ? { layers: t.layers.map((part) => ({ ...part, offset: place(part.offset), ...(part.scales ? { scales: place(part.scales) } : {}) })) } : {}) };
          }
        }
        plan.tensors = next;
      }
      outside.engine = createForward({ memory, base, size: direct ? direct.stored : apart ? apart.stored : size, kernels, spawn, gpu, gpuRoom,
        deviceMemory, maxBufferSize, gpuRemembered, gpuForce, halfKeys, direct, trying, plan, rows: apart?.rows ?? direct?.rows, oneThread, extensions });
      return outside.engine;
    },
  };
  return outside;
}

/** T911.1.3: public helper invoking `engine.forwardManyLogits()` with CPU fallback when unavailable. */
export function forwardManyLogits(engine: Pick<Engine, "forward" | "logits"> & Partial<Pick<Engine, "forwardManyLogits">>, tokens: readonly number[] | Int32Array | Uint32Array, pos = 0, out?: Float32Array): Float32Array {
  if (!Number.isInteger(pos) || pos < 0) {
    throw new Error(`forwardManyLogits pos must be a non-negative integer, got ${pos}`);
  }
  if (typeof engine.forwardManyLogits === "function") {
    return engine.forwardManyLogits(tokens, pos, out);
  }
  const vocab = engine.logits().length;
  const needed = tokens.length * vocab;
  if (out && out.length < needed) {
    throw new Error(`forwardManyLogits output buffer too small (${out.length} < ${needed})`);
  }
  const dest = out ?? new Float32Array(needed);
  for (let i = 0; i < tokens.length; i++) {
    engine.forward(tokens[i] ?? 0, pos + i, true);
    dest.set(engine.logits(), i * vocab);
  }
  return dest;
}
