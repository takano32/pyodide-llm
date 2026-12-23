// src/runtime/gpu/hybrid-ffn.ts (T3175.2): WebGPU Attention <-> Wasm64 CPU FFN hybrid execution helpers.
//
// When `--cpu-ffn` (cpuFfnLayers) offloads FFN weights of selected layers to Wasm64 RAM,
// `aloneplan.ts` / `gpusidehelpers.ts` mark those layers with `Matrix.at[l] === -1` (or omit
// `w1`/`w2`/`w3` entirely when all layers are offloaded). This module detects CPU-FFN layers,
// partitions a forward pass into contiguous GPU-full and interleaved GPU-attention / CPU-FFN
// segments, and provides the GPU<->CPU hidden-state transfer bridge and segment orchestrator.

import { COPY_DST, COPY_SRC, MAP_READ } from "./device.ts";
import type { Matrices } from "../contracts/gpu/protocol.ts";

/** Ordered execution segment produced by `splitHybridSegments`. */
export type HybridSegment =
  | { readonly kind: "gpu-full"; readonly from: number; readonly to: number }
  | { readonly kind: "gpu-attn-only"; readonly layer: number }
  | { readonly kind: "cpu-ffn"; readonly layer: number };

/** Return true when layer `l`'s FFN weights are excluded from GPU buffers (CPU-FFN offload). */
export function isCpuFfnLayer(matrices: Matrices, l: number, isDouble = false): boolean {
  const key = isDouble && matrices.w1_double ? "w1_double" : "w1";
  const spec = matrices[key];
  if (!spec) {
    // MoE models use moe_w1 instead of dense w1; only treat missing w1 as CPU-FFN when moe_w1 is also absent.
    return !matrices.moe_w1;
  }
  if (!spec.at) return false;
  const slot = spec.at[l];
  return slot !== undefined && slot < 0;
}

/** Enumerate all layer indices `[0, totalLayers)` whose FFN is offloaded to CPU. */
export function listCpuFfnLayers(
  totalLayers: number,
  matrices: Matrices,
  shapes?: readonly { readonly double?: boolean }[],
): number[] {
  const out: number[] = [];
  for (let l = 0; l < totalLayers; l++) {
    if (isCpuFfnLayer(matrices, l, shapes?.[l]?.double ?? false)) out.push(l);
  }
  return out;
}

/**
 * Partition `[0, totalLayers)` into ordered execution segments:
 * - Contiguous non-offloaded layers collapse into a single `gpu-full` range `[from, to)`.
 * - Each CPU-FFN layer `l` emits `gpu-attn-only` followed by `cpu-ffn` so attention runs on
 *   WebGPU (keeping KV cache on GPU) and FFN runs on Wasm64 CPU/RAM.
 */
export function splitHybridSegments(totalLayers: number, cpuFfnLayers: readonly number[]): HybridSegment[] {
  if (!Number.isInteger(totalLayers) || totalLayers < 0) {
    throw new Error(`totalLayers must be a non-negative integer, got ${totalLayers}`);
  }
  const offloaded = new Set<number>();
  for (const l of cpuFfnLayers) {
    if (Number.isInteger(l) && l >= 0 && l < totalLayers) offloaded.add(l);
  }
  const segments: HybridSegment[] = [];
  let runStart = -1;
  for (let l = 0; l < totalLayers; l++) {
    if (offloaded.has(l)) {
      if (runStart >= 0) {
        segments.push({ kind: "gpu-full", from: runStart, to: l });
        runStart = -1;
      }
      segments.push({ kind: "gpu-attn-only", layer: l });
      segments.push({ kind: "cpu-ffn", layer: l });
    } else if (runStart < 0) {
      runStart = l;
    }
  }
  if (runStart >= 0) segments.push({ kind: "gpu-full", from: runStart, to: totalLayers });
  return segments;
}

/** Callbacks for executing a hybrid forward pass across WebGPU and Wasm64 CPU FFN. */
export type HybridForwardHooks<THidden, TLogits> = {
  readonly totalLayers: number;
  readonly cpuFfnLayers: readonly number[];
  readonly embed: () => Promise<THidden> | THidden;
  readonly runGpuFullRange: (from: number, to: number, hidden: THidden) => Promise<THidden> | THidden;
  readonly runGpuAttnOnly: (layer: number, hidden: THidden) => Promise<THidden> | THidden;
  readonly runCpuFfn: (layer: number, hidden: THidden) => Promise<THidden> | THidden;
  readonly runHead: (hidden: THidden) => Promise<TLogits> | TLogits;
};

/**
 * Execute one forward step (prefill block or single decode token) across `splitHybridSegments`:
 * GPU-full layer ranges stay on GPU; CPU-FFN layers execute GPU attention -> CPU FFN -> resume GPU.
 */
export async function executeHybridForward<THidden, TLogits>(
  hooks: HybridForwardHooks<THidden, TLogits>,
): Promise<{ readonly logits: TLogits; readonly segments: readonly HybridSegment[] }> {
  const segments = splitHybridSegments(hooks.totalLayers, hooks.cpuFfnLayers);
  let hidden = await hooks.embed();
  for (const seg of segments) {
    if (seg.kind === "gpu-full") {
      hidden = await hooks.runGpuFullRange(seg.from, seg.to, hidden);
    } else if (seg.kind === "gpu-attn-only") {
      hidden = await hooks.runGpuAttnOnly(seg.layer, hidden);
    } else {
      hidden = await hooks.runCpuFfn(seg.layer, hidden);
    }
  }
  const logits = await hooks.runHead(hidden);
  return { logits, segments };
}

/**
 * WebGPU GPU <-> CPU hidden-state bridge for one CPU-FFN layer:
 * 1. Copies `byteLength` bytes (`count * dim * 4`) from `gpuHiddenBuf` into `stagingReadback`.
 * 2. Maps `stagingReadback`, runs `cpuFfn(hiddenView)` in-place (Wasm64 pre-FFN norm + FFN + residual add).
 * 3. Writes the updated hidden state back to `gpuHiddenBuf` via `device.queue.writeBuffer`.
 */
export async function bridgeGpuHiddenToCpuFfn(params: {
  readonly device: GPUDevice;
  readonly gpuHiddenBuf: GPUBuffer;
  readonly stagingReadback: GPUBuffer;
  readonly byteLength: number;
  readonly cpuFfn: (hidden: Float32Array<ArrayBuffer>) => void | Promise<void>;
}): Promise<void> {
  const { device, gpuHiddenBuf, stagingReadback, byteLength, cpuFfn } = params;
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(gpuHiddenBuf, 0, stagingReadback, 0, byteLength);
  device.queue.submit([encoder.finish()]);
  await stagingReadback.mapAsync(MAP_READ, 0, byteLength);
  let hostCopy: Float32Array<ArrayBuffer>;
  try {
    const mapped = stagingReadback.getMappedRange(0, byteLength);
    hostCopy = new Float32Array(mapped.slice(0));
  } finally {
    stagingReadback.unmap();
  }
  await cpuFfn(hostCopy);
  device.queue.writeBuffer(gpuHiddenBuf, 0, hostCopy);
}

/** Allocate a reusable `MAP_READ | COPY_DST` staging buffer for hybrid GPU->CPU hidden-state readback. */
export function createHiddenReadbackBuffer(device: GPUDevice, maxTokens: number, dim: number): GPUBuffer {
  const byteLength = Math.max(16, maxTokens * dim * 4);
  return device.createBuffer({
    size: byteLength,
    usage: MAP_READ | COPY_DST,
  });
}

/** Usage flags required on `gpuHiddenBuf` so `bridgeGpuHiddenToCpuFfn` can copy out and write back. */
export const HYBRID_HIDDEN_BUFFER_USAGE = COPY_SRC | COPY_DST;
