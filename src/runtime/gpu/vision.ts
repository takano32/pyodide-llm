// src/runtime/gpu/vision.ts (T887.1.1, T887.1.2, T1057): Standalone WebGPU ViT encoder runner
// matching src/python/engine/mmproj.py (Qwen3-VL / Qwen3.5-VL / Qwen4-VL vision tower):
// patch embed + 2D RoPE + bidirectional multi-head attention + GELU FFN + 2x2 Spatial Merger MLP,
// with per-layer progress callback, AbortSignal cancellation, and deterministic VRAM release.

import { VIT_ATTN, VIT_PATCH_EMBED } from "../shaders/vit.ts";
import { layoutCacheFor, withGpuErrorScope } from "./pipeline-cache.ts";
import {
  VIT_LAYER_NORM_WGSL,
  VIT_LINEAR_WGSL,
  VIT_MERGE_HEADS_WGSL,
  VIT_ROPE_SPLIT_WGSL,
  buildVitRope2D,
} from "./vision/shaders.ts";
import type {
  GpuLayerBufs,
  VitConfig,
  VitLayerWeights,
  VitPipelines,
  VitRunOptions,
  VitScratchPool,
  VitWeights,
} from "./vision/shaders.ts";
import {
  allocateVitScratch,
  destroyVitScratch,
  encodePatchEmbed,
  encodeSpatialMerger,
  encodeVitBlock,
} from "./vision/passes.ts";
import type { VitPatchBuffers, VitProjectorBuffers } from "./vision/passes.ts";
import { encodeVitLikeCpu } from "./vision/cpu-ref.ts";

export { buildVitRope2D, encodeVitLikeCpu };
export type { VitConfig, VitLayerWeights, VitRunOptions, VitWeights };

/** Standalone WebGPU ViT encoder runner (patch embed -> N blocks -> post LN -> 2x2 Spatial Merger MLP). */
export class WebGpuVisionRunner {
  readonly config: VitConfig;
  private readonly device: GPUDevice;
  private readonly owned: GPUBuffer[] = [];
  private scratch: VitScratchPool | null = null;
  private scratchAllocations = 0;
  private scratchHits = 0;
  private destroyed = false;
  private readonly pipes: VitPipelines;
  private readonly patchBufs: VitPatchBuffers;
  private readonly hasPosEmbed: boolean;
  private readonly layers: GpuLayerBufs[];
  private readonly projectorBufs: VitProjectorBuffers;

  constructor(device: GPUDevice, weights: VitWeights) {
    this.device = device;
    this.config = weights.config;
    if (!Number.isInteger(weights.config.mergeSize) || weights.config.mergeSize < 1) {
      throw new Error(`WebGpuVisionRunner: invalid mergeSize (${weights.config.mergeSize})`);
    }
    if (!Number.isInteger(weights.config.nLayers) || weights.config.nLayers < 0 || weights.layers.length < weights.config.nLayers) {
      throw new Error(`WebGpuVisionRunner: layers length ${weights.layers.length} < nLayers ${weights.config.nLayers}`);
    }
    const mkPipe = (code: string) =>
      device.createComputePipeline({
        layout: layoutCacheFor(device).resolveLayout(code),
        compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
      });

    try {
      this.pipes = {
        patch: mkPipe(VIT_PATCH_EMBED),
        ln: mkPipe(VIT_LAYER_NORM_WGSL),
        linear: mkPipe(VIT_LINEAR_WGSL),
        ropeSplit: mkPipe(VIT_ROPE_SPLIT_WGSL),
        attn: mkPipe(VIT_ATTN),
        merge: mkPipe(VIT_MERGE_HEADS_WGSL),
      };

      const patchW = this.uploadF32(weights.patchW);
      const patchB = this.uploadF32(weights.patchB);
      this.hasPosEmbed = Boolean(weights.posEmbed && weights.posEmbed.length > 0);
      const posEmbed = this.uploadF32(weights.posEmbed && weights.posEmbed.length > 0 ? weights.posEmbed : new Float32Array(4));
      this.patchBufs = { patchW, patchB, posEmbed };

      this.layers = weights.layers.map((lw) => ({
        ln1W: this.uploadF32(lw.ln1W),
        ln1B: this.uploadF32(lw.ln1B),
        qkvW: this.uploadF32(lw.qkvW),
        qkvB: this.uploadF32(lw.qkvB),
        outW: this.uploadF32(lw.outW),
        outB: this.uploadF32(lw.outB),
        ln2W: this.uploadF32(lw.ln2W),
        ln2B: this.uploadF32(lw.ln2B),
        ffnUpW: this.uploadF32(lw.ffnUpW),
        ffnUpB: this.uploadF32(lw.ffnUpB),
        ffnDownW: this.uploadF32(lw.ffnDownW),
        ffnDownB: this.uploadF32(lw.ffnDownB),
      }));

      this.projectorBufs = {
        postLnW: this.uploadF32(weights.postLnW),
        postLnB: this.uploadF32(weights.postLnB),
        mm0W: this.uploadF32(weights.mm0W),
        mm0B: this.uploadF32(weights.mm0B),
        mm2W: this.uploadF32(weights.mm2W),
        mm2B: this.uploadF32(weights.mm2B),
      };
    } catch (err) {
      // T1057: Guarantee zero leaked GPU weight buffers if partial upload fails (e.g. OOM).
      this.destroy();
      throw err;
    }
  }

  private uploadF32(data: Float32Array): GPUBuffer {
    const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    const buf = this.device.createBuffer({ size, usage: 0x80 | 0x08 }); // STORAGE | COPY_DST
    this.owned.push(buf);
    const copy = new Float32Array(data.length);
    copy.set(data);
    this.device.queue.writeBuffer(buf, 0, copy);
    return buf;
  }

  private writeF32(buf: GPUBuffer, data: Float32Array): void {
    const copy = new Float32Array(data.length);
    copy.set(data);
    this.device.queue.writeBuffer(buf, 0, copy);
  }

  /** T1057: Release pooled intermediate scratch GPU buffers while retaining persistent ViT weights. */
  releaseScratch(): void {
    const s = this.scratch;
    if (!s) return;
    this.scratch = null;
    destroyVitScratch(s);
  }

  /** T908.2.2: Acquire or reuse intermediate tensor GPU scratch buffers keyed by (n, numTokens). */
  private acquireScratch(n: number, numTokens: number, outBytes: number): VitScratchPool {
    if (this.scratch && this.scratch.n === n && this.scratch.numTokens === numTokens && this.scratch.outBytes === outBytes) {
      this.scratchHits += 1;
      return this.scratch;
    }
    this.releaseScratch();
    const allocated = allocateVitScratch(this.device, this.config, this.hasPosEmbed, n, numTokens, outBytes);
    this.scratchAllocations += 1;
    this.scratch = allocated;
    return allocated;
  }

  /** Inspect GPU scratch pool reuse statistics (T908.2.2). */
  poolStats(): { allocations: number; hits: number; pooledBuffers: number } {
    return {
      allocations: this.scratchAllocations,
      hits: this.scratchHits,
      pooledBuffers: this.scratch ? this.scratch.all.length : 0,
    };
  }

  /** Run the full ViT + 2x2 Spatial Merger forward pass on WebGPU and read back [numTokens, projectionDim] f32. */
  async encodePatches(patches: Float32Array, opts: VitRunOptions): Promise<Float32Array> {
    if (this.destroyed) throw new Error("WebGpuVisionRunner has been destroyed");
    opts.signal?.throwIfAborted();
    const { nLayers, headDim, mergeSize, projectionDim, patchDim } = this.config;
    if (!Number.isInteger(opts.gh) || opts.gh < 1 || !Number.isInteger(opts.gw) || opts.gw < 1) {
      throw new Error(`encodePatches: invalid grid dimensions (gh=${opts.gh}, gw=${opts.gw})`);
    }
    if (opts.gh % mergeSize !== 0 || opts.gw % mergeSize !== 0) {
      throw new Error(`encodePatches: grid (${opts.gh}x${opts.gw}) must be divisible by mergeSize (${mergeSize})`);
    }
    const n = opts.gh * opts.gw;
    if (patches.length < n * patchDim) {
      throw new Error(`encodePatches: patches length ${patches.length} < expected ${n * patchDim}`);
    }
    const mergeFactor = mergeSize * mergeSize;
    const numTokens = Math.floor(n / mergeFactor);
    const outBytes = numTokens * projectionDim * 4;
    const { cos, sin } = buildVitRope2D(opts.gh, opts.gw, mergeSize, headDim, opts.ropeTheta ?? 10000);

    try {
      const s = await withGpuErrorScope(this.device, "vision ViT encode", () => {
        const pool = this.acquireScratch(n, numTokens, outBytes);
        this.writeF32(pool.bPatches, patches);
        this.writeF32(pool.bCos, cos);
        this.writeF32(pool.bSin, sin);

        // T908.2.1: Consolidate patch embed + all ViT blocks + post-LN + 2x2 Spatial Merger into
        // a single command encoder submit by default when per-layer progress is not requested.
        const useSingleSubmit = opts.singleSubmit ?? !opts.onProgress;
        if (useSingleSubmit) {
          const enc = this.device.createCommandEncoder();
          encodePatchEmbed(this.device, enc, this.pipes, this.patchBufs, pool, this.config, n);
          for (let i = 0; i < nLayers; i++) {
            encodeVitBlock(this.device, enc, this.pipes, this.layers[i], pool, this.config, n);
          }
          encodeSpatialMerger(this.device, enc, this.pipes, this.projectorBufs, pool, this.config, n, numTokens, outBytes);
          this.device.queue.submit([enc.finish()]);
          opts.onProgress?.(nLayers, nLayers);
        } else {
          // Per-layer submissions (enables responsive progress reporting & AbortSignal cancellation)
          {
            const enc = this.device.createCommandEncoder();
            encodePatchEmbed(this.device, enc, this.pipes, this.patchBufs, pool, this.config, n);
            this.device.queue.submit([enc.finish()]);
          }
          for (let i = 0; i < nLayers; i++) {
            opts.signal?.throwIfAborted();
            const enc = this.device.createCommandEncoder();
            encodeVitBlock(this.device, enc, this.pipes, this.layers[i], pool, this.config, n);
            this.device.queue.submit([enc.finish()]);
            opts.onProgress?.(i + 1, nLayers);
          }
          opts.signal?.throwIfAborted();
          {
            const enc = this.device.createCommandEncoder();
            encodeSpatialMerger(this.device, enc, this.pipes, this.projectorBufs, pool, this.config, n, numTokens, outBytes);
            this.device.queue.submit([enc.finish()]);
          }
        }
        return pool;
      });

      await s.bRead.mapAsync(1); // GPUMapMode.READ
      let result: Float32Array;
      try {
        result = new Float32Array(s.bRead.getMappedRange(0, outBytes).slice(0));
      } finally {
        s.bRead.unmap();
      }
      return result;
    } finally {
      if (opts.releaseScratchAfter) {
        this.releaseScratch();
      }
    }
  }

  /** Destroy all persistent GPU weight buffers and pooled scratch buffers owned by this runner. */
  destroy(): void {
    this.destroyed = true;
    try { this.releaseScratch(); } catch (err) { console.warn(`vision destroy: scratch cleanup failed: ${String(err)}`); }
    for (const buf of this.owned) {
      try { buf.destroy(); } catch (err) { console.warn(`vision destroy: buffer cleanup failed: ${String(err)}`); }
    }
    this.owned.length = 0;
  }
}
