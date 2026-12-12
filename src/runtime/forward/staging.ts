// forward/staging.ts (T502.2): the keys and values the GPU's worker put into the staging place of the shared memory
// (T147: float16, [keys, values][layer][GPU_BLOCK positions]), looked at (T243) and written into the cache (cache.ts).
// createForward() (engine.ts) makes it once, where the GPU may take its blocks. A module of src/runtime/forward.ts.

import type { Kernels } from "../jobs.ts";
import type { Cache } from "./cache.ts";
import { GPU_BLOCK } from "./choice.ts";

export type StagingKernels = Pick<Kernels, "finite_f16">;
export type StagingCache = Pick<
  Cache,
  "capacity" | "keys" | "values" | "written" | "ring" | "width" | "row" | "offset" | "index" | "putHalves"
>;

function requireNonNegativeInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`${name} must be a non-negative integer, got ${value}.`);
  }
  return value;
}

function requirePositiveInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer, got ${value}.`);
  }
  return value;
}

/** staging: the place's address (0: none); attending: the layers that keep keys and values in the cache (in the cache's
 * order); kvDim: a position's keys of a layer */
export function stagingReader({
  k,
  cache,
  staging,
  attending,
  kvDim,
}: {
  k: StagingKernels;
  cache: StagingCache;
  staging: number;
  attending: number;
  kvDim: number;
}) {
  requireNonNegativeInt(staging, "staging");
  requireNonNegativeInt(attending, "attending");
  requireNonNegativeInt(kvDim, "kvDim");

  const layerStride = GPU_BLOCK * kvDim * 2;

  function validateWidth(layer: number): number {
    const width = cache.width(layer);
    requireNonNegativeInt(width, `cache.width(${layer})`);
    if (width > kvDim) {
      throw new Error(`Layer ${layer} width (${width}) exceeds staging kvDim (${kvDim}).`);
    }
    return width;
  }

  // T147: the keys and values of count positions from pos that the GPU's worker put into staging (float16, [keys,
  // values][layer][GPU_BLOCK positions]), into the cache
  // (T545: by the cache's places, the attending layers in order: every layer where every layer attends; and the
  // staging place lays out as many)
  function fromStaging(pos: number, count: number): void {
    requireNonNegativeInt(pos, "pos");
    requireNonNegativeInt(count, "count");
    if (count > GPU_BLOCK) {
      throw new Error(`count (${count}) exceeds GPU_BLOCK (${GPU_BLOCK}).`);
    }
    if (count === 0 || attending === 0) return;
    if (staging === 0) {
      throw new Error("Staging buffer is not allocated (staging === 0).");
    }

    const { capacity } = cache;
    requireNonNegativeInt(capacity, "cache.capacity");

    // Pre-validate all attending layers before mutating cache.written() or any cache memory.
    const widths: number[] = [];
    for (let l = 0; l < attending; l++) {
      const width = validateWidth(l);
      widths.push(width);
      if (width === 0) continue;
      const ring = cache.ring(l);
      if (ring) {
        requirePositiveInt(ring.size, `ring[${l}].size`);
        requireNonNegativeInt(ring.row, `ring[${l}].row`);
      } else {
        if (pos + count > capacity) {
          throw new Error(`Staging write range [${pos}, ${pos + count}) exceeds cache capacity (${capacity}).`);
        }
        requireNonNegativeInt(cache.row(l), `cache.row(${l})`);
        requireNonNegativeInt(cache.index(l), `cache.index(${l})`);
      }
    }

    cache.written(pos); // (T244)
    for (let l = 0; l < attending; l++) {
      const width = widths[l];
      if (width === 0) continue;
      // T261.4: a layer whose window a ring holds (T510.1): each position at its two places there, and the ring told of
      // the positions written, as the layer itself tells it (attention.ts: a run that would go back past what the ring
      // still holds is refused there)
      const ring = cache.ring(l);
      if (ring) {
        const twice = ring.size * ring.row;
        // (T334.1: a position's of its own width, a Gemma 4's narrow layers')
        for (let t = 0; t < count; t++) {
          const slot = ((pos + t) % ring.size) * ring.row;
          const key = staging + l * layerStride + t * width * 2;
          const value = staging + (attending + l) * layerStride + t * width * 2;
          cache.putHalves(ring.keys + slot, ring.values + slot, key, value, width);
          cache.putHalves(ring.keys + slot + twice, ring.values + slot + twice, key, value, width);
        }
        ring.latest = pos === 0 ? count - 1 : Math.max(ring.latest, pos + count - 1);
        continue;
      }
      // (a layer's block among those that keep every position: l * KV a position in, where no ring is; T334.1: or of its
      // own row, and none of a layer that reads another's keys and values: a Gemma 4's)
      const row = cache.row(l);
      const offset = capacity * cache.offset(cache.index(l));
      const layerKeys = cache.keys + offset;
      const layerValues = cache.values + offset;
      for (let t = 0; t < count; t++) {
        cache.putHalves(
          layerKeys + (pos + t) * row,
          layerValues + (pos + t) * row,
          staging + l * layerStride + t * width * 2,
          staging + (attending + l) * layerStride + t * width * 2,
          width,
        );
      }
    }
  }

  // T243: whether the keys and values of count positions in staging are all finite numbers. The CPU's readers of a
  // float16 (the kernels' halves4, and so from_f16 and attention_f16) make a finite number of a NaN and of an infinity
  // (65536 and more), so that what a GPU computed wrong would be read from the cache as numbers ever after, by the CPU's
  // steps and its logits (T195 sees nothing then). They are looked at by their bits (finite_f16: the exponent's five)
  // before anything of them is written: one pass of a kernel over what fromStaging reads, none in the attention's loops
  // (T334.1: each layer's of its own width, none of a layer that reads another's)
  function stagingFinite(count: number): boolean {
    requireNonNegativeInt(count, "count");
    if (count > GPU_BLOCK) {
      throw new Error(`count (${count}) exceeds GPU_BLOCK (${GPU_BLOCK}).`);
    }
    if (count === 0 || attending === 0) return true;
    if (staging === 0) {
      throw new Error("Staging buffer is not allocated (staging === 0).");
    }
    for (let part = 0; part < 2 * attending; part++) {
      const width = validateWidth(part % attending);
      if (width > 0 && !k.finite_f16(staging + part * layerStride, count * width)) return false;
    }
    return true;
  }

  return { fromStaging, stagingFinite };
}
