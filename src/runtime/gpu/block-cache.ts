// src/runtime/gpu/block-cache.ts (T890.3.2): KV cache allocation, growth, and CPU<->GPU staging
// transfers for prompt blocks (split from gpu/block.ts).
import type { Cache as Sent } from "../contracts/gpu/protocol.ts";
import { flashParams } from "../shaders/attention.ts";
import { kvQ4_0AttnParams, kvQ4_0CacheLayout, kvQ4_0QuantizeParams } from "../shaders/kv-q4-0.ts";
import type { KvQ4CacheLayout } from "../shaders/kv-q4-0.ts";
import type { Bound, Model, Pass } from "./device.ts";
import {
  COPY_DST,
  COPY_SRC,
  MAP_READ,
  STORAGE,
  bind,
  buffer,
  copyIn,
  held,
  narrowIn,
  uniform,
  widestHead,
} from "./device.ts";
import { attendingOf } from "./kinds.ts";

// the GPU's own keys and values, a buffer a layer each (T545: an attending layer each, by its place), and the bind
// groups that read them
type Kept = {
  capacity: number;
  owned: GPUBuffer[];
  keys: GPUBuffer[];
  values: GPUBuffer[];
  rope: GPUBindGroup[];
  attention: GPUBindGroup[];
};

const requirePositiveInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireNonNegativeInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireCopyAlignment = (value: number, label: string): number => {
  const n = requireNonNegativeInt(value, label);
  if (n % 4 !== 0) {
    throw new Error(`${label} must be 4-byte aligned for WebGPU copyBufferToBuffer, got ${n}.`);
  }
  return n;
};

const checkedProduct = (a: number, b: number, label: string): number => {
  const product = a * b;
  if (!Number.isSafeInteger(product)) {
    throw new Error(`${label} overflows safe integer bounds.`);
  }
  return product;
};

const destroyBuffers = (buffers: readonly GPUBuffer[]): void => {
  let firstError: unknown = null;
  for (let i = buffers.length - 1; i >= 0; i--) {
    try {
      buffers[i].destroy();
    } catch (error) {
      if (firstError === null) firstError = error;
    }
  }
  if (firstError !== null) {
    console.warn(`block-cache: buffer destroy failed during cleanup (${String(firstError)})`);
  }
};

// The GPU's own keys and values (float16, a pair to a u32), per layer [positions][kvDim], grown as the CPU's cache
// grows (doubling from plan.kvStart: a prompt seldom needs the whole context) and kept from block to block; with them
// the bind groups that read them
function buildBlockCache(m: Model, needed: number): Kept {
  const { device, plan } = m;
  const b = m.block;
  const old = b.cache;
  const attending = attendingOf(plan);
  const seqLen = requirePositiveInt(plan.seqLen, "plan.seqLen");
  const requiredPositions = requirePositiveInt(needed, "needed positions");
  if (requiredPositions > seqLen) {
    throw new Error(`Requested KV cache positions (${requiredPositions}) exceeds plan.seqLen (${seqLen}).`);
  }
  const scoreSoftcap = plan.scoreSoftcap ?? 0;
  if (typeof scoreSoftcap !== "number" || !Number.isFinite(scoreSoftcap) || scoreSoftcap < 0) {
    throw new Error(`plan.scoreSoftcap must be a non-negative finite number, got ${String(scoreSoftcap)}.`);
  }
  const capacity = Math.min(Math.max(2 * (old?.capacity ?? 0), requiredPositions), seqLen);
  // (T334.1: a layer's position of its own heads' size: a Gemma 4's wide ones' are the widest)
  const rowOf = (l: number) => {
    const shape = plan.shapes[l];
    if (!shape) throw new Error(`Missing layer shape for attending layer ${l}.`);
    const kvHeads = requirePositiveInt(shape.kvHeads ?? plan.kvHeads, `plan.shapes[${l}].kvHeads`);
    const head = requirePositiveInt(shape.head, `plan.shapes[${l}].head`);
    return checkedProduct(checkedProduct(kvHeads, head, "KV row elements"), 2, "KV row bytes");
  };
  let maxRow = 0;
  for (const l of attending) {
    const r = rowOf(l);
    if (r > maxRow) maxRow = r;
  }
  const maxBufferBytes = checkedProduct(capacity, maxRow, "KV cache buffer bytes");
  if (maxBufferBytes > m.limit) {
    throw new Error(`the keys of ${capacity} positions are more than a buffer of this GPU`);
  }

  const cache: Kept = { capacity, owned: [], keys: [], values: [], rope: [], attention: [] };
  const usage = STORAGE | COPY_SRC | COPY_DST;
  try {
    const encoder = device.createCommandEncoder();
    for (const [p, l] of attending.entries()) {
      // (T334.1: a layer that reads another's keys and values, a Gemma 4's, has that layer's buffers, which come before it)
      const { kept, reads } = plan.shapes[l];
      if (kept < 0) {
        if (!Number.isSafeInteger(reads) || reads < 0 || reads >= cache.keys.length) {
          throw new Error(
            `Shared KV layer ${l} references invalid source place ${String(reads)} (available: ${cache.keys.length}).`,
          );
        }
        cache.keys.push(cache.keys[reads]);
        cache.values.push(cache.values[reads]);
        continue;
      }
      const row = rowOf(l);
      const bufferBytes = checkedProduct(capacity, row, "KV layer buffer bytes");
      const keys = buffer(m, bufferBytes, usage, cache.owned);
      const values = buffer(m, bufferBytes, usage, cache.owned);
      if (old) {
        const copyBytes = requireCopyAlignment(checkedProduct(old.capacity, row, "KV growth copy bytes"), "KV copy size");
        encoder.copyBufferToBuffer(old.keys[p], 0, keys, 0, copyBytes);
        encoder.copyBufferToBuffer(old.values[p], 0, values, 0, copyBytes);
      }
      cache.keys.push(keys);
      cache.values.push(values);
    }
    // (T261.4: a uniform for each window the layers attend, 0 for every position: a Gemma 3's local layers and the others;
    // T334.1: and for each size of heads, a Gemma 4's two)
    const attnSinks = m.weights?.vectors?.attnSinks;
    const windows = new Map<string, GPUBuffer>();
    const attentionParams = (window: number, head: number, kvHeads: number, sinkOffset = 0) => {
      const key = `${window} ${head} ${kvHeads} ${sinkOffset}`;
      let got = windows.get(key);
      if (!got) {
        got = uniform(m, flashParams(plan.heads, kvHeads, head, window, scoreSoftcap, sinkOffset), cache.owned);
        windows.set(key, got);
      }
      return got;
    };
    // (T545: an attending layer's by its place p, its layer l's window, tables and RoPE; T334.1: and its heads', whose
    // attention is the one of their size)
    for (const [p, l] of attending.entries()) {
      // (T261.4: a local layer turned by the angles of its own tables)
      const angles = plan.local.includes(l) && b.anglesLocal ? b.anglesLocal : b.angles;
      const { head, kvHeads = plan.kvHeads } = plan.shapes[l];
      const pipeline = m.forms.attention.pipelines[head];
      if (!pipeline) {
        throw new Error(`Missing attention pipeline for head size ${head}.`);
      }
      cache.rope.push(bind(m, b.rope, [b.q, b.k, b.v, cache.keys[p], cache.values[p], angles, b.ropeOf(l), b.step]));
      cache.attention.push(
        bind(m, pipeline, [
          b.q,
          cache.keys[p],
          cache.values[p],
          b.xb,
          attentionParams(plan.windows[l] ?? 0, head, kvHeads, attnSinks ? p * plan.heads : 0),
          b.step,
          ...(attnSinks ? [attnSinks] : []),
        ]),
      );
    }
    device.queue.submit([encoder.finish()]);
  } catch (error) {
    destroyBuffers(cache.owned);
    throw error;
  }
  // the old ones go once the copies are submitted and all new bind groups succeeded
  if (old) destroyBuffers(old.owned);
  // (device.ts's end() lets go of these, the ones held last)
  held(m, cache.owned);
  return cache;
}

// T152: the keys and values of positions from to pos - 1 up from forward.ts's cache (cache: where each attending layer's
// are in the shared memory and the bytes of a position there; half: float16 as here, else float32, narrowed on the way
// up: T160, a grouped-query model's), before the steps of a generation read them. T261.4.2: a layer whose window a ring
// holds there (T510.1) has the last ring positions of them and no more, and needs no more (its window is shorter); a
// position at p mod ring and again ring after it, so that they are one run however they wrap. T334.2: each layer's of
// its own heads (a place's own bytes of a position there), and none of a layer that reads another's keys and values (a
// Gemma 4's: the CPU keeps none of its own, and the GPU's are those of the layer it reads, which went up with it)
function keysIn(m: Model, cache: Sent, from: number, pos: number) {
  const { plan } = m;
  const blockCache = m.block.cache;
  const attending = attendingOf(plan);
  if (!blockCache) throw new Error("missing block cache");
  const startPos = requireNonNegativeInt(from, "from position");
  const endPos = requireNonNegativeInt(pos, "pos");
  if (endPos > blockCache.capacity) {
    throw new Error(`keysIn pos (${endPos}) exceeds block cache capacity (${blockCache.capacity}).`);
  }
  if (cache.places.length > attending.length) {
    throw new Error(`keysIn places count (${cache.places.length}) exceeds attending layers (${attending.length}).`);
  }
  const { keys, values } = blockCache;
  const memBytes = m.memory.buffer.byteLength;
  cache.places.forEach((place, p) => {
    const { head, kvHeads = plan.kvHeads, kept } = plan.shapes[attending[p]];
    const kvDim = checkedProduct(kvHeads, head, "KV dim");
    const kvRow = checkedProduct(kvDim, 2, "KV row bytes");
    const ring = place.ring ? requirePositiveInt(place.ring, "place.ring") : 0;
    const first = ring ? Math.max(startPos, endPos - ring) : startPos;
    const slot = ring ? first % ring : first;
    if (kept < 0 || first >= endPos) return;
    const count = endPos - first;
    const rowStride = requireNonNegativeInt(place.row, "place.row");
    const srcBytes = cache.half ? checkedProduct(count, kvRow, "keysIn f16 bytes") : checkedProduct(count, kvDim * 4, "keysIn f32 bytes");
    const dstOffset = checkedProduct(first, kvRow, "keysIn dst offset");
    for (const [base, target] of [
      [place.keys, keys[p]],
      [place.values, values[p]],
    ] satisfies [number, GPUBuffer][]) {
      const srcOffset = requireNonNegativeInt(base, "place base") + checkedProduct(slot, rowStride, "place slot offset");
      if (srcOffset + srcBytes > memBytes) {
        throw new Error(`keysIn source range [${srcOffset}, ${srcOffset + srcBytes}) exceeds memory (${memBytes} bytes).`);
      }
      if (cache.half) copyIn(m, target, srcOffset, checkedProduct(count, kvRow, "keysIn copy bytes"), dstOffset);
      else narrowIn(m, target, srcOffset, checkedProduct(count, kvDim, "keysIn narrow elements"), dstOffset);
    }
  });
}

// the keys of count positions from pos of every layer, then their values, [layers][plan.batch][kvDim] each in float16,
// into the block's readback as plan.staging lays them out. T545: of every attending layer, by its place; and after
// them the state of the layers that keep one, as the block left it (T271.2: as it goes up: stateIn)
function keysOut(m: Model, encoder: GPUCommandEncoder, pos: number, count: number) {
  const { plan } = m;
  const { cache, readback, states } = m.block;
  const B = requirePositiveInt(plan.batch, "plan.batch");
  const row = checkedProduct(checkedProduct(plan.kvHeads, widestHead(plan), "widest KV elements"), 2, "widest KV row bytes");
  const attending = attendingOf(plan);
  const layers = attending.length;
  if (!cache) throw new Error("missing block cache");
  const startPos = requireNonNegativeInt(pos, "pos");
  const tokenCount = requireNonNegativeInt(count, "count");
  if (tokenCount > B) {
    throw new Error(`keysOut count (${tokenCount}) exceeds plan.batch (${B}).`);
  }
  if (startPos + tokenCount > cache.capacity) {
    throw new Error(`keysOut range [${startPos}, ${startPos + tokenCount}) exceeds block cache capacity (${cache.capacity}).`);
  }
  // (T334.1: a layer's positions of its own heads' size, dense, in a place of the widest's; none of a layer that reads
  // another's keys and values, a Gemma 4's: the CPU's cache has none of its own either)
  if (tokenCount > 0) {
    for (const [p, l] of attending.entries()) {
      const own = checkedProduct(
        checkedProduct(plan.shapes[l].kvHeads ?? plan.kvHeads, plan.shapes[l].head, "layer KV elements"),
        2,
        "layer KV row bytes",
      );
      if (plan.shapes[l].kept < 0) continue;
      const srcOffset = requireCopyAlignment(checkedProduct(startPos, own, "keysOut src offset"), "keysOut src offset");
      const copyBytes = requireCopyAlignment(checkedProduct(tokenCount, own, "keysOut copy bytes"), "keysOut copy bytes");
      const kDst = requireCopyAlignment(checkedProduct(p * B, row, "keysOut key dst offset"), "keysOut key dst offset");
      const vDst = requireCopyAlignment(
        checkedProduct((layers + p) * B, row, "keysOut value dst offset"),
        "keysOut value dst offset",
      );
      encoder.copyBufferToBuffer(cache.keys[p], srcOffset, readback, kDst, copyBytes);
      encoder.copyBufferToBuffer(cache.values[p], srcOffset, readback, vDst, copyBytes);
    }
  }
  let at = checkedProduct(2 * layers * B, row, "keysOut states base offset");
  for (const { buffer: from, bytes } of plan.direct ? [] : states) {
    const stateBytes = requireCopyAlignment(bytes, "state copy bytes");
    requireCopyAlignment(at, "state copy dst offset");
    if (stateBytes > 0) {
      encoder.copyBufferToBuffer(from, 0, readback, at, stateBytes);
      at += stateBytes;
    }
  }
}

// and from the block's readback into plan.staging, where wanted() still says so
async function keysBack(m: Model, wanted: () => boolean) {
  if (typeof wanted !== "function") {
    throw new Error("keysBack requires a wanted() predicate function.");
  }
  const { plan } = m;
  const { readback } = m.block;
  const kvBytes = checkedProduct(
    2 * attendingOf(plan).length * plan.batch * plan.kvHeads * widestHead(plan),
    2,
    "keysBack KV bytes",
  );
  const stateBytes = plan.direct ? 0 : requireNonNegativeInt(m.block.stateBytes, "stateBytes");
  const bytes = kvBytes + stateBytes;
  if (!Number.isSafeInteger(bytes)) {
    throw new Error("keysBack total byte count overflows safe integer bounds.");
  }
  const staging = requireNonNegativeInt(plan.staging, "plan.staging");
  if (staging + bytes > m.memory.buffer.byteLength) {
    throw new Error(
      `keysBack staging range [${staging}, ${staging + bytes}) exceeds memory (${m.memory.buffer.byteLength} bytes).`,
    );
  }
  await readback.mapAsync(MAP_READ);
  try {
    if (wanted()) {
      const mapped = readback.getMappedRange();
      if (bytes > mapped.byteLength) {
        throw new Error(`keysBack requested ${bytes} bytes from readback of ${mapped.byteLength} bytes.`);
      }
      new Uint8Array(m.memory.buffer, staging, bytes).set(new Uint8Array(mapped, 0, bytes));
    }
  } finally {
    readback.unmap();
  }
}

/** T3139.3.1: GPU storage buffers and layout metadata for a block-32 Q4_0 quantized KV cache. */
type Q4KvCacheState = {
  readonly capacity: number;
  readonly nKvHeads: number;
  readonly headSize: number;
  readonly layout: KvQ4CacheLayout;
  readonly kQuants: GPUBuffer;
  readonly kScales: GPUBuffer;
  readonly vQuants: GPUBuffer;
  readonly vScales: GPUBuffer;
  readonly owned: GPUBuffer[];
  destroy(): void;
};

/** Allocate GPU buffers for a block-32 Q4_0 quantized KV cache (packed 8x4-bit nibbles + 2x f16 scales). */
function createQ4KvCache(m: Model, nKvHeads: number, headSize: number, capacity: number): Q4KvCacheState {
  const layout = kvQ4_0CacheLayout(nKvHeads, headSize, capacity);
  if (layout.quantsBytes > m.limit || layout.scalesBytes > m.limit) {
    throw new Error(
      `Q4 KV cache buffer (${layout.quantsBytes} B quants, ${layout.scalesBytes} B scales) exceeds GPU limit (${m.limit} B).`,
    );
  }
  const owned: GPUBuffer[] = [];
  const usage = STORAGE | COPY_SRC | COPY_DST;
  try {
    const kQuants = buffer(m, layout.quantsBytes, usage, owned);
    const kScales = buffer(m, layout.scalesBytes, usage, owned);
    const vQuants = buffer(m, layout.quantsBytes, usage, owned);
    const vScales = buffer(m, layout.scalesBytes, usage, owned);
    return {
      capacity,
      nKvHeads,
      headSize,
      layout,
      kQuants,
      kScales,
      vQuants,
      vScales,
      owned,
      destroy(): void {
        destroyBuffers(owned);
        owned.length = 0;
      },
    };
  } catch (error) {
    destroyBuffers(owned);
    throw error;
  }
}

/** Build a compute pass that quantizes one token's fp32 K or V vector into the Q4_0 KV cache at `pos`. */
function q4KvQuantizePass(
  m: Model,
  pipe: GPUComputePipeline,
  srcBuf: Bound,
  quantsBuf: GPUBuffer,
  scalesBuf: GPUBuffer,
  nKvHeads: number,
  headSize: number,
  pos: number,
): Pass {
  const params = uniform(m, kvQ4_0QuantizeParams(nKvHeads, headSize, pos));
  const totalBlocks = nKvHeads * (headSize >> 5);
  const blockPairs = Math.ceil(totalBlocks / 2);
  return [pipe, bind(m, pipe, [srcBuf, quantsBuf, scalesBuf, params]), Math.ceil(blockPairs / 64), 1];
}

/** Build quantize passes for both K and V vectors into a Q4_0 KV cache at `pos` with capacity checking. */
function q4KvWritePairPasses(
  m: Model,
  quantizePipe: GPUComputePipeline,
  kSrcBuf: Bound,
  vSrcBuf: Bound,
  cache: Q4KvCacheState,
  pos: number,
): [Pass, Pass] {
  if (pos >= cache.capacity) {
    throw new Error(`q4KvWritePairPasses: pos (${pos}) exceeds Q4 KV cache capacity (${cache.capacity}).`);
  }
  return [
    q4KvQuantizePass(m, quantizePipe, kSrcBuf, cache.kQuants, cache.kScales, cache.nKvHeads, cache.headSize, pos),
    q4KvQuantizePass(m, quantizePipe, vSrcBuf, cache.vQuants, cache.vScales, cache.nKvHeads, cache.headSize, pos),
  ];
}

/** Build a decode attention compute pass reading a block-32 Q4_0 quantized KV cache over positions 0..pos. */
function q4KvAttnPass(
  m: Model,
  pipe: GPUComputePipeline,
  qBuf: Bound,
  cache: Q4KvCacheState,
  outBuf: GPUBuffer,
  nHeads: number,
  pos: number,
): Pass {
  if (pos >= cache.capacity) {
    throw new Error(`q4KvAttnPass: pos (${pos}) exceeds Q4 KV cache capacity (${cache.capacity}).`);
  }
  const params = uniform(m, kvQ4_0AttnParams(nHeads, cache.nKvHeads, cache.headSize, pos));
  return [
    pipe,
    bind(m, pipe, [qBuf, cache.kQuants, cache.kScales, cache.vQuants, cache.vScales, outBuf, params]),
    Math.ceil(cache.headSize / 64),
    nHeads,
  ];
}

export { buildBlockCache, keysIn, keysOut, keysBack, createQ4KvCache, q4KvQuantizePass, q4KvWritePairPasses, q4KvAttnPass };
export type { Kept, Q4KvCacheState };
