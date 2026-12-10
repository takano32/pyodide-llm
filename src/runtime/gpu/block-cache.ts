// src/runtime/gpu/block-cache.ts (T890.3.2): KV cache allocation, growth, and CPU<->GPU staging
// transfers for prompt blocks (split from gpu/block.ts).
import {
  STORAGE, COPY_DST, COPY_SRC, MAP_READ, held, buffer, uniform, copyIn, narrowIn, bind, widestHead,
} from "./device.ts";
import { attendingOf } from "./kinds.ts";
import { flashParams } from "../shaders/attention.ts";
import type { Model } from "./device.ts";
import type { Cache as Sent } from "../contracts/gpu/protocol.ts";

// the GPU's own keys and values, a buffer a layer each (T545: an attending layer each, by its place), and the bind
// groups that read them
type Kept = { capacity: number; owned: GPUBuffer[]; keys: GPUBuffer[]; values: GPUBuffer[]; rope: GPUBindGroup[]; attention: GPUBindGroup[] };

// The GPU's own keys and values (float16, a pair to a u32), per layer [positions][kvDim], grown as the CPU's cache
// grows (doubling from plan.kvStart: a prompt seldom needs the whole context) and kept from block to block; with them
// the bind groups that read them
function buildBlockCache(m: Model, needed: number): Kept {
  const { device, plan } = m, b = m.block, old = b.cache, attending = attendingOf(plan);
  const capacity = Math.min(Math.max(2 * (old?.capacity ?? 0), needed), plan.seqLen);
  // (T334.1: a layer's position of its own heads' size: a Gemma 4's wide ones' are the widest)
  const rowOf = (l: number) => (plan.shapes[l].kvHeads ?? plan.kvHeads) * plan.shapes[l].head * 2;
  if (capacity * Math.max(...attending.map(rowOf)) > m.limit) throw new Error(`the keys of ${capacity} positions are more than a buffer of this GPU`);
  const cache: Kept = { capacity, owned: [], keys: [], values: [], rope: [], attention: [] };
  const usage = STORAGE | COPY_SRC | COPY_DST;
  const encoder = device.createCommandEncoder();
  for (const [p, l] of attending.entries()) {
    // (T334.1: a layer that reads another's keys and values, a Gemma 4's, has that layer's buffers, which come before it)
    const { kept, reads } = plan.shapes[l];
    if (kept < 0) {
      cache.keys.push(cache.keys[reads]);
      cache.values.push(cache.values[reads]);
      continue;
    }
    const row = rowOf(l), keys = buffer(m, capacity * row, usage, cache.owned), values = buffer(m, capacity * row, usage, cache.owned);
    if (old) {
      encoder.copyBufferToBuffer(old.keys[p], 0, keys, 0, old.capacity * row);
      encoder.copyBufferToBuffer(old.values[p], 0, values, 0, old.capacity * row);
    }
    cache.keys.push(keys);
    cache.values.push(values);
  }
  device.queue.submit([encoder.finish()]);
  // the old ones go once the copies are done (a buffer destroyed after its submission lives until the GPU is through)
  old?.owned.forEach((buf) => buf.destroy());
  // (T261.4: a uniform for each window the layers attend, 0 for every position: a Gemma 3's local layers and the others;
  // T334.1: and for each size of heads, a Gemma 4's two)
  const windows = new Map<string, GPUBuffer>();
  const attentionParams = (window: number, head: number, kvHeads: number) => {
    const key = `${window} ${head} ${kvHeads}`;
    let got = windows.get(key);
    if (!got) {
      got = uniform(m, flashParams(plan.heads, kvHeads, head, window, plan.scoreSoftcap ?? 0), cache.owned);
      windows.set(key, got);
    }
    return got;
  };
  // (T545: an attending layer's by its place p, its layer l's window, tables and RoPE; T334.1: and its heads', whose
  // attention is the one of their size)
  for (const [p, l] of attending.entries()) {
    // (T261.4: a local layer turned by the angles of its own tables)
    const angles = (plan.local.includes(l) && b.anglesLocal) ? b.anglesLocal : b.angles, { head, kvHeads = plan.kvHeads } = plan.shapes[l];
    cache.rope.push(bind(m, b.rope, [b.q, b.k, b.v, cache.keys[p], cache.values[p], angles, b.ropeOf(l), b.step]));
    cache.attention.push(bind(m, m.forms.attention.pipelines[head], [b.q, cache.keys[p], cache.values[p], b.xb, attentionParams(plan.windows[l] ?? 0, head, kvHeads), b.step]));
  }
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
  const { plan } = m, blockCache = m.block.cache, attending = attendingOf(plan);
  if (!blockCache) throw new Error("missing block cache");
  const { keys, values } = blockCache;
  cache.places.forEach((place, p) => {
    const { head, kvHeads = plan.kvHeads, kept } = plan.shapes[attending[p]], kvDim = kvHeads * head, kvRow = kvDim * 2;
    const first = place.ring ? Math.max(from, pos - place.ring) : from, slot = place.ring ? first % place.ring : first;
    if (kept < 0 || first >= pos) return;
    for (const [base, target] of [[place.keys, keys[p]], [place.values, values[p]]] satisfies [number, GPUBuffer][]) {
      if (cache.half) copyIn(m, target, base + slot * place.row, (pos - first) * kvRow, first * kvRow);
      else narrowIn(m, target, base + slot * place.row, (pos - first) * kvDim, first * kvRow);
    }
  });
}

// the keys of count positions from pos of every layer, then their values, [layers][plan.batch][kvDim] each in float16,
// into the block's readback as plan.staging lays them out. T545: of every attending layer, by its place; and after
// them the state of the layers that keep one, as the block left it (T271.2: as it goes up: stateIn)
function keysOut(m: Model, encoder: GPUCommandEncoder, pos: number, count: number) {
  const { plan } = m, { cache, readback, states } = m.block, B = plan.batch, row = plan.kvHeads * widestHead(plan) * 2, attending = attendingOf(plan), layers = attending.length;
  if (!cache) throw new Error("missing block cache");
  // (T334.1: a layer's positions of its own heads' size, dense, in a place of the widest's; none of a layer that reads
  // another's keys and values, a Gemma 4's: the CPU's cache has none of its own either)
  for (const [p, l] of attending.entries()) {
    const own = (plan.shapes[l].kvHeads ?? plan.kvHeads) * plan.shapes[l].head * 2;
    if (plan.shapes[l].kept < 0) continue;
    encoder.copyBufferToBuffer(cache.keys[p], pos * own, readback, p * B * row, count * own);
    encoder.copyBufferToBuffer(cache.values[p], pos * own, readback, (layers + p) * B * row, count * own);
  }
  let at = 2 * layers * B * row;
  for (const { buffer: from, bytes } of plan.direct ? [] : states) {
    encoder.copyBufferToBuffer(from, 0, readback, at, bytes);
    at += bytes;
  }
}

// and from the block's readback into plan.staging, where wanted() still says so
async function keysBack(m: Model, wanted: () => boolean) {
  const { plan } = m, { readback } = m.block;
  await readback.mapAsync(MAP_READ);
  try {
    const bytes = 2 * attendingOf(plan).length * plan.batch * plan.kvHeads * widestHead(plan) * 2 + (plan.direct ? 0 : m.block.stateBytes);
    if (wanted()) new Uint8Array(m.memory.buffer, plan.staging, bytes).set(new Uint8Array(readback.getMappedRange(), 0, bytes));
  } finally {
    readback.unmap();
  }
}

export { buildBlockCache, keysIn, keysOut, keysBack };
export type { Kept };
