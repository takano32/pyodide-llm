// tests/runtime/expert-cache-tuning-check.ts (T878.2):
// Measures and verifies ExpertLruCache hit rate, layer prefetch, memory budget cap,
// and recommendExpertSlots() sizing across realistic 24-layer x 32-expert top-2 MoE workloads.
import assert from "node:assert/strict";
import { ExpertLruCache, recommendExpertSlots } from "../../src/runtime/forward.ts";
import type { ExpertIndexEntry } from "../../src/runtime/forward.ts";

const LAYERS = 24;
const EXPERTS = 32;
const TOP_K = 2;
const TOKENS = 200;
const SLOT_BYTES = 192; // 3 tensors * 64B aligned in test memory

// 1. recommendExpertSlots sizing bounds
assert.equal(recommendExpertSlots({ budgetBytes: 512 * 1024 * 1024, slotBytes: 4 * 1024 * 1024, totalExperts: 24 * 32, topK: 2 }), 128);
assert.equal(recommendExpertSlots({ budgetBytes: 1024, slotBytes: 4 * 1024 * 1024, totalExperts: 24 * 32, topK: 2 }), 2, "floored at topK");
assert.equal(recommendExpertSlots({ budgetBytes: 16 * 1024 ** 3, slotBytes: 4 * 1024 * 1024, totalExperts: 64, topK: 2 }), 64, "capped at totalExperts");

// Build synthetic 24x32 expert index
const entries: ExpertIndexEntry[] = [];
for (let l = 0; l < LAYERS; l++) {
  for (let e = 0; e < EXPERTS; e++) {
    const base = (l * EXPERTS + e) * SLOT_BYTES;
    entries.push({
      layer: l,
      expert: e,
      w1: { offset: base, bytes: 64, scalesOffset: 0, scalesBytes: 0 },
      w2: { offset: base + 64, bytes: 64, scalesOffset: 0, scalesBytes: 0 },
      w3: { offset: base + 128, bytes: 64, scalesOffset: 0, scalesBytes: 0 },
    });
  }
}

// Deterministic sticky Zipfian routing trace: 80% of selections hit the layer's top 4 hot experts
let seed = 424242;
const nextRand = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 0x100000000;
};
const trace: number[][][] = [];
for (let t = 0; t < TOKENS; t++) {
  const tokenLayers: number[][] = [];
  for (let l = 0; l < LAYERS; l++) {
    const hotBase = (l * 3) % EXPERTS;
    const pickOne = () => (nextRand() < 0.8 ? (hotBase + Math.floor(nextRand() * 4)) % EXPERTS : Math.floor(nextRand() * EXPERTS));
    const e0 = pickOne();
    let e1 = pickOne();
    if (e1 === e0) e1 = (e0 + 1) % EXPERTS;
    tokenLayers.push([e0, e1]);
  }
  trace.push(tokenLayers);
}

function runSim(maxSlots: number, usePrefetch: boolean) {
  const mem = new WebAssembly.Memory({ initial: 16 });
  let nextAddr = 1024;
  const room = {
    alloc: (bytes: number) => {
      const a = nextAddr;
      nextAddr += Math.ceil(bytes / 64) * 64;
      return a;
    },
    get F() { return new Float32Array(mem.buffer); },
    get U() { return new Uint8Array(mem.buffer); },
    get H() { return new Uint16Array(mem.buffer); },
  };
  const cache = new ExpertLruCache({
    room,
    reader: (_off, bytes, to) => { new Uint8Array(mem.buffer, to, bytes).fill(1); },
    experts: EXPERTS,
    entries,
    maxSlots,
  });

  if (usePrefetch) {
    for (let l = 0; l < LAYERS; l++) {
      const hotBase = (l * 3) % EXPERTS;
      cache.prefetchLayer(l, [hotBase, (hotBase + 1) % EXPERTS, (hotBase + 2) % EXPERTS, (hotBase + 3) % EXPERTS]);
    }
  }

  for (let t = 0; t < TOKENS; t++) {
    for (let l = 0; l < LAYERS; l++) {
      const [e0, e1] = trace[t][l];
      const a0 = cache.get(l, e0);
      const a1 = cache.get(l, e1);
      assert.notEqual(a0.w1, a1.w1, "active top-2 experts must never evict each other within the same layer");
    }
  }
  return cache.stats();
}

const sMin = runSim(TOP_K, false);
const s2x = runSim(2 * LAYERS, false);
const s4x = runSim(4 * LAYERS, false);
const s8x = runSim(8 * LAYERS, false);
const s4xPrefetch = runSim(4 * LAYERS, true);

assert.ok(s2x.hitRate > sMin.hitRate, `2x layers (${s2x.hitRate.toFixed(3)}) should beat topK (${sMin.hitRate.toFixed(3)})`);
assert.ok(s4x.hitRate > s2x.hitRate, `4x layers (${s4x.hitRate.toFixed(3)}) should beat 2x (${s2x.hitRate.toFixed(3)})`);
assert.ok(s8x.hitRate >= s4x.hitRate, `8x layers (${s8x.hitRate.toFixed(3)}) should be >= 4x (${s4x.hitRate.toFixed(3)})`);
assert.ok(s4xPrefetch.hitRate >= s4x.hitRate && s4xPrefetch.prefetches > 0, "prefetchLayer should pre-warm hot experts");
assert.ok(s4x.budgetBytes <= 4 * LAYERS * SLOT_BYTES, "budgetBytes strictly bounded by capacity * slotBytes");

console.log(
  `expert-cache-tuning-check: ok (24L x 32E top-2 x 200 tok: ` +
  `slots=${TOP_K}->${(sMin.hitRate * 100).toFixed(1)}%, ` +
  `slots=${2 * LAYERS}->${(s2x.hitRate * 100).toFixed(1)}%, ` +
  `slots=${4 * LAYERS}->${(s4x.hitRate * 100).toFixed(1)}% [prefetch=${(s4xPrefetch.hitRate * 100).toFixed(1)}%], ` +
  `slots=${8 * LAYERS}->${(s8x.hitRate * 100).toFixed(1)}%)`,
);
