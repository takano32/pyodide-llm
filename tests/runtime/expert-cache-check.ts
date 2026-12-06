// tests/runtime/expert-cache-check.ts (T840.1.2):
// Verifies fixed-capacity ExpertLruCache byte-exact OPFS reads, LRU hit/miss/eviction ordering, and bounded memory.
import assert from "node:assert/strict";
import { ExpertLruCache } from "../../src/runtime/forward/expert-cache.ts";
import type { ExpertIndexEntry } from "../../src/runtime/forward/expert-cache.ts";
import type { Room } from "../../src/runtime/forward/kinds.ts";

// Mock backing OPFS file with distinct deterministic bytes per expert
const opfs = new Uint8Array(64 * 1024);
for (let i = 0; i < opfs.length; i++) opfs[i] = (i * 37 + 11) & 0xff;

const entries: ExpertIndexEntry[] = [];
let off = 0;
for (let l = 0; l < 2; l++) {
  for (let e = 0; e < 4; e++) {
    const mk = (bytes: number, scalesBytes: number) => {
      const span = { offset: off, bytes, scalesOffset: off + bytes, scalesBytes };
      off += bytes + scalesBytes;
      return span;
    };
    entries.push({ layer: l, expert: e, w1: mk(128, 16), w2: mk(128, 16), w3: mk(128, 16) });
  }
}

const mem = new ArrayBuffer(128 * 1024);
let top = 64;
const U = new Uint8Array(mem);
const F = new Float32Array(mem);
const H = new Uint16Array(mem);
const room: Room = {
  alloc(bytes: number) {
    const at = top;
    top = Math.ceil((at + bytes) / 64) * 64;
    return at;
  },
  get F() { return F; },
  get U() { return U; },
  get H() { return H; },
};

let readCalls = 0;
const reader = (offset: number, bytes: number, to: number) => {
  readCalls += 1;
  U.set(opfs.subarray(offset, offset + bytes), to);
};

const cache = new ExpertLruCache({ room, reader, experts: 4, entries, maxSlots: 2 });
const allocAfterInit = top;

// Miss 0 -> loads (0, 0)
const a0 = cache.get(0, 0);
assert.deepEqual(U.subarray(a0.w1, a0.w1 + 128), opfs.subarray(entries[0].w1.offset, entries[0].w1.offset + 128));
assert.deepEqual(U.subarray(a0.w2Scales, a0.w2Scales + 16), opfs.subarray(entries[0].w2.scalesOffset, entries[0].w2.scalesOffset + 16));
const readsAfter1 = readCalls;

// Hit (0, 0) -> no new OPFS reads
const a0Again = cache.get(0, 0);
assert.equal(a0Again.w1, a0.w1);
assert.equal(readCalls, readsAfter1);

// Miss (0, 1) -> fills slot 2
const a1 = cache.get(0, 1);
assert.notEqual(a1.w1, a0.w1);

// Touch (0, 0) so (0, 1) becomes LRU
cache.get(0, 0);

// Miss (1, 2) -> evicts (0, 1), reuses its slot without allocating more Wasm memory
const a2 = cache.get(1, 2);
assert.equal(a2.w1, a1.w1);
assert.equal(top, allocAfterInit, "LRU eviction must reuse fixed Wasm memory pool without growing");
assert.deepEqual(U.subarray(a2.w3, a2.w3 + 128), opfs.subarray(entries[6].w3.offset, entries[6].w3.offset + 128));

const stats = cache.stats();
assert.equal(stats.hits, 2);
assert.equal(stats.misses, 3);
assert.equal(stats.evictions, 1);
assert.equal(stats.resident, 2);
assert.equal(stats.capacity, 2);

console.log(`expert-cache-check: ok (hits=${stats.hits}, misses=${stats.misses}, evictions=${stats.evictions}, budget=${stats.budgetBytes} B)`);
