// tests/contracts/worker-extensions-check.ts (T873.1, T873.2): Verifies next-gen architecture
// metadata restoration, OPFS Reader wiring for NgramPleReader & ExpertLruCache, and releaseExtensions().
//
//   node tests/contracts/worker-extensions-check.ts
import assert from "node:assert/strict";
import {
  attachOpfsExperts,
  attachOpfsPle,
  detectArchitectureExtensions,
  expertCacheNow,
  extensionsNow,
  pleReaderNow,
  releaseExtensions,
} from "../../src/runtime/worker/extensions.ts";
import { ExpertLruCache, NgramPleReader } from "../../src/runtime/forward.ts";
import type { ExpertIndexEntry } from "../../src/runtime/forward/expert-cache.ts";
import type { Reader } from "../../src/runtime/kept.ts";

function makeMemoryReader(backing: Uint8Array): { reader: Reader; closed: () => boolean } {
  let isClosed = false;
  return {
    reader: {
      read(into: Uint8Array, at: number) {
        if (isClosed) throw new Error("Reader already closed");
        const take = Math.min(into.byteLength, Math.max(0, backing.byteLength - at));
        into.set(backing.subarray(at, at + take));
        return take;
      },
      async close() {
        isClosed = true;
      },
    },
    closed: () => isClosed,
  };
}

// 1. Architecture metadata detection (T873.1)
const meta = detectArchitectureExtensions({
  moe: { experts: 8, top_k: 2, shared: 1, expert_dim: 64, shared_dim: 64, norm_topk: true, router: "sigmoid", dense_layers: [0] },
  sparse_attn: { index_heads: 4, index_dim: 32, block_size: 4, top_blocks: 16 },
  gated_residual: { streams: 4, rank: 32 },
  ngram_ple: { n: 3, buckets: 16, dim: 8, target_layer: 2, quant: "int8" },
});
assert.equal(meta.ergo, true, "sigmoid router + dense_layers detected as Ergo");
assert.equal(extensionsNow().moe?.experts, 8);
assert.equal(extensionsNow().sparseAttn?.top_blocks, 16);
assert.equal(extensionsNow().gatedResidual?.streams, 4);

// 2. OPFS NgramPleReader wiring (T873.2.1)
const pleStride = 4 + 8; // 4-byte f32 scale + 8 int8 values
const pleBacking = new Uint8Array(16 * pleStride);
for (let b = 0; b < 16; b++) {
  const off = b * pleStride;
  new Float32Array(pleBacking.buffer, off, 1)[0] = 0.5;
  for (let d = 0; d < 8; d++) pleBacking[off + 4 + d] = (b + d) & 0x7f;
}
const pleMock = makeMemoryReader(pleBacking);
const ple = attachOpfsPle(pleMock.reader, meta.ngramPle!, { PleClass: NgramPleReader });
assert.equal(pleReaderNow(), ple);
const hidden = new Float32Array(8);
assert.equal(ple.addToLayer(hidden, [1, 2, 3], 1), false, "non-target layer untouched");
assert.equal(ple.addToLayer(hidden, [1, 2, 3], 2), true, "target layer updated from OPFS");
assert.ok(hidden.some((v) => v !== 0), "PLE vector added to hidden state");
assert.equal(ple.misses, 1);
ple.addToLayer(hidden, [1, 2, 3], 2);
assert.equal(ple.hits, 1, "second lookup hits LRU cache");

// 3. OPFS ExpertLruCache wiring (T873.2.1)
const expertBacking = new Uint8Array(4096);
for (let i = 0; i < expertBacking.length; i++) expertBacking[i] = (i * 17 + 3) & 0xff;
const expMock = makeMemoryReader(expertBacking);
const memory = new WebAssembly.Memory({ initial: 4 });
let cursor = 1024;
const room = {
  alloc(bytes: number) {
    const out = cursor;
    cursor += (bytes + 63) & ~63;
    return out;
  },
};
const entries: ExpertIndexEntry[] = [0, 1, 2].map((e) => ({
  layer: 0,
  expert: e,
  w1: { offset: e * 256, bytes: 64, scalesOffset: e * 256 + 64, scalesBytes: 16 },
  w2: { offset: e * 256 + 80, bytes: 64, scalesOffset: e * 256 + 144, scalesBytes: 16 },
  w3: { offset: e * 256 + 160, bytes: 64, scalesOffset: e * 256 + 224, scalesBytes: 16 },
}));
const cache = attachOpfsExperts(expMock.reader, memory, room, meta.moe!, entries, 2, ExpertLruCache);
assert.equal(expertCacheNow(), cache);
const a0 = cache.get(0, 0);
assert.equal(new Uint8Array(memory.buffer, a0.w1, 1)[0], expertBacking[0], "expert 0 paged from OPFS");
cache.get(0, 1);
cache.get(0, 2); // evicts expert 0
assert.equal(cache.stats().evictions, 1);

// 4. Lifecycle release on letGo() / cancel (T873.2.2)
await releaseExtensions();
assert.equal(pleMock.closed(), true, "PLE OPFS reader closed");
assert.equal(expMock.closed(), true, "Expert OPFS reader closed");
assert.equal(pleReaderNow(), null);
assert.equal(expertCacheNow(), null);
assert.equal(extensionsNow().moe, null);

console.log("worker-extensions-check: ok (metadata restore + OPFS PLE/ExpertLruCache wiring + releaseExtensions verified)");
