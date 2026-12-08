// tests/runtime/opfs-moe-offload-check.ts (T885.1.2):
// E2E verification that Sparse MoE inference runs directly from ExpertLruCache CachedExpertAddrs
// paged from an external mock OPFS file (zero moe_w1/moe_w2/moe_w3 bytes in Wasm checkpoint),
// matching the in-memory MoE baseline within 1e-5 for both single-token and batched forward passes.
import assert from "node:assert/strict";
import fs from "node:fs";
import { createForward, ExpertLruCache, recommendExpertSlots } from "../../src/runtime/forward.ts";
import { planMoeOffload } from "../../src/runtime/worker/extensions.ts";
import type { ExpertIndexEntry } from "../../src/runtime/forward.ts";
import { built } from "../tree.ts";
import type { Plan, Tensor } from "../../src/runtime/contracts/plan.ts";

const plainMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm")));
const relaxedMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_relaxed_plain.wasm")));

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s / 0x100000000) - 0.5) * 0.4;
  };
}

function maxDiff(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let best = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > best) best = d;
  }
  return best;
}

const dim = 32;
const hidden = 64;
const expertDim = 32;
const nLayers = 2;
const experts = 4;
const topK = 2;
const nHeads = 4;
const nKvHeads = 2;
const headSize = dim / nHeads;
const kvDim = nKvHeads * headSize;
const vocab = 64;
const seqLen = 16;

const rand = detRand(20261208);

// 1. Build shared base weights (no expert FFN weights) + separate expert weights
const baseChunks: Float32Array[] = [];
const baseTensors: Record<string, Tensor> = {};
let baseOff = 0;
const addBase = (name: string, shape: number[], fill?: (i: number) => number) => {
  const count = shape.reduce((a, b) => a * b, 1);
  const arr = new Float32Array(count);
  for (let i = 0; i < count; i++) arr[i] = fill ? fill(i) : rand();
  baseTensors[name] = { kind: "f32", offset: baseOff, shape, group: 0, scales: 0 };
  baseChunks.push(arr);
  baseOff += arr.byteLength;
};

addBase("token_embedding_table", [vocab, dim]);
addBase("rms_att_weight", [nLayers, dim], () => 1.0);
addBase("wq", [nLayers, dim, dim]);
addBase("wk", [nLayers, kvDim, dim]);
addBase("wv", [nLayers, kvDim, dim]);
addBase("wo", [nLayers, dim, dim]);
addBase("rms_ffn_weight", [nLayers, dim], () => 1.0);
addBase("rms_final_weight", [dim], () => 1.0);
addBase("freq_cis_real", [seqLen, headSize / 2], () => 1.0);
addBase("freq_cis_imag", [seqLen, headSize / 2], () => 0.0);
addBase("moe_router", [nLayers, experts, dim]);
baseTensors.wcls = { ...baseTensors.token_embedding_table };

const mkArr = (len: number) => Float32Array.from({ length: len }, () => rand());
const w1All = mkArr(nLayers * experts * expertDim * dim);
const w2All = mkArr(nLayers * experts * dim * expertDim);
const w3All = mkArr(nLayers * experts * expertDim * dim);

// Full in-memory checkpoint: base + moe_w1/w2/w3
const fullTensors: Record<string, Tensor> = { ...baseTensors };
let fullOff = baseOff;
fullTensors.moe_w1 = { kind: "f32", offset: fullOff, shape: [nLayers * experts, expertDim, dim], group: 0, scales: 0 };
fullOff += w1All.byteLength;
fullTensors.moe_w2 = { kind: "f32", offset: fullOff, shape: [nLayers * experts, dim, expertDim], group: 0, scales: 0 };
fullOff += w2All.byteLength;
fullTensors.moe_w3 = { kind: "f32", offset: fullOff, shape: [nLayers * experts, expertDim, dim], group: 0, scales: 0 };
fullOff += w3All.byteLength;

const ckptSlim = new Uint8Array(baseOff);
{
  let pos = 0;
  for (const c of baseChunks) {
    ckptSlim.set(new Uint8Array(c.buffer), pos);
    pos += c.byteLength;
  }
}

const ckptFull = new Uint8Array(fullOff);
ckptFull.set(ckptSlim, 0);
ckptFull.set(new Uint8Array(w1All.buffer), fullTensors.moe_w1.offset);
ckptFull.set(new Uint8Array(w2All.buffer), fullTensors.moe_w2.offset);
ckptFull.set(new Uint8Array(w3All.buffer), fullTensors.moe_w3.offset);

assert.ok(ckptSlim.byteLength < ckptFull.byteLength, "Slim checkpoint must exclude MoE expert weights");

// External mock OPFS backing file holding ONLY moe_w1, moe_w2, moe_w3
const opfsExpertFile = new Uint8Array(w1All.byteLength + w2All.byteLength + w3All.byteLength);
const opfsW1Off = 0;
const opfsW2Off = w1All.byteLength;
const opfsW3Off = w1All.byteLength + w2All.byteLength;
opfsExpertFile.set(new Uint8Array(w1All.buffer), opfsW1Off);
opfsExpertFile.set(new Uint8Array(w2All.buffer), opfsW2Off);
opfsExpertFile.set(new Uint8Array(w3All.buffer), opfsW3Off);

const w1ExpertBytes = expertDim * dim * 4;
const w2ExpertBytes = dim * expertDim * 4;
const w3ExpertBytes = expertDim * dim * 4;
const opfsEntries: ExpertIndexEntry[] = [];
for (let l = 0; l < nLayers; l++) {
  for (let e = 0; e < experts; e++) {
    const idx = l * experts + e;
    opfsEntries.push({
      layer: l,
      expert: e,
      w1: { offset: opfsW1Off + idx * w1ExpertBytes, bytes: w1ExpertBytes, scalesOffset: 0, scalesBytes: 0 },
      w2: { offset: opfsW2Off + idx * w2ExpertBytes, bytes: w2ExpertBytes, scalesOffset: 0, scalesBytes: 0 },
      w3: { offset: opfsW3Off + idx * w3ExpertBytes, bytes: w3ExpertBytes, scalesOffset: 0, scalesBytes: 0 },
    });
  }
}

function makePlan(tensors: Record<string, Tensor>): Plan {
  return {
    arch: "llama",
    dim,
    hidden_dim: hidden,
    n_layers: nLayers,
    n_heads: nHeads,
    n_kv_heads: nKvHeads,
    head_size: headSize,
    vocab_size: vocab,
    seq_len: seqLen,
    rotary: headSize,
    rms_norm_eps: 1e-5,
    layer_norm: false,
    gated_ffn: true,
    activation: "silu",
    parallel_residual: false,
    half_kv: false,
    int8: false,
    relaxed: false,
    kv_start: 16,
    shared_classifier: true,
    outliers: [],
    rotated: 0,
    unturned: [],
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    own_kinds: false,
    linear: null,
    convolution: null,
    tiled: false,
    moe: { experts, top_k: topK, shared: 0, expert_dim: expertDim, shared_dim: 0, norm_topk: true },
    sparse_attn: null,
    gated_residual: null,
    ngram_ple: null,
    widths: { q: dim, kv: kvDim, rotated: [], linear: null },
    layers: [0, 1].map((l) => ({
      kind: "attention" as const,
      place: l,
      rope: true,
      window: 0,
      local: false,
      head: headSize,
      kv_heads: nKvHeads,
      rotary: headSize,
      wide: false,
      stack: l,
      kept: l,
      reads: l,
      double: false,
      ffn: l,
    })),
    tensors: tensors as Plan["tensors"],
    derived: {},
  };
}

function runModel(ckpt: Uint8Array, plan: Plan, tokens: number[], batched: boolean, useOpfsCache: boolean, maxSlots = 2) {
  const base = 16384;
  const pages = Math.ceil((base + ckpt.length + 2 * 1024 * 1024) / 65536);
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages + 32 });
  new Uint8Array(memory.buffer).set(ckpt, base);
  let cacheRef: ExpertLruCache | null = null;
  const engine = createForward({
    memory,
    base,
    size: ckpt.length,
    kernels: { plain: plainMod, relaxed: relaxedMod },
    plan,
    oneThread: true,
    extensions: useOpfsCache
      ? {
          expertCacheFactory: (room) => {
            cacheRef = new ExpertLruCache({
              room,
              reader: (offset, bytes, to) => {
                room.U.set(opfsExpertFile.subarray(offset, offset + bytes), to);
              },
              experts,
              entries: opfsEntries,
              maxSlots,
            });
            return cacheRef;
          },
        }
      : undefined,
  });

  if (batched) {
    engine.forwardMany(tokens.slice(0, -1), 0);
    engine.forward(tokens[tokens.length - 1], tokens.length - 1, true);
  } else {
    for (let i = 0; i < tokens.length; i++) {
      engine.forward(tokens[i], i, i === tokens.length - 1);
    }
  }
  const logits = new Float32Array(engine.logits());
  engine.release();
  return { logits, cache: cacheRef as ExpertLruCache | null };
}

const TOKENS = [1, 7, 13, 21, 5, 19];

const inMemSingle = runModel(ckptFull, makePlan(fullTensors), TOKENS, false, false);
const opfsSingle = runModel(ckptSlim, makePlan(baseTensors), TOKENS, false, true);
const opfsBatched = runModel(ckptSlim, makePlan(baseTensors), TOKENS, true, true);

const diffSingle = maxDiff(inMemSingle.logits, opfsSingle.logits);
const diffBatched = maxDiff(inMemSingle.logits, opfsBatched.logits);
assert.ok(diffSingle < 1e-5, `OPFS single-token vs in-memory diff=${diffSingle}`);
assert.ok(diffBatched < 1e-5, `OPFS batched vs in-memory diff=${diffBatched}`);

assert.ok(opfsSingle.cache !== null, "OPFS ExpertLruCache must be instantiated");
const stats = opfsSingle.cache.stats();
assert.equal(stats.capacity, 2, "LRU cache capacity must be 2 slots");
assert.equal(stats.resident, 2, "LRU cache must hold 2 resident experts");
assert.ok(stats.misses > 0, `expected cache misses > 0, got ${stats.misses}`);
assert.ok(stats.evictions > 0, `expected cache evictions > 0 across 2 layers x 4 experts, got ${stats.evictions}`);


// T885.2.2: With 4 slots (>= topK * 2 layers), next-layer prefetchLayer() hook fires and boosts cache hits
const opfsPrefetch = runModel(ckptSlim, makePlan(baseTensors), TOKENS, false, true, 3);
const diffPrefetch = maxDiff(inMemSingle.logits, opfsPrefetch.logits);
assert.ok(diffPrefetch < 1e-5, `OPFS prefetch vs in-memory diff=${diffPrefetch}`);
assert.ok(opfsPrefetch.cache !== null);
const pStats = opfsPrefetch.cache.stats();
assert.ok(pStats.prefetches > 0, `expected next-layer prefetches > 0, got ${JSON.stringify(pStats)}`);
assert.ok(pStats.hits > 0, `expected hits > 0 with next-layer prefetching, got ${JSON.stringify(pStats)}`);

// T885.2.1: planMoeOffload() auto-detects offload need & bounded slot recommendation
const largePlan = planMoeOffload({
  checkpointBytes: 12 * 1024 ** 3,
  deviceMemoryGiB: 8,
  moe: { experts: 64, top_k: 4, shared: 0, expert_dim: 1024, shared_dim: 0, norm_topk: true },
  layers: 32,
  slotBytes: 12 * 1024 * 1024,
  recommendSlots: recommendExpertSlots,
});
assert.equal(largePlan.offload, true, "12 GiB MoE on 8 GiB device must enable OPFS offload");
assert.ok(largePlan.maxSlots >= 4 && largePlan.maxSlots <= 2048, `recommended slots out of range: ${largePlan.maxSlots}`);

const smallPlan = planMoeOffload({
  checkpointBytes: 512 * 1024 ** 2,
  deviceMemoryGiB: 8,
  moe: { experts: 8, top_k: 2, shared: 0, expert_dim: 512, shared_dim: 0, norm_topk: true },
  layers: 12,
  slotBytes: 2 * 1024 * 1024,
  recommendSlots: recommendExpertSlots,
});
assert.equal(smallPlan.offload, false, "512 MiB MoE on 8 GiB device fits in RAM without OPFS offload");

console.log(
  `opfs-moe-offload-check: ok (ckptSlim=${ckptSlim.byteLength}B vs ckptFull=${ckptFull.byteLength}B, singleDiff=${diffSingle.toExponential(2)}, batchedDiff=${diffBatched.toExponential(2)}, cache=${JSON.stringify(stats)})`,
);
