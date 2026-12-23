import test from "node:test";
import assert from "node:assert/strict";
import { executeHybridForward, isCpuFfnLayer, listCpuFfnLayers, splitHybridSegments } from "../../src/runtime/gpu/hybrid-ffn.ts";
import { gpuOnlyPlan, planCpuFfnOffload } from "../../src/runtime/forward/aloneplan.ts";
import type { Matrices } from "../../src/runtime/contracts/gpu/protocol.ts";

// Deterministic PRNG for synthetic transformer weights
function makeWeights(size: number, seed: number): Float32Array {
  const out = new Float32Array(size);
  let s = seed >>> 0;
  for (let i = 0; i < size; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = ((s / 0xffffffff) - 0.5) * 0.25;
  }
  return out;
}

function rmsNorm(x: Float32Array, w: Float32Array, eps = 1e-5): Float32Array {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / x.length + eps);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * w[i];
  return out;
}

function matvec(W: Float32Array, rows: number, cols: number, x: Float32Array): Float32Array {
  const out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) sum += W[base + c] * x[c];
    out[r] = sum;
  }
  return out;
}

function silu(v: number): number {
  return v / (1 + Math.exp(-v));
}

type SyntheticLayer = {
  readonly attNorm: Float32Array;
  readonly wq: Float32Array;
  readonly wk: Float32Array;
  readonly wv: Float32Array;
  readonly wo: Float32Array;
  readonly ffnNorm: Float32Array;
  readonly w1: Float32Array;
  readonly w2: Float32Array;
  readonly w3: Float32Array;
};

type SyntheticModel = {
  readonly dim: number;
  readonly hidden: number;
  readonly vocab: number;
  readonly layers: readonly SyntheticLayer[];
  readonly embedTable: Float32Array;
  readonly finalNorm: Float32Array;
  readonly lmHead: Float32Array;
};

function createSyntheticModel(numLayers: number, dim: number, hidden: number, vocab: number): SyntheticModel {
  const layers: SyntheticLayer[] = [];
  for (let l = 0; l < numLayers; l++) {
    const base = (l + 1) * 100;
    layers.push({
      attNorm: Float32Array.from({ length: dim }, (_, i) => 0.9 + ((i + l) % 5) * 0.05),
      wq: makeWeights(dim * dim, base + 1),
      wk: makeWeights(dim * dim, base + 2),
      wv: makeWeights(dim * dim, base + 3),
      wo: makeWeights(dim * dim, base + 4),
      ffnNorm: Float32Array.from({ length: dim }, (_, i) => 0.95 + ((i + l) % 4) * 0.03),
      w1: makeWeights(hidden * dim, base + 5),
      w2: makeWeights(dim * hidden, base + 6),
      w3: makeWeights(hidden * dim, base + 7),
    });
  }
  return {
    dim,
    hidden,
    vocab,
    layers,
    embedTable: makeWeights(vocab * dim, 11),
    finalNorm: Float32Array.from({ length: dim }, () => 1.0),
    lmHead: makeWeights(vocab * dim, 29),
  };
}

function runAttnSublayer(model: SyntheticModel, l: number, x: Float32Array): Float32Array {
  const layer = model.layers[l];
  const normed = rmsNorm(x, layer.attNorm);
  const q = matvec(layer.wq, model.dim, model.dim, normed);
  const k = matvec(layer.wk, model.dim, model.dim, normed);
  const v = matvec(layer.wv, model.dim, model.dim, normed);
  // Single-token self-attention: score = q·k / sqrt(dim), softmax([score]) = 1.0 -> att = v (scaled by soft gate for sensitivity)
  let dot = 0;
  for (let i = 0; i < model.dim; i++) dot += q[i] * k[i];
  const gate = 1 / (1 + Math.exp(-dot / Math.sqrt(model.dim)));
  const att = new Float32Array(model.dim);
  for (let i = 0; i < model.dim; i++) att[i] = v[i] * gate;
  const proj = matvec(layer.wo, model.dim, model.dim, att);
  const out = new Float32Array(model.dim);
  for (let i = 0; i < model.dim; i++) out[i] = x[i] + proj[i];
  return out;
}

function runFfnSublayer(model: SyntheticModel, l: number, x: Float32Array): Float32Array {
  const layer = model.layers[l];
  const normed = rmsNorm(x, layer.ffnNorm);
  const gate = matvec(layer.w1, model.hidden, model.dim, normed);
  const up = matvec(layer.w3, model.hidden, model.dim, normed);
  const act = new Float32Array(model.hidden);
  for (let i = 0; i < model.hidden; i++) act[i] = silu(gate[i]) * up[i];
  const down = matvec(layer.w2, model.dim, model.hidden, act);
  const out = new Float32Array(model.dim);
  for (let i = 0; i < model.dim; i++) out[i] = x[i] + down[i];
  return out;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > max) max = d;
  }
  return max;
}

test("T3175.2: hybrid WebGPU Attention <-> CPU FFN matches all-GPU and all-CPU logits", async () => {
  const model = createSyntheticModel(4, 16, 48, 32);
  const tokenId = 7;

  const runMode = async (cpuFfnLayers: readonly number[]) => {
    const trace: string[] = [];
    const { logits, segments } = await executeHybridForward<Float32Array, Float32Array>({
      totalLayers: model.layers.length,
      cpuFfnLayers,
      embed: () => model.embedTable.slice(tokenId * model.dim, (tokenId + 1) * model.dim),
      runGpuFullRange: (from, to, hidden) => {
        let cur = hidden;
        for (let l = from; l < to; l++) {
          trace.push(`gpu-full:${l}`);
          cur = runFfnSublayer(model, l, runAttnSublayer(model, l, cur));
        }
        return cur;
      },
      runGpuAttnOnly: (layer, hidden) => {
        trace.push(`gpu-attn:${layer}`);
        return runAttnSublayer(model, layer, hidden);
      },
      runCpuFfn: (layer, hidden) => {
        trace.push(`cpu-ffn:${layer}`);
        // Simulate GPU->CPU Float32Array copy round-trip
        const copy = new Float32Array(hidden);
        return runFfnSublayer(model, layer, copy);
      },
      runHead: (hidden) => matvec(model.lmHead, model.vocab, model.dim, rmsNorm(hidden, model.finalNorm)),
    });
    return { logits, segments, trace };
  };

  const allGpu = await runMode([]);
  const allCpuFfn = await runMode([0, 1, 2, 3]);
  const trailingHybrid = await runMode([2, 3]);
  const interleavedHybrid = await runMode([1, 3]);

  assert.equal(maxAbsDiff(allGpu.logits, allCpuFfn.logits), 0);
  assert.equal(maxAbsDiff(allGpu.logits, trailingHybrid.logits), 0);
  assert.equal(maxAbsDiff(allGpu.logits, interleavedHybrid.logits), 0);

  assert.deepEqual(allGpu.trace, ["gpu-full:0", "gpu-full:1", "gpu-full:2", "gpu-full:3"]);
  assert.deepEqual(trailingHybrid.trace, [
    "gpu-full:0",
    "gpu-full:1",
    "gpu-attn:2",
    "cpu-ffn:2",
    "gpu-attn:3",
    "cpu-ffn:3",
  ]);
  assert.deepEqual(interleavedHybrid.trace, [
    "gpu-full:0",
    "gpu-attn:1",
    "cpu-ffn:1",
    "gpu-full:2",
    "gpu-attn:3",
    "cpu-ffn:3",
  ]);
});

test("T3175.2: isCpuFfnLayer, listCpuFfnLayers, splitHybridSegments, and VRAM reduction", () => {
  const matrices: Matrices = {
    wq: { rows: 64, n: 64, packing: "int8", layers: [[0, 1], [2, 3], [4, 5], [6, 7]] },
    w1: { rows: 128, n: 64, packing: "int8", layers: [[0, 1], [2, 3]], at: [0, 1, -1, -1] },
    w2: { rows: 64, n: 128, packing: "int8", layers: [[0, 1], [2, 3]], at: [0, 1, -1, -1] },
    w3: { rows: 128, n: 64, packing: "int8", layers: [[0, 1], [2, 3]], at: [0, 1, -1, -1] },
  };
  assert.equal(isCpuFfnLayer(matrices, 0), false);
  assert.equal(isCpuFfnLayer(matrices, 2), true);
  assert.deepEqual(listCpuFfnLayers(4, matrices), [2, 3]);
  assert.deepEqual(splitHybridSegments(4, [2, 3]), [
    { kind: "gpu-full", from: 0, to: 2 },
    { kind: "gpu-attn-only", layer: 2 },
    { kind: "cpu-ffn", layer: 2 },
    { kind: "gpu-attn-only", layer: 3 },
    { kind: "cpu-ffn", layer: 3 },
  ]);

  // Verify VRAM reduction on 30B 48-layer QAT-Q4_K profile (12 GiB VRAM -> 40 CPU-FFN layers)
  const gib = 1024 ** 3;
  const ffnBytes = Array.from({ length: 48 }, () => Math.round(0.2 * gib));
  const totalBefore = Math.round(6.0 * gib) + ffnBytes.reduce((a, b) => a + b, 0);
  const plan12 = planCpuFfnOffload({
    totalLayers: 48,
    ffnBytesPerLayer: ffnBytes,
    totalGpuBytes: totalBefore,
    vramBudgetBytes: 12 * gib,
    cpuFfnLayers: 40,
  });
  assert.ok(plan12.gpuVramBytes < totalBefore - 7.5 * gib);
  assert.ok(plan12.gpuVramBytes <= 12 * gib);
  assert.equal(plan12.cpuFfnLayers.length, 40);

  // Verify gpuOnlyPlan drops offloaded FFN layers from GPU matrices
  const mkTensor = (offset: number, shape: number[]) => {
    const vals = shape.reduce((a, b) => a * b, 1);
    return { offset, scales: offset + vals, shape, kind: "int8" as const, group: 32 };
  };
  let cur = 1024;
  const alloc = (shape: number[]) => {
    const t = mkTensor(cur, shape);
    const vals = shape.reduce((a, b) => a * b, 1);
    cur = t.scales + (vals / 32) * 4;
    return t;
  };
  const header = { arch: "llama", n_layers: 4, dim: 64, hidden_dim: 128, n_heads: 4, n_kv_heads: 4, vocab_size: 32, seq_len: 128, shared_classifier: true };
  const tensors = {
    token_embedding_table: alloc([32, 64]),
    wq: alloc([4, 64, 64]),
    w1: alloc([4, 128, 64]),
    w2: alloc([4, 64, 128]),
    w3: alloc([4, 128, 64]),
  };
  const fullPlan = gpuOnlyPlan(header, tensors, {}, undefined, {}, []);
  const offloadedAllPlan = gpuOnlyPlan(header, tensors, {}, undefined, {}, [0, 1, 2, 3]);
  assert.ok(fullPlan.matrices.w1 !== undefined);
  assert.equal(offloadedAllPlan.matrices.w1, undefined);
  assert.equal(offloadedAllPlan.matrices.w2, undefined);
  assert.equal(offloadedAllPlan.matrices.w3, undefined);
  assert.ok(offloadedAllPlan.matrices.wq !== undefined);
});
