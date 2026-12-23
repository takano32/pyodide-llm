import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { NAMES, parseCpuFfnLayersParam } from "../../src/page/parameters.ts";
import { parseCpuFfnLayers } from "../../src/runtime/worker/request.ts";
import { gpuHoles } from "../../src/runtime/forward/alone.ts";
import { gpuOnlyPlan, planCpuFfnOffload } from "../../src/runtime/forward/aloneplan.ts";
import { executeHybridForward, isCpuFfnLayer, listCpuFfnLayers, splitHybridSegments } from "../../src/runtime/gpu/hybrid-ffn.ts";
import type { Header, Tensors } from "../../src/runtime/forward/aloneplan.ts";
import type { Matrices } from "../../src/runtime/contracts/gpu/protocol.ts";

test("T3175.1: planCpuFfnOffload auto-fits 30B Q4 into 8 GiB / 12 GiB / 24 GiB VRAM budgets", () => {
  const gib = 1024 ** 3;
  const ffnLayer = Math.round(0.22 * gib);
  const totalGpu = Math.round(16.4 * gib);

  // 8 GiB VRAM: offload enough trailing layers so GPU VRAM <= 8 GiB
  const p8 = planCpuFfnOffload({
    totalLayers: 48,
    totalGpuBytes: totalGpu,
    ffnBytesPerLayer: ffnLayer,
    vramBudgetBytes: 8 * gib,
    cpuFfnLayers: "auto",
  });
  assert.equal(p8.fitsVram, true);
  assert.ok(p8.gpuVramBytes <= 8 * gib);
  assert.ok(p8.cpuFfnCount >= 38 && p8.cpuFfnCount <= 48);
  assert.equal(p8.needsWasm64, true);
  assert.equal(p8.recommendedRamGb, 16);

  // 12 GiB VRAM with explicit 40 layers (--cpu-ffn 40)
  const p12 = planCpuFfnOffload({
    totalLayers: 48,
    totalGpuBytes: totalGpu,
    ffnBytesPerLayer: ffnLayer,
    vramBudgetBytes: 12 * gib,
    cpuFfnLayers: 40,
  });
  assert.equal(p12.cpuFfnCount, 40);
  assert.equal(p12.cpuFfnLayers[0], 8);
  assert.equal(p12.cpuFfnLayers[39], 47);
  assert.equal(p12.fitsVram, true);
  assert.ok(p12.gpuVramBytes < totalGpu - 7.5 * gib);

  // 24 GiB VRAM: fits entirely on GPU -> 0 CPU FFN layers
  const p24 = planCpuFfnOffload({
    totalLayers: 48,
    totalGpuBytes: totalGpu,
    ffnBytesPerLayer: ffnLayer,
    vramBudgetBytes: 24 * gib,
    cpuFfnLayers: "auto",
  });
  assert.equal(p24.cpuFfnCount, 0);
  assert.deepEqual(p24.cpuFfnLayers, []);
  assert.equal(p24.cpuRamBytes, 0);
  assert.equal(p24.needsWasm64, false);
});

test("T3175.1: gpuHoles and gpuOnlyPlan exclude CPU-offloaded FFN layers from GPU buffers", () => {
  const header: Header = [32, 64, 4, 4, 4, 64, 128];
  const mkTensor = (offset: number, shape: number[]): { offset: number; scales: number; shape: number[]; kind: "int8"; group: number } => {
    const vals = shape.reduce((a, b) => a * b, 1);
    return { offset, scales: offset + vals, shape, kind: "int8", group: 32 };
  };
  let cur = 1024;
  const alloc = (shape: number[]) => {
    const t = mkTensor(cur, shape);
    const vals = shape.reduce((a, b) => a * b, 1);
    cur = t.scales + (vals / 32) * 4;
    return t;
  };
  const tensors: Tensors = {
    token_embedding_table: alloc([64, 32]),
    wq: alloc([4, 32, 32]),
    wk: alloc([4, 32, 32]),
    wv: alloc([4, 32, 32]),
    wo: alloc([4, 32, 32]),
    w1: alloc([4, 64, 32]),
    w2: alloc([4, 32, 64]),
    w3: alloc([4, 64, 32]),
  };

  const fullHoles = gpuHoles(tensors);
  const fullBytes = fullHoles.reduce((s, [a, b]) => s + (b - a), 0);

  const partialHoles = gpuHoles(tensors, [2, 3]);
  const partialBytes = partialHoles.reduce((s, [a, b]) => s + (b - a), 0);
  assert.equal(fullBytes - partialBytes, 13824);

  const partialPlan = gpuOnlyPlan(header, tensors, {}, undefined, {}, [2, 3]);
  assert.equal(partialPlan.matrices.w1?.layers.length, 2);
  assert.deepEqual(partialPlan.matrices.w1?.at, [0, 1, -1, -1]);
  assert.equal(partialPlan.matrices.w2?.layers.length, 2);
  assert.deepEqual(partialPlan.matrices.w2?.at, [0, 1, -1, -1]);
  assert.equal(partialPlan.matrices.wq?.layers.length, 4);

  const allOffloadPlan = gpuOnlyPlan(header, tensors, {}, undefined, {}, [0, 1, 2, 3]);
  assert.equal(allOffloadPlan.matrices.w1, undefined);
  assert.equal(allOffloadPlan.matrices.w2, undefined);
  assert.equal(allOffloadPlan.matrices.w3, undefined);
  assert.equal(allOffloadPlan.matrices.wq?.layers.length, 4);
});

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

test("T3175.2: hybrid WebGPU Attention <-> CPU FFN matches all-GPU and all-CPU logits", async () => {
  const dim = 16, hidden = 48, vocab = 32, numLayers = 4;
  const layers = Array.from({ length: numLayers }, (_, l) => {
    const base = (l + 1) * 100;
    return {
      attNorm: Float32Array.from({ length: dim }, (_, i) => 0.9 + ((i + l) % 5) * 0.05),
      wq: makeWeights(dim * dim, base + 1),
      wk: makeWeights(dim * dim, base + 2),
      wv: makeWeights(dim * dim, base + 3),
      wo: makeWeights(dim * dim, base + 4),
      ffnNorm: Float32Array.from({ length: dim }, (_, i) => 0.95 + ((i + l) % 4) * 0.03),
      w1: makeWeights(hidden * dim, base + 5),
      w2: makeWeights(dim * hidden, base + 6),
      w3: makeWeights(hidden * dim, base + 7),
    };
  });
  const embedTable = makeWeights(vocab * dim, 11);
  const finalNorm = Float32Array.from({ length: dim }, () => 1.0);
  const lmHead = makeWeights(vocab * dim, 29);

  const runAttn = (l: number, x: Float32Array): Float32Array => {
    const layer = layers[l];
    const normed = rmsNorm(x, layer.attNorm);
    const q = matvec(layer.wq, dim, dim, normed);
    const k = matvec(layer.wk, dim, dim, normed);
    const v = matvec(layer.wv, dim, dim, normed);
    let dot = 0;
    for (let i = 0; i < dim; i++) dot += q[i] * k[i];
    const gate = 1 / (1 + Math.exp(-dot / Math.sqrt(dim)));
    const att = Float32Array.from({ length: dim }, (_, i) => v[i] * gate);
    const proj = matvec(layer.wo, dim, dim, att);
    return Float32Array.from({ length: dim }, (_, i) => x[i] + proj[i]);
  };
  const runFfn = (l: number, x: Float32Array): Float32Array => {
    const layer = layers[l];
    const normed = rmsNorm(x, layer.ffnNorm);
    const g = matvec(layer.w1, hidden, dim, normed);
    const u = matvec(layer.w3, hidden, dim, normed);
    const act = Float32Array.from({ length: hidden }, (_, i) => silu(g[i]) * u[i]);
    const down = matvec(layer.w2, dim, hidden, act);
    return Float32Array.from({ length: dim }, (_, i) => x[i] + down[i]);
  };
  const maxAbsDiff = (a: Float32Array, b: Float32Array): number => {
    let max = 0;
    for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
    return max;
  };

  const runMode = async (cpuFfnLayers: readonly number[]) => {
    const trace: string[] = [];
    const { logits } = await executeHybridForward<Float32Array, Float32Array>({
      totalLayers: numLayers,
      cpuFfnLayers,
      embed: () => embedTable.slice(7 * dim, 8 * dim),
      runGpuFullRange: (from, to, h) => {
        let cur = h;
        for (let l = from; l < to; l++) {
          trace.push(`gpu-full:${l}`);
          cur = runFfn(l, runAttn(l, cur));
        }
        return cur;
      },
      runGpuAttnOnly: (l, h) => {
        trace.push(`gpu-attn:${l}`);
        return runAttn(l, h);
      },
      runCpuFfn: (l, h) => {
        trace.push(`cpu-ffn:${l}`);
        return runFfn(l, new Float32Array(h));
      },
      runHead: (h) => matvec(lmHead, vocab, dim, rmsNorm(h, finalNorm)),
    });
    return { logits, trace };
  };

  const allGpu = await runMode([]);
  const allCpuFfn = await runMode([0, 1, 2, 3]);
  const trailingHybrid = await runMode([2, 3]);
  const interleavedHybrid = await runMode([1, 3]);

  assert.equal(maxAbsDiff(allGpu.logits, allCpuFfn.logits), 0);
  assert.equal(maxAbsDiff(allGpu.logits, trailingHybrid.logits), 0);
  assert.equal(maxAbsDiff(allGpu.logits, interleavedHybrid.logits), 0);
  assert.deepEqual(trailingHybrid.trace, ["gpu-full:0", "gpu-full:1", "gpu-attn:2", "cpu-ffn:2", "gpu-attn:3", "cpu-ffn:3"]);
  assert.deepEqual(interleavedHybrid.trace, ["gpu-full:0", "gpu-attn:1", "cpu-ffn:1", "gpu-full:2", "gpu-attn:3", "cpu-ffn:3"]);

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
});

test("T3175.3: CPU FFN URL parameter, worker parser, and index.html UI controls", () => {
  assert.equal(NAMES.cpuFfnLayers, "engine");
  assert.equal(parseCpuFfnLayersParam("auto"), "auto");
  assert.equal(parseCpuFfnLayersParam("40"), 40);
  assert.equal(parseCpuFfnLayersParam("0"), 0);
  assert.equal(parseCpuFfnLayersParam("-1"), undefined);
  assert.equal(parseCpuFfnLayersParam("999"), undefined);
  assert.equal(parseCpuFfnLayers("AUTO"), "auto");
  assert.equal(parseCpuFfnLayers("48"), 48);
  assert.equal(parseCpuFfnLayers(""), undefined);

  const html = readFileSync("index.html", "utf8");
  assert.ok(html.includes('id="cpu-ffn-mode"'));
  assert.ok(html.includes('id="cpu-ffn-layers"'));
  assert.ok(html.includes('id="cpu-ffn-ram-warning"'));
  assert.ok(html.includes("32 GB+ system RAM recommended"));
});
