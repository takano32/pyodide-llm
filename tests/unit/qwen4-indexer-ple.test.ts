import { describe, expect, it } from "vitest";
import {
  aggregateKeyBlocksCpu,
  createCheckpointSparseIndexer,
  projectIndexerQkCpu,
  selectSparseBlocksCpu,
  sparseAttentionCpu,
} from "../../src/runtime/forward/sparse-attn.ts";
import {
  createCheckpointNgramPle,
  qwen4PleEmbedCpu,
  qwen4PleStepCpu,
} from "../../src/runtime/forward/ngram-ple.ts";

describe("T3009.3 Qwen4 Sparse Attention Indexer (TS CPU)", () => {
  it("projects Q/K with RMSNorm and selects top-K blocks deterministically", () => {
    const dim = 8;
    const indexHeads = 2;
    const indexDim = 4;
    const xb = new Float32Array([1, -0.5, 0.25, 0.75, -1, 0.5, 0.2, -0.3]);
    const qProj = new Float32Array(indexHeads * indexDim * dim);
    const kProj = new Float32Array(indexDim * dim);
    for (let i = 0; i < qProj.length; i++) qProj[i] = ((i % 7) - 3) * 0.1;
    for (let i = 0; i < kProj.length; i++) kProj[i] = ((i % 5) - 2) * 0.1;
    const qNorm = new Float32Array(indexDim).fill(1.25);
    const kNorm = new Float32Array(indexDim).fill(0.8);

    const { qIndex, kIndex } = projectIndexerQkCpu({
      xb, qProj, kProj, qNorm, kNorm, dim, indexHeads, indexDim, eps: 1e-6,
    });
    expect(qIndex.length).toBe(indexHeads * indexDim);
    expect(kIndex.length).toBe(indexDim);
    for (const v of qIndex) expect(Number.isFinite(v)).toBe(true);
    for (const v of kIndex) expect(Number.isFinite(v)).toBe(true);

    // 6 positions -> 3 blocks of 2; make block 0 strongly aligned with qIndex mean
    const qMean = new Float32Array(indexDim);
    for (let h = 0; h < indexHeads; h++) {
      for (let d = 0; d < indexDim; d++) qMean[d] += qIndex[h * indexDim + d] / indexHeads;
    }
    const kCache = new Float32Array(6 * indexDim);
    for (let d = 0; d < indexDim; d++) {
      kCache[0 * indexDim + d] = qMean[d] * 4;
      kCache[1 * indexDim + d] = qMean[d] * 4;
      kCache[2 * indexDim + d] = -qMean[d] * 4;
      kCache[3 * indexDim + d] = -qMean[d] * 4;
      kCache[4 * indexDim + d] = kIndex[d];
      kCache[5 * indexDim + d] = kIndex[d];
    }

    const kBlocks = aggregateKeyBlocksCpu(kCache, 5, indexDim, 2);
    const selected = selectSparseBlocksCpu(qIndex, kBlocks, 3, indexHeads, indexDim, 2);
    expect(Array.from(selected)).toEqual([0, 2]);

    const q = new Float32Array(2 * 4).fill(0.5);
    const keys = new Float32Array(2 * 6 * 4).fill(0.25);
    const values = new Float32Array(2 * 6 * 4).fill(0.75);
    const out = sparseAttentionCpu({
      q, keys, values, selectedBlocks: selected, pos: 5, seqLen: 6,
      nHeads: 2, nKvHeads: 2, headSize: 4, blockSize: 2,
    });
    expect(out.length).toBe(8);
    for (const v of out) expect(v).toBeCloseTo(0.75, 4);
  });

  it("reads checkpoint indexer tensors from WASM-like memory and caches keys per layer", () => {
    const dim = 4;
    const indexHeads = 2;
    const indexDim = 4;
    const qSize = indexHeads * indexDim * dim;
    const kSize = indexDim * dim;
    const mem = new Float32Array(qSize + kSize + indexDim + indexDim);
    const qOff = 0;
    const kOff = qSize * 4;
    const qNormOff = (qSize + kSize) * 4;
    const kNormOff = (qSize + kSize + indexDim) * 4;
    for (let i = 0; i < qSize; i++) mem[i] = 0.25;
    for (let i = 0; i < kSize; i++) mem[qSize + i] = 0.5;
    mem.fill(1.0, qSize + kSize);

    const indexer = createCheckpointSparseIndexer({
      getMemoryF32: () => mem,
      qProjOff: qOff,
      kProjOff: kOff,
      qNormOff,
      kNormOff,
      attendingLayers: 1,
      seqLen: 8,
      dim,
      indexHeads,
      indexDim,
      eps: 1e-6,
    });

    const xb0 = new Float32Array([1, 2, 3, 4]);
    const res0 = indexer.projectAndCache(0, 0, xb0);
    expect(res0.qIndex.length).toBe(indexHeads * indexDim);
    expect(res0.kCache.subarray(0, indexDim).some((v) => v !== 0)).toBe(true);

    indexer.clear();
    expect(res0.kCache.every((v) => v === 0)).toBe(true);
  });
});

describe("T3009.3 Qwen4 N-gram PLE (TS CPU)", () => {
  it("computes multi-head N-gram lookup and causal gated Conv1D step", () => {
    const buckets = 16;
    const embedDim = 4;
    const dim = 6;
    const convKernel = 3;
    const table = new Float32Array(buckets * embedDim);
    for (let i = 0; i < table.length; i++) table[i] = ((i % 9) - 4) * 0.1;

    const embSingle = qwen4PleEmbedCpu({ tokens: [1, 2, 3], table, buckets, embedDim, n: 3 });
    const embMulti = qwen4PleEmbedCpu({
      tokens: [1, 2, 3],
      table,
      buckets,
      embedDim,
      n: 3,
      headVocabSizes: [8, 8],
      headOffsets: [0, 8],
      layerMultipliers: [131, 257],
    });
    expect(embSingle.length).toBe(embedDim);
    expect(embMulti.length).toBe(embedDim);

    const hidden = new Float32Array([0.5, -0.25, 0.75, -0.5, 0.2, 0.1]);
    const convState = new Float32Array((convKernel - 1) * dim);
    const pleKey = new Float32Array(dim * embedDim).fill(0.2);
    const pleValue = new Float32Array(dim * embedDim).fill(0.3);
    const pleConv1d = new Float32Array(convKernel * dim).fill(0.15);
    const ones = new Float32Array(dim).fill(1.0);

    const step1 = qwen4PleStepCpu({
      hidden,
      pleEmb: embMulti,
      convState,
      pleKey,
      pleValue,
      pleConv1d,
      pleNormConv: ones,
      pleNormKey: ones,
      pleNormQuery: ones,
      dim,
      embedDim,
      convKernel,
      eps: 1e-6,
    });
    expect(step1.out.length).toBe(dim);
    expect(step1.nextState.length).toBe((convKernel - 1) * dim);
    for (const v of step1.out) expect(Number.isFinite(v)).toBe(true);
    // First tap in nextState stays zero; newest tap holds gated value
    expect(step1.nextState.subarray(0, dim).every((v) => v === 0)).toBe(true);
    expect(step1.nextState.subarray(dim, 2 * dim).some((v) => v !== 0)).toBe(true);

    const step2 = qwen4PleStepCpu({
      hidden: step1.out,
      pleEmb: embMulti,
      convState: step1.nextState,
      pleKey,
      pleValue,
      pleConv1d,
      pleNormConv: ones,
      pleNormKey: ones,
      pleNormQuery: ones,
      dim,
      embedDim,
      convKernel,
      eps: 1e-6,
    });
    for (let d = 0; d < dim; d++) {
      expect(step2.nextState[d]).toBeCloseTo(step1.nextState[dim + d], 6);
    }
  });

  it("applies checkpoint N-gram PLE only on target layers and resets state cleanly", () => {
    const buckets = 8;
    const embedDim = 4;
    const dim = 4;
    const convKernel = 2;
    const tableLen = buckets * embedDim;
    const convLen = convKernel * dim;
    const projLen = dim * embedDim;
    const total = tableLen + convLen + projLen + projLen + 3 * dim;
    const mem = new Float32Array(total);
    let cursor = 0;
    const tableOff = cursor * 4;
    for (let i = 0; i < tableLen; i++) mem[cursor + i] = 0.25 + (i % 4) * 0.05;
    cursor += tableLen;
    const conv1dOff = cursor * 4;
    mem.fill(0.2, cursor, cursor + convLen);
    cursor += convLen;
    const keyOff = cursor * 4;
    mem.fill(0.3, cursor, cursor + projLen);
    cursor += projLen;
    const valueOff = cursor * 4;
    mem.fill(0.4, cursor, cursor + projLen);
    cursor += projLen;
    const normConvOff = cursor * 4;
    mem.fill(1.0, cursor, cursor + dim);
    cursor += dim;
    const normKeyOff = cursor * 4;
    mem.fill(1.0, cursor, cursor + dim);
    cursor += dim;
    const normQueryOff = cursor * 4;
    mem.fill(1.0, cursor, cursor + dim);

    const ple = createCheckpointNgramPle({
      getMemoryF32: () => mem,
      tableOff,
      conv1dOff,
      keyOff,
      valueOff,
      normConvOff,
      normKeyOff,
      normQueryOff,
      n: 3,
      buckets,
      dim,
      embedDim,
      convKernel,
      layers: [1],
      eps: 1e-6,
    });

    expect(ple.hasLayer(0)).toBe(false);
    expect(ple.hasLayer(1)).toBe(true);

    const h0 = new Float32Array([1, 0, -1, 0.5]);
    expect(ple.applyLayer(h0, [1, 2], 0)).toBe(false);
    expect(Array.from(h0)).toEqual([1, 0, -1, 0.5]);

    const h1 = new Float32Array([1, 0, -1, 0.5]);
    expect(ple.applyLayer(h1, [1, 2], 1)).toBe(true);
    const snap = h1.slice();

    ple.reset();
    const h1Replay = new Float32Array([1, 0, -1, 0.5]);
    expect(ple.applyLayer(h1Replay, [1, 2], 1)).toBe(true);
    for (let i = 0; i < dim; i++) {
      expect(h1Replay[i]).toBeCloseTo(snap[i], 6);
    }
  });
});
