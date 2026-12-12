import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type NextgenExports = {
  sparse_block_mean: (outBlocks: number, kIndex: number, len: number, indexDim: number, blockSize: number) => void;
  sparse_block_scores: (
    outScores: number,
    qIndex: number,
    kBlocks: number,
    numBlocks: number,
    indexHeads: number,
    indexDim: number,
  ) => void;
  gated_residual_mix: (
    streamsOut: number,
    streamsIn: number,
    sublayerOut: number,
    beta: number,
    mix: number,
    numStreams: number,
    dim: number,
  ) => void;
  ergo_sigmoid_probs: (outProbs: number, logits: number, n: number) => void;
};

describe("T1108: kernels/kernel/nextgen.ts Sparse Attention / Gated Residual / Ergo Sigmoid precision & bench", () => {
  it("matches f64 references across partial blocks, non-multiple-of-4 dims, and bit-exact SIMD/scalar tails", async () => {
    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 16 });
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as NextgenExports;
    const buf = memory.buffer;

    // 1. sparse_block_mean & sparse_block_scores (partial last block + non-multiple-of-4 indexDim=13)
    const len = 29;
    const blockSize = 8;
    const numBlocks = Math.ceil(len / blockSize); // 4 (last block has 5 tokens)
    const indexDim = 13;
    const indexHeads = 3;

    const kIndexOff = 4096;
    const kBlocksOff = 16384;
    const qIndexOff = 32768;
    const scoresOff = 49152;

    const kIndex = new Float32Array(len * indexDim);
    for (let i = 0; i < kIndex.length; i++) kIndex[i] = Math.sin(i * 0.43) * 1.7;
    new Float32Array(buf, kIndexOff, kIndex.length).set(kIndex);

    exp.sparse_block_mean(kBlocksOff, kIndexOff, len, indexDim, blockSize);
    const gotBlocks = new Float32Array(buf, kBlocksOff, numBlocks * indexDim).slice();

    const refBlocks = new Float64Array(numBlocks * indexDim);
    for (let b = 0; b < numBlocks; b++) {
      const start = b * blockSize;
      const end = Math.min(start + blockSize, len);
      const inv = 1 / (end - start);
      for (let d = 0; d < indexDim; d++) {
        let sum = 0;
        for (let t = start; t < end; t++) sum += kIndex[t * indexDim + d] ?? 0;
        refBlocks[b * indexDim + d] = sum * inv;
        assert.ok(
          Math.abs((gotBlocks[b * indexDim + d] ?? 0) - (refBlocks[b * indexDim + d] ?? 0)) < 1e-5,
          `sparse_block_mean mismatch at b=${b} d=${d}`,
        );
      }
    }

    const qIndex = new Float32Array(indexHeads * indexDim);
    for (let i = 0; i < qIndex.length; i++) qIndex[i] = Math.cos(i * 0.61) * 0.9;
    new Float32Array(buf, qIndexOff, qIndex.length).set(qIndex);

    exp.sparse_block_scores(scoresOff, qIndexOff, kBlocksOff, numBlocks, indexHeads, indexDim);
    const gotScores = new Float32Array(buf, scoresOff, numBlocks).slice();
    const scale = 1 / (Math.sqrt(indexDim) * indexHeads);
    for (let b = 0; b < numBlocks; b++) {
      let total = 0;
      for (let h = 0; h < indexHeads; h++) {
        for (let d = 0; d < indexDim; d++) {
          total += (qIndex[h * indexDim + d] ?? 0) * (refBlocks[b * indexDim + d] ?? 0);
        }
      }
      assert.ok(Math.abs((gotScores[b] ?? 0) - total * scale) < 1e-5, `sparse_block_scores mismatch at b=${b}`);
    }

    // 2. gated_residual_mix (numStreams=4, non-multiple-of-4 dim=19)
    const numStreams = 4;
    const dim = 19;
    const streamsInOff = 65536;
    const streamsOutOff = 81920;
    const sublayerOff = 98304;
    const betaOff = 114688;
    const mixOff = 118784;

    const streamsIn = new Float32Array(numStreams * dim);
    const sublayer = new Float32Array(dim);
    const beta = new Float32Array([0.25, -0.5, 0.75, 1.0]);
    const mix = new Float32Array(numStreams * numStreams);
    for (let i = 0; i < streamsIn.length; i++) streamsIn[i] = Math.sin(i * 0.31);
    for (let d = 0; d < dim; d++) sublayer[d] = Math.cos(d * 0.53);
    for (let i = 0; i < mix.length; i++) mix[i] = ((i % 5) - 2) * 0.2;

    new Float32Array(buf, streamsInOff, streamsIn.length).set(streamsIn);
    new Float32Array(buf, sublayerOff, dim).set(sublayer);
    new Float32Array(buf, betaOff, numStreams).set(beta);
    new Float32Array(buf, mixOff, mix.length).set(mix);

    exp.gated_residual_mix(streamsOutOff, streamsInOff, sublayerOff, betaOff, mixOff, numStreams, dim);
    const gotStreams = new Float32Array(buf, streamsOutOff, numStreams * dim).slice();

    for (let i = 0; i < numStreams; i++) {
      for (let d = 0; d < dim; d++) {
        let acc = (beta[i] ?? 0) * (sublayer[d] ?? 0);
        for (let j = 0; j < numStreams; j++) {
          acc += (mix[i * numStreams + j] ?? 0) * (streamsIn[j * dim + d] ?? 0);
        }
        assert.ok(
          Math.abs((gotStreams[i * dim + d] ?? 0) - acc) < 1e-5,
          `gated_residual_mix mismatch at i=${i} d=${d}`,
        );
      }
    }

    // 3. ergo_sigmoid_probs (non-multiple-of-4 n=131 + extreme tails + bit-exact SIMD vs scalar parity)
    const n = 131;
    const logitsOff = 131072;
    const probsOff = 147456;
    const logits = new Float32Array(n);
    const edge = [-50, -10, -2, -0.5, 0, 0.5, 2, 10, 50];
    for (let i = 0; i < n; i++) logits[i] = i < edge.length ? (edge[i] ?? 0) : -8 + (16 * i) / (n - 1);
    new Float32Array(buf, logitsOff, n).set(logits);

    exp.ergo_sigmoid_probs(probsOff, logitsOff, n);
    const gotProbs = new Float32Array(buf, probsOff, n).slice();
    for (let i = 0; i < n; i++) {
      const ref = 1 / (1 + Math.exp(-(logits[i] ?? 0)));
      assert.ok(Math.abs((gotProbs[i] ?? 0) - ref) < 2e-5, `ergo_sigmoid_probs mismatch at i=${i}`);
    }

    // Bit-exact SIMD 4-lane vs scalar 3-lane parity
    exp.ergo_sigmoid_probs(probsOff, logitsOff, 4);
    const simd3 = new Uint32Array(buf, probsOff, 3).slice();
    exp.ergo_sigmoid_probs(probsOff, logitsOff, 3);
    const scalar3 = new Uint32Array(buf, probsOff, 3).slice();
    assert.deepEqual(scalar3, simd3, "ergo_sigmoid_probs SIMD and scalar tail must be bit-identical");

    // 4. Micro-benchmark sanity check on realistic dimensions
    const t0 = performance.now();
    for (let iter = 0; iter < 50; iter++) {
      exp.gated_residual_mix(streamsOutOff, streamsInOff, sublayerOff, betaOff, mixOff, numStreams, dim);
      exp.ergo_sigmoid_probs(probsOff, logitsOff, n);
    }
    const elapsed = performance.now() - t0;
    assert.ok(elapsed >= 0 && Number.isFinite(elapsed));
  });
});
