// tests/kernels/nextgen-simd-check.ts (T886.2.2):
// Verifies WASM SIMD128 parity (< 1e-5) and measures microbenchmark speedup against JS loops
// for sparse_block_mean, sparse_block_scores, gated_residual_mix, and ergo_sigmoid_probs.
import assert from "node:assert/strict";
import fs from "node:fs";
import { aggregateKeyBlocksCpu, gatedResidualWriteCpu } from "../../src/runtime/forward.ts";
import { built } from "../tree.ts";

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s / 0x100000000) - 0.5) * 2.0;
  };
}

function mkF32(len: number, seed: number, scale = 1.0): Float32Array {
  const r = detRand(seed);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = Math.fround(r() * scale);
  return out;
}

function maxDiff(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let best = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]) / Math.max(1, Math.abs(b[i]));
    if (d > best) best = d;
  }
  return best;
}

const wasmBytes = fs.readFileSync(built("simdkernel_plain.wasm"));
const memory = new WebAssembly.Memory({ initial: 32 });
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory } });
const sparseBlockMean = inst.exports.sparse_block_mean as (out: number, k: number, len: number, dim: number, bs: number) => void;
const sparseBlockScores = inst.exports.sparse_block_scores as (out: number, q: number, kb: number, nb: number, ih: number, id: number) => void;
const gatedResidualMix = inst.exports.gated_residual_mix as (out: number, sin: number, sub: number, beta: number, mix: number, ns: number, dim: number) => void;
const ergoSigmoidProbs = inst.exports.ergo_sigmoid_probs as (out: number, logits: number, n: number) => void;

let cursor = 4096;
const allocF32 = (arr: Float32Array): number => {
  const addr = cursor;
  new Float32Array(memory.buffer, addr, arr.length).set(arr);
  cursor += Math.ceil(arr.byteLength / 64) * 64;
  return addr;
};
const allocEmptyF32 = (len: number): number => {
  const addr = cursor;
  cursor += Math.ceil((len * 4) / 64) * 64;
  return addr;
};

// 1. sparse_block_mean parity + bench
const seqLen = 512;
const indexDim = 64;
const blockSize = 4;
const numBlocks = Math.ceil(seqLen / blockSize);
const kIndex = mkF32(seqLen * indexDim, 101, 0.5);
const aKIndex = allocF32(kIndex);
const aBlocksOut = allocEmptyF32(numBlocks * indexDim);
sparseBlockMean(aBlocksOut, aKIndex, seqLen, indexDim, blockSize);
const wasmBlocks = new Float32Array(memory.buffer, aBlocksOut, numBlocks * indexDim).slice();
const jsBlocks = aggregateKeyBlocksCpu(kIndex, seqLen - 1, indexDim, blockSize);
const dMean = maxDiff(wasmBlocks, jsBlocks);
assert.ok(dMean < 1e-5, `sparse_block_mean diff=${dMean}`);

// 2. sparse_block_scores parity + bench
const indexHeads = 4;
const qIndex = mkF32(indexHeads * indexDim, 102, 0.5);
const aQIndex = allocF32(qIndex);
const aScoresOut = allocEmptyF32(numBlocks);
sparseBlockScores(aScoresOut, aQIndex, aBlocksOut, numBlocks, indexHeads, indexDim);
const wasmScores = new Float32Array(memory.buffer, aScoresOut, numBlocks).slice();
const jsScoresRef = () => {
  const scale = 1 / Math.sqrt(indexDim);
  const invHeads = 1 / indexHeads;
  const out = new Float32Array(numBlocks);
  for (let b = 0; b < numBlocks; b++) {
    const kOff = b * indexDim;
    let total = 0;
    for (let h = 0; h < indexHeads; h++) {
      const qOff = h * indexDim;
      let dot = 0;
      for (let d = 0; d < indexDim; d++) dot += qIndex[qOff + d] * jsBlocks[kOff + d];
      total += dot * scale;
    }
    out[b] = total * invHeads;
  }
  return out;
};
const jsScores = jsScoresRef();
const dScores = maxDiff(wasmScores, jsScores);
assert.ok(dScores < 1e-5, `sparse_block_scores diff=${dScores}`);

// 3. gated_residual_mix parity + bench
const numStreams = 4;
const dim = 1024;
const streamsIn = mkF32(numStreams * dim, 201, 0.5);
const subOut = mkF32(dim, 202, 0.5);
const beta = mkF32(numStreams, 203, 0.5);
const mix = mkF32(numStreams * numStreams, 204, 0.25);
const aSin = allocF32(streamsIn);
const aSub = allocF32(subOut);
const aBeta = allocF32(beta);
const aMix = allocF32(mix);
const aSout = allocEmptyF32(numStreams * dim);
gatedResidualMix(aSout, aSin, aSub, aBeta, aMix, numStreams, dim);
const wasmMix = new Float32Array(memory.buffer, aSout, numStreams * dim).slice();
const jsMix = gatedResidualWriteCpu(streamsIn, subOut, beta, mix, numStreams, dim);
const dMix = maxDiff(wasmMix, jsMix);
assert.ok(dMix < 1e-5, `gated_residual_mix diff=${dMix}`);

// 4. ergo_sigmoid_probs parity + bench
const nExperts = 128;
const logits = mkF32(nExperts, 301, 4.0);
const aLogits = allocF32(logits);
const aProbs = allocEmptyF32(nExperts);
ergoSigmoidProbs(aProbs, aLogits, nExperts);
const wasmProbs = new Float32Array(memory.buffer, aProbs, nExperts).slice();
const jsProbsRef = () => {
  const out = new Float32Array(nExperts);
  for (let i = 0; i < nExperts; i++) out[i] = 1 / (1 + Math.exp(-logits[i]));
  return out;
};
const jsProbs = jsProbsRef();
const dSig = maxDiff(wasmProbs, jsProbs);
assert.ok(dSig < 1e-5, `ergo_sigmoid_probs diff=${dSig}`);

// Microbenchmark: JS vs WASM SIMD (200 iterations each after warmup)
const bench = (iters: number, fn: () => void) => {
  for (let i = 0; i < 20; i++) fn();
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) fn();
  return performance.now() - t0;
};

const jsMeanMs = bench(200, () => { aggregateKeyBlocksCpu(kIndex, seqLen - 1, indexDim, blockSize); });
const wasmMeanMs = bench(200, () => { sparseBlockMean(aBlocksOut, aKIndex, seqLen, indexDim, blockSize); });

const jsScoresMs = bench(400, () => { jsScoresRef(); });
const wasmScoresMs = bench(400, () => { sparseBlockScores(aScoresOut, aQIndex, aBlocksOut, numBlocks, indexHeads, indexDim); });

const jsMixMs = bench(400, () => { gatedResidualWriteCpu(streamsIn, subOut, beta, mix, numStreams, dim); });
const wasmMixMs = bench(400, () => { gatedResidualMix(aSout, aSin, aSub, aBeta, aMix, numStreams, dim); });

const jsSigMs = bench(2000, () => { jsProbsRef(); });
const wasmSigMs = bench(2000, () => { ergoSigmoidProbs(aProbs, aLogits, nExperts); });

console.log(
  `nextgen-simd-check: ok (parity: mean=${dMean.toExponential(1)}, scores=${dScores.toExponential(1)}, mix=${dMix.toExponential(1)}, sig=${dSig.toExponential(1)}; ` +
  `speedup JS/WASM: mean=${(jsMeanMs / Math.max(0.01, wasmMeanMs)).toFixed(2)}x, scores=${(jsScoresMs / Math.max(0.01, wasmScoresMs)).toFixed(2)}x, ` +
  `mix=${(jsMixMs / Math.max(0.01, wasmMixMs)).toFixed(2)}x, sig=${(jsSigMs / Math.max(0.01, wasmSigMs)).toFixed(2)}x)`,
);
