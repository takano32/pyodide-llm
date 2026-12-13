// tests/unit/kernels-kernel-nextgen.test.ts (T1918):
// Static audit and live WASM contract tests for kernels/kernel/nextgen.ts and prebuilt simdkernel_*.wasm variants.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SRC_PATH = path.join(ROOT, "kernels/kernel/nextgen.ts");
const BUILT_DIR = path.join(ROOT, "src/runtime/built");
const SOURCE = fs.readFileSync(SRC_PATH, "utf8");

const SIMDKERNEL_VARIANTS = [
  "simdkernel_plain.wasm",
  "simdkernel_plain64.wasm",
  "simdkernel_shared.wasm",
  "simdkernel_shared64.wasm",
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
] as const;

describe("kernels/kernel/nextgen.ts static audit", () => {
  it("exports all 4 nextgen routines with WASM64 usize pointer signatures and widened stride arithmetic", () => {
    expect(SOURCE).toContain("export function sparse_block_mean(");
    expect(SOURCE).toContain("export function sparse_block_scores(");
    expect(SOURCE).toContain("export function gated_residual_mix(");
    expect(SOURCE).toContain("export function ergo_sigmoid_probs(");

    for (const ptrParam of [
      "outBlocks: usize,",
      "kIndex: usize,",
      "outScores: usize,",
      "qIndex: usize,",
      "kBlocks: usize,",
      "streamsOut: usize,",
      "streamsIn: usize,",
      "sublayerOut: usize,",
      "beta: usize,",
      "mix: usize,",
      "outProbs: usize, logits: usize",
    ]) {
      expect(SOURCE).toContain(ptrParam);
    }

    expect(SOURCE).toContain("const rowBytes: usize = <usize>indexDim << 2;");
    expect(SOURCE).toContain("const rowBytes: usize = <usize>dim << 2;");
    expect(SOURCE).toContain("outBlocks + (<usize>b) * rowBytes");
    expect(SOURCE).toContain("kIndex + (<usize>t) * rowBytes + dBytes");
    expect(SOURCE).toContain("store<f32>(outScores + (<usize>b << 2), total * scale);");
    expect(SOURCE).toContain("streamsOut + (<usize>i) * rowBytes");
    expect(SOURCE).toContain("streamsIn + (<usize>j) * rowBytes + off");
  });

  it("uses zero static data segments and pairs every 4-lane SIMD loop with a scalar tail loop", () => {
    expect(SOURCE).not.toContain("memory.data");
    expect(SOURCE).toContain('import { fexp, hsum, vexp } from "./math";');
    // Partial final block clamp in sparse_block_mean
    expect(SOURCE).toContain("const end = start + blockSize < len ? start + blockSize : len;");
    // 4-lane SIMD loops paired with scalar tails across all 4 kernels
    const simdLoops = SOURCE.match(/for\s*\(\s*;\s*[di]\s*\+\s*4\s*<=\s*\w+;\s*[di]\s*\+=\s*4\s*\)/g) ?? [];
    const tailLoops = SOURCE.match(/for\s*\(\s*;\s*[di]\s*<\s*\w+;\s*[di]\+\+\s*\)/g) ?? [];
    expect(simdLoops).toHaveLength(4);
    expect(tailLoops).toHaveLength(4);
  });
});

describe("prebuilt simdkernel_*.wasm sanity and live nextgen execution", () => {
  it("verifies all 8 simdkernel_*.wasm variants exist with valid WASM headers and bounded sizes", () => {
    for (const file of SIMDKERNEL_VARIANTS) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath)).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect([...bytes.subarray(0, 8)]).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
      expect(bytes.byteLength).toBeGreaterThan(10_000);
      expect(bytes.byteLength).toBeLessThan(256 * 1024);
    }
  });

  it("executes sparse_block_mean, sparse_block_scores, gated_residual_mix, and ergo_sigmoid_probs with SIMD + tail dimensions", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });

    const sparseBlockMean = instance.exports.sparse_block_mean;
    const sparseBlockScores = instance.exports.sparse_block_scores;
    const gatedResidualMix = instance.exports.gated_residual_mix;
    const ergoSigmoidProbs = instance.exports.ergo_sigmoid_probs;

    expect(typeof sparseBlockMean).toBe("function");
    expect(typeof sparseBlockScores).toBe("function");
    expect(typeof gatedResidualMix).toBe("function");
    expect(typeof ergoSigmoidProbs).toBe("function");
    if (
      typeof sparseBlockMean !== "function" ||
      typeof sparseBlockScores !== "function" ||
      typeof gatedResidualMix !== "function" ||
      typeof ergoSigmoidProbs !== "function"
    ) {
      return;
    }

    // 1. sparse_block_mean: len=5, indexDim=7 (4 SIMD + 3 tail), blockSize=3 -> 2 blocks (3 tokens, 2 tokens)
    const kIndexOff = 0;
    const outBlocksOff = 1024;
    const len = 5;
    const indexDim = 7;
    const blockSize = 3;
    const kIndex = new Float32Array(memory.buffer, kIndexOff, len * indexDim);
    for (let t = 0; t < len; t++) {
      for (let d = 0; d < indexDim; d++) {
        kIndex[t * indexDim + d] = t + 1 + d * 0.1;
      }
    }
    Reflect.apply(sparseBlockMean, undefined, [outBlocksOff, kIndexOff, len, indexDim, blockSize]);
    const outBlocks = new Float32Array(memory.buffer, outBlocksOff, 2 * indexDim);
    // Block 0 mean of tokens 0,1,2 -> (1+2+3)/3 + d*0.1 = 2 + d*0.1
    // Block 1 mean of tokens 3,4 -> (4+5)/2 + d*0.1 = 4.5 + d*0.1
    for (let d = 0; d < indexDim; d++) {
      expect(outBlocks[d]).toBeCloseTo(2 + d * 0.1, 5);
      expect(outBlocks[indexDim + d]).toBeCloseTo(4.5 + d * 0.1, 5);
    }

    // 2. sparse_block_scores: numBlocks=2, indexHeads=2, indexDim=7
    const qIndexOff = 2048;
    const outScoresOff = 3072;
    const indexHeads = 2;
    const qIndex = new Float32Array(memory.buffer, qIndexOff, indexHeads * indexDim);
    for (let h = 0; h < indexHeads; h++) {
      for (let d = 0; d < indexDim; d++) {
        qIndex[h * indexDim + d] = (h + 1) * 0.5;
      }
    }
    Reflect.apply(sparseBlockScores, undefined, [outScoresOff, qIndexOff, outBlocksOff, 2, indexHeads, indexDim]);
    const outScores = new Float32Array(memory.buffer, outScoresOff, 2);
    const scale = 1 / Math.sqrt(indexDim) / indexHeads;
    for (let b = 0; b < 2; b++) {
      let expected = 0;
      for (let h = 0; h < indexHeads; h++) {
        for (let d = 0; d < indexDim; d++) {
          expected += (qIndex[h * indexDim + d] ?? 0) * (outBlocks[b * indexDim + d] ?? 0);
        }
      }
      expect(outScores[b]).toBeCloseTo(expected * scale, 4);
    }

    // 3. gated_residual_mix: numStreams=2, dim=5 (4 SIMD + 1 tail)
    const streamsInOff = 4096;
    const sublayerOff = 4608;
    const betaOff = 5120;
    const mixOff = 5632;
    const streamsOutOff = 6144;
    const numStreams = 2;
    const dim = 5;
    new Float32Array(memory.buffer, streamsInOff, numStreams * dim).set([1, 2, 3, 4, 5, 10, 20, 30, 40, 50]);
    new Float32Array(memory.buffer, sublayerOff, dim).set([0.5, 1, 1.5, 2, 2.5]);
    new Float32Array(memory.buffer, betaOff, numStreams).set([2, -1]);
    new Float32Array(memory.buffer, mixOff, numStreams * numStreams).set([0.5, 0.25, 0.1, 0.9]);
    Reflect.apply(gatedResidualMix, undefined, [
      streamsOutOff,
      streamsInOff,
      sublayerOff,
      betaOff,
      mixOff,
      numStreams,
      dim,
    ]);
    const streamsOut = new Float32Array(memory.buffer, streamsOutOff, numStreams * dim);
    // Stream 0, d=0: 2*0.5 + 0.5*1 + 0.25*10 = 4.0; d=4: 2*2.5 + 0.5*5 + 0.25*50 = 20.0
    expect(streamsOut[0]).toBeCloseTo(4.0, 5);
    expect(streamsOut[4]).toBeCloseTo(20.0, 5);
    // Stream 1, d=0: -1*0.5 + 0.1*1 + 0.9*10 = 8.6; d=4: -1*2.5 + 0.1*5 + 0.9*50 = 43.0
    expect(streamsOut[5]).toBeCloseTo(8.6, 5);
    expect(streamsOut[9]).toBeCloseTo(43.0, 5);

    // 4. ergo_sigmoid_probs: n=7 (4 SIMD + 3 tail), including extreme logits and n=0 boundary
    const logitsOff = 7168;
    const probsOff = 7680;
    const logits = new Float32Array(memory.buffer, logitsOff, 7);
    logits.set([-20, -2, -0.5, 0, 0.5, 2, 20]);
    Reflect.apply(ergoSigmoidProbs, undefined, [probsOff, logitsOff, 7]);
    const probs = new Float32Array(memory.buffer, probsOff, 7);
    for (let i = 0; i < 7; i++) {
      const v = logits[i] ?? 0;
      const expected = 1 / (1 + Math.exp(-v));
      expect(Number.isFinite(probs[i])).toBe(true);
      expect(probs[i]).toBeCloseTo(expected, 4);
    }

    // Zero-length call does not overwrite existing output
    const sentinel = probs[0];
    Reflect.apply(ergoSigmoidProbs, undefined, [probsOff, logitsOff, 0]);
    expect(probs[0]).toBe(sentinel);
  });
});
