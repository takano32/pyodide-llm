/** T3009.4: TypeScript runtime tests for Qwen4 linear-attention sigmoid norm gating and HC + N-gram PLE interaction. */
import { describe, expect, it } from "vitest";
import { linear } from "../../src/runtime/forward/linear.ts";
import { qwen4PleEmbedCpu, qwen4PleStepCpu } from "../../src/runtime/forward/ngram-ple.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";

describe("T3009.4 Qwen4 linear-attention norm_gate", () => {
  const makeSizes = (normGate?: "silu" | "sigmoid"): Sizes => ({
    dim: 16,
    hidden: 32,
    layers: 4,
    heads: 2,
    kvHeads: 1,
    headSize: 8,
    seqLen: 32,
    widths: {
      q: 16,
      kv: 8,
      linear: { mixed: 32, keys: 8, read: 16 },
    },
    numbers: {
      linear: {
        every: 4,
        key_heads: 2,
        value_heads: 4,
        key_dim: 4,
        value_dim: 4,
        conv: 4,
        ...(normGate ? { norm_gate: normGate } : {}),
      },
      convolution: null,
      tiled: null,
    },
    gate: true,
    headGate: false,
    postNorm: false,
    subNorm: false,
    bias: false,
    qkNorm: true,
    positions: false,
    layerNorm: false,
    gatedFfn: true,
    parallel: false,
    wide: null,
    double: null,
    kvShared: null,
    perLayer: 0,
    moe: null,
    sparseAttn: null,
    gatedResidual: null,
    ngramPle: null,
  });

  it("propagates normGate='sigmoid' to GPU linear plan and omits it for default silu", () => {
    const planFn = linear.gpu?.plan;
    expect(planFn).toBeDefined();
    if (!planFn) return;

    const siluPlan = planFn(makeSizes());
    expect(siluPlan.linear).toEqual({
      keyHeads: 2,
      valueHeads: 4,
      keyDim: 4,
      valueDim: 4,
      taps: 4,
    });
    expect("normGate" in (siluPlan.linear ?? {})).toBe(false);

    const sigPlan = planFn(makeSizes("sigmoid"));
    expect(sigPlan.linear).toEqual({
      keyHeads: 2,
      valueHeads: 4,
      keyDim: 4,
      valueDim: 4,
      taps: 4,
      normGate: "sigmoid",
    });
  });
});

describe("T3009.4 Qwen4 multi-stream HC + N-gram PLE CPU parity", () => {
  it("concatenates per-head N-gram embeddings when projDim === numHeads * embedDim", () => {
    const buckets = 32;
    const embedDim = 4;
    const headVocabSizes = [7, 11, 13, 17];
    const headOffsets = [0, 7, 18, 15];
    const layerMultipliers = [131, 257, 521, 1031];
    const projDim = headVocabSizes.length * embedDim;
    const table = Float32Array.from({ length: buckets * embedDim }, (_, i) => ((i % 19) - 9) * 0.05);

    const concat = qwen4PleEmbedCpu({
      tokens: [1, 2, 3],
      table,
      buckets,
      embedDim,
      n: 3,
      headVocabSizes,
      headOffsets,
      layerMultipliers,
      projDim,
    });
    expect(concat.length).toBe(projDim);
    for (let i = 0; i < concat.length; i++) expect(Number.isFinite(concat[i])).toBe(true);

    const avg = qwen4PleEmbedCpu({
      tokens: [1, 2, 3],
      table,
      buckets,
      embedDim,
      n: 3,
      headVocabSizes,
      headOffsets,
      layerMultipliers,
    });
    expect(avg.length).toBe(embedDim);
  });

  it("applies multi-stream HC PLE step over streams * dim with vDim = dim", () => {
    const dim = 8;
    const streams = 4;
    const pleDim = streams * dim;
    const projDim = 16;
    const convKernel = 4;

    const hidden = Float32Array.from({ length: pleDim }, (_, i) => Math.sin(i * 0.3) * 0.5);
    const pleEmb = Float32Array.from({ length: projDim }, (_, i) => Math.cos(i * 0.2) * 0.25);
    const convState = new Float32Array((convKernel - 1) * pleDim);
    const pleKey = Float32Array.from({ length: pleDim * projDim }, (_, i) => ((i % 13) - 6) * 0.02);
    const pleValue = Float32Array.from({ length: dim * projDim }, (_, i) => ((i % 11) - 5) * 0.03);
    const pleConv1d = Float32Array.from({ length: convKernel * pleDim }, (_, i) => ((i % 7) - 3) * 0.04);
    const ones = new Float32Array(pleDim).fill(1);

    const { out, nextState } = qwen4PleStepCpu({
      hidden,
      pleEmb,
      convState,
      pleKey,
      pleValue,
      pleConv1d,
      pleNormConv: ones,
      pleNormKey: ones,
      pleNormQuery: ones,
      dim: pleDim,
      vDim: dim,
      embedDim: projDim,
      convKernel,
      eps: 1e-6,
    });

    expect(out.length).toBe(pleDim);
    expect(nextState.length).toBe((convKernel - 1) * pleDim);
    let maxDiff = 0;
    for (let i = 0; i < pleDim; i++) {
      expect(Number.isFinite(out[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(out[i] - hidden[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-4);
  });
});
