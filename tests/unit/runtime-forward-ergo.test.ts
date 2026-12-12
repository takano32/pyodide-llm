import { describe, expect, it } from "vitest";
import { ergoMoeLayerCpu, ergoPerDimResidualAddCpu, ergoRouteCpu } from "../../src/runtime/forward/ergo.ts";

describe("ergoRouteCpu", () => {
  it("routes with sigmoid + selection-only bias, normTopK, and scalingFactor", () => {
    // Logits favor expert 0 over 1 and 2, but selection bias boosts expert 2 to the top.
    const logits = new Float32Array([2.0, 0.5, -1.0]);
    const bias = new Float32Array([0.0, 0.0, 2.0]);
    const res = ergoRouteCpu(logits, 2, {
      router: "sigmoid",
      bias,
      normTopK: true,
      scalingFactor: 2.5,
    });

    expect([...res.indices]).toEqual([2, 0]);
    // Weights must come from unbiased sigmoid(logits), normalized, then scaled by 2.5.
    const p0 = 1 / (1 + Math.exp(-2.0));
    const p2 = 1 / (1 + Math.exp(1.0));
    const sum = p0 + p2;
    expect(res.weights[0]).toBeCloseTo((p2 / sum) * 2.5, 5);
    expect(res.weights[1]).toBeCloseTo((p0 / sum) * 2.5, 5);
  });

  it("supports softmax routing with and without top-K normalization", () => {
    const logits = new Float32Array([1.0, 3.0, 2.0]);
    const raw = ergoRouteCpu(logits, 2, { router: "softmax", normTopK: false });
    const norm = ergoRouteCpu(logits, 2, { router: "softmax", normTopK: true });

    expect([...raw.indices]).toEqual([1, 2]);
    expect([...norm.indices]).toEqual([1, 2]);
    expect(raw.weights[0] + raw.weights[1]).toBeLessThan(1.0);
    expect(norm.weights[0] + norm.weights[1]).toBeCloseTo(1.0, 6);
  });

  it("handles empty logits, topK=0, and topK > experts cleanly", () => {
    const empty = ergoRouteCpu(new Float32Array(0), 2);
    expect(empty.indices.length).toBe(0);
    expect(empty.weights.length).toBe(0);

    const zeroK = ergoRouteCpu(new Float32Array([1, 2, 3]), 0);
    expect(zeroK.indices.length).toBe(0);
    expect(zeroK.weights.length).toBe(0);

    const clamped = ergoRouteCpu(new Float32Array([0.1, 0.9]), 5);
    expect([...clamped.indices]).toEqual([1, 0]);
    expect(clamped.weights[0] + clamped.weights[1]).toBeCloseTo(1.0, 6);
  });

  it("rejects invalid topK, scalingFactor, bias length, and non-finite inputs", () => {
    const logits = new Float32Array([0.1, 0.2, 0.3]);
    expect(() => ergoRouteCpu(logits, -1)).toThrow(/topK/);
    expect(() => ergoRouteCpu(logits, 1.5)).toThrow(/topK/);
    expect(() => ergoRouteCpu(logits, Number.NaN)).toThrow(/topK/);
    expect(() => ergoRouteCpu(logits, 2, { scalingFactor: Number.POSITIVE_INFINITY })).toThrow(/scalingFactor/);
    expect(() => ergoRouteCpu(logits, 2, { bias: new Float32Array([0.1, 0.2]) })).toThrow(/bias length/);
    expect(() => ergoRouteCpu(new Float32Array([0.1, Number.NaN, 0.3]), 2)).toThrow(/logits\[1\]/);
    expect(() => ergoRouteCpu(logits, 2, { bias: new Float32Array([0, Number.POSITIVE_INFINITY, 0]) })).toThrow(
      /bias\[1\]/,
    );
  });
});

describe("ergoMoeLayerCpu", () => {
  it("dispatches dense layers to denseMlp and rejects missing or undersized denseMlp", () => {
    const x = new Float32Array([1, 2, 3, 4]);
    const out = ergoMoeLayerCpu({
      x,
      layerIdx: 0,
      dim: 4,
      expertDim: 4,
      experts: 2,
      topK: 1,
      denseLayers: [0],
      denseMlp: (v) => new Float32Array(v.map((val) => val * 2)),
    });
    expect([...out]).toEqual([2, 4, 6, 8]);

    expect(() =>
      ergoMoeLayerCpu({
        x,
        layerIdx: 0,
        dim: 4,
        expertDim: 4,
        experts: 2,
        topK: 1,
        denseLayers: [0],
      }),
    ).toThrow(/denseMlp is missing/);

    expect(() =>
      ergoMoeLayerCpu({
        x,
        layerIdx: 0,
        dim: 4,
        expertDim: 4,
        experts: 2,
        topK: 1,
        denseLayers: [0],
        denseMlp: () => new Float32Array([1, 2]),
      }),
    ).toThrow(/denseMlp output/);
  });

  it("computes sparse MoE with ReLU^2 gating, per-expert RMSNorm, sharedMlp, and topK > experts", () => {
    const dim = 2;
    const expertDim = 2;
    const experts = 2;
    const x = new Float32Array([1.0, 2.0]);
    const routerW = new Float32Array([1, 0, 0, 1]);
    const expertW1 = new Float32Array([
      // expert 0: [1,0; 0,1]
      1, 0, 0, 1,
      // expert 1: [1,1; -1,0]
      1, 1, -1, 0,
    ]);
    const expertW3 = new Float32Array([1, 0, 0, 1, 1, 0, 0, 1]);
    const expertW2 = new Float32Array([1, 0, 0, 1, 1, 0, 0, 1]);
    const expertNorms = new Float32Array([1, 1, 2, 2]);

    const out = ergoMoeLayerCpu({
      x,
      layerIdx: 1,
      dim,
      expertDim,
      experts,
      topK: 4, // intentionally > experts to verify safe clamping without undefined eid
      denseLayers: [0],
      routerW,
      expertW1,
      expertW2,
      expertW3,
      expertNorms,
      sharedMlp: () => new Float32Array([0.5, -0.5]),
    });

    expect(out.length).toBe(dim);
    expect(Number.isFinite(out[0])).toBe(true);
    expect(Number.isFinite(out[1])).toBe(true);
  });

  it("validates required weights, dimensions, eps, and buffer lengths", () => {
    const base = {
      x: new Float32Array([1, 2]),
      layerIdx: 1,
      dim: 2,
      expertDim: 2,
      experts: 2,
      topK: 1,
      routerW: new Float32Array(4),
      expertW1: new Float32Array(8),
      expertW2: new Float32Array(8),
      expertW3: new Float32Array(8),
    };

    expect(() => ergoMoeLayerCpu({ ...base, routerW: undefined })).toThrow(/requires routerW/);
    expect(() => ergoMoeLayerCpu({ ...base, layerIdx: -1 })).toThrow(/layerIdx/);
    expect(() => ergoMoeLayerCpu({ ...base, dim: 0 })).toThrow(/dim/);
    expect(() => ergoMoeLayerCpu({ ...base, expertDim: 0 })).toThrow(/expertDim/);
    expect(() => ergoMoeLayerCpu({ ...base, experts: 0 })).toThrow(/experts/);
    expect(() => ergoMoeLayerCpu({ ...base, eps: -1e-6 })).toThrow(/eps/);
    expect(() => ergoMoeLayerCpu({ ...base, x: new Float32Array(1) })).toThrow(/x length/);
    expect(() => ergoMoeLayerCpu({ ...base, routerW: new Float32Array(3) })).toThrow(/routerW length/);
    expect(() => ergoMoeLayerCpu({ ...base, routerBias: new Float32Array(1) })).toThrow(/routerBias length/);
    expect(() => ergoMoeLayerCpu({ ...base, expertW1: new Float32Array(7) })).toThrow(/expertW1 length/);
    expect(() => ergoMoeLayerCpu({ ...base, expertW2: new Float32Array(7) })).toThrow(/expertW2 length/);
    expect(() => ergoMoeLayerCpu({ ...base, expertW3: new Float32Array(7) })).toThrow(/expertW3 length/);
    expect(() => ergoMoeLayerCpu({ ...base, expertNorms: new Float32Array(3) })).toThrow(/expertNorms length/);
    expect(() => ergoMoeLayerCpu({ ...base, sharedMlp: () => new Float32Array(1) })).toThrow(/sharedMlp output/);
  });
});

describe("ergoPerDimResidualAddCpu", () => {
  it("computes sigmoid and linear gated residual addition without mutating inputs", () => {
    const residual = new Float32Array([1.0, -2.0]);
    const sublayerOut = new Float32Array([3.0, 4.0]);
    const normOut = new Float32Array([1.0, 1.0]);
    const gate = new Float32Array([0.0, 0.0]);

    const resBefore = new Float32Array(residual);
    const subBefore = new Float32Array(sublayerOut);

    const outSig = ergoPerDimResidualAddCpu(residual, sublayerOut, normOut, gate, 1e-6, true);
    const outLin = ergoPerDimResidualAddCpu(residual, sublayerOut, normOut, gate, 1e-6, false);

    // Input arrays must remain unmodified.
    expect([...residual]).toEqual([...resBefore]);
    expect([...sublayerOut]).toEqual([...subBefore]);

    // With linear gate = 0, output equals residual exactly.
    expect([...outLin]).toEqual([...residual]);

    // With sigmoid(0) = 0.5 and rms([3,4]) = sqrt(12.5):
    const inv = 1 / Math.sqrt(12.5 + 1e-6);
    expect(outSig[0]).toBeCloseTo(1.0 + 0.5 * 3.0 * inv, 5);
    expect(outSig[1]).toBeCloseTo(-2.0 + 0.5 * 4.0 * inv, 5);
  });

  it("handles 0-dim inputs and zero sublayerOut with eps=0 without NaN", () => {
    const empty = ergoPerDimResidualAddCpu(
      new Float32Array(0),
      new Float32Array(0),
      new Float32Array(0),
      new Float32Array(0),
    );
    expect(empty.length).toBe(0);

    const zeroOut = ergoPerDimResidualAddCpu(
      new Float32Array([2.5, -1.5]),
      new Float32Array([0, 0]),
      new Float32Array([1, 1]),
      new Float32Array([0, 0]),
      0,
      true,
    );
    expect([...zeroOut]).toEqual([2.5, -1.5]);
  });

  it("rejects mismatched buffer lengths and invalid eps", () => {
    const a = new Float32Array([1, 2]);
    const bad = new Float32Array([1]);

    expect(() => ergoPerDimResidualAddCpu(a, bad, a, a)).toThrow(/sublayerOut length/);
    expect(() => ergoPerDimResidualAddCpu(a, a, bad, a)).toThrow(/normOut length/);
    expect(() => ergoPerDimResidualAddCpu(a, a, a, bad)).toThrow(/gate length/);
    expect(() => ergoPerDimResidualAddCpu(a, a, a, a, -1)).toThrow(/eps/);
    expect(() => ergoPerDimResidualAddCpu(a, a, a, a, Number.NaN)).toThrow(/eps/);
  });
});
