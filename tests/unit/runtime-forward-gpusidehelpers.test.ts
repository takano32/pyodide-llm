// tests/unit/runtime-forward-gpusidehelpers.test.ts (T1721): Unit & contract tests for src/runtime/forward/gpusidehelpers.ts.
import { describe, expect, it } from "vitest";
import type { Tried } from "../../src/runtime/contracts/gpu/protocol.ts";
import { gpuPacking } from "../../src/runtime/forward/alone.ts";
import type { Placed, Shape } from "../../src/runtime/forward/gpufit.ts";
import {
  buildGpuMatricesPlan,
  buildGpuTokensPlan,
  GPU_QUIET_MS,
  nextRecheckSide,
  resolveNoGpuReason,
  triedSaid,
} from "../../src/runtime/forward/gpusidehelpers.ts";
import type { Held } from "../../src/runtime/forward/kinds.ts";
import { REASONS } from "../../src/runtime/forward/reasons.ts";

function makeShape(overrides: Partial<Shape> = {}): Shape {
  return {
    dim: 64,
    hidden: 128,
    layers: 2,
    heads: 4,
    kvHeads: 4,
    headSize: 16,
    kvDim: 64,
    qDim: 64,
    vocab: 256,
    seqLen: 128,
    D: 256,
    halfKV: true,
    eps: 1e-5,
    rotary: 16,
    kvStart: 16,
    turning: false,
    layerNorm: false,
    gatedFfn: true,
    parallel: false,
    activation: "silu",
    local: false,
    windows: [0, 0],
    locals: [],
    extras: false,
    layerShapes: [],
    valueNorm: false,
    softcap: 0,
    perLayer: null,
    counts: {},
    stackPlaces: {},
    scoreSoftcap: 0,
    gpuKinds: [],
    stateful: false,
    rotated: 0,
    sharedClassifier: false,
    kinds: ["attention", "attention"],
    places: [0, 1],
    attending: 2,
    stateBytes: 0,
    ...overrides,
  };
}

function makeWeights(): Pick<Placed, "base" | "embedding" | "wcls" | "finalW" | "finalB" | "positions" | "channels"> {
  const wcls: Held = {
    rows: 256,
    n: 64,
    kind: "int8",
    layer: () => [4096, 8192],
  };
  return {
    base: 1024,
    embedding: { kind: "int8", offset: 256, scales: 512, shape: [256, 64] },
    wcls,
    finalW: 64,
    finalB: 128,
    positions: 0,
    channels: [2, 5],
  };
}

describe("GPU_QUIET_MS, resolveNoGpuReason, and triedSaid", () => {
  it("resolves canonical GPU-unavailable reasons and timeout constant", () => {
    expect(GPU_QUIET_MS).toBe(200000);
    expect(resolveNoGpuReason(true)).toBe(REASONS.notUsedInRound);
    expect(resolveNoGpuReason(false)).toBe(REASONS.noWebGpu);
  });

  it("formats tried forms cleanly and handles non-finite/non-positive timings", () => {
    expect(triedSaid([], 2)).toBe("");
    const forms: Tried[] = [
      { name: "f16", ms: 12.345 },
      { name: "q8", remembered: true },
      { name: "q4", none: "unsupported" },
      { name: "zero", ms: 0 },
      { name: "neg", ms: -3.5 },
      { name: "nan", ms: Number.NaN },
      { name: "inf", ms: Number.POSITIVE_INFINITY },
      { name: "empty" },
    ];
    expect(triedSaid(forms, 1)).toBe(
      "f16 12.3 ms; q8 remembered; q4 unsupported; zero untimed; neg untimed; nan untimed; inf untimed; empty untimed",
    );
  });

  it("rejects invalid digits in triedSaid", () => {
    expect(() => triedSaid([], -1)).toThrow("digits");
    expect(() => triedSaid([], 21)).toThrow("digits");
    expect(() => triedSaid([], 1.5)).toThrow("digits");
    expect(() => triedSaid([], Number.NaN)).toThrow("digits");
  });
});

describe("nextRecheckSide scheduler", () => {
  it("triggers opposite side at threshold and resets counter", () => {
    const step1 = nextRecheckSide(true, false, true, 0, 2, null, false);
    expect(step1).toEqual({ recheck: null, since: 1, triggered: false });

    const step2 = nextRecheckSide(true, false, true, step1.since, 2, step1.recheck, false);
    expect(step2).toEqual({ recheck: "cpu", since: 0, triggered: true });

    const cpuFaster = nextRecheckSide(true, false, false, 1, 2, null, false);
    expect(cpuFaster).toEqual({ recheck: "gpu", since: 0, triggered: true });
  });

  it("suppresses recheck when disabled, forced, undecided, active, or searching", () => {
    expect(nextRecheckSide(false, false, true, 5, 2, null, false)).toEqual({
      recheck: null,
      since: 5,
      triggered: false,
    });
    expect(nextRecheckSide(true, true, true, 5, 2, null, false)).toEqual({
      recheck: null,
      since: 5,
      triggered: false,
    });
    expect(nextRecheckSide(true, false, null, 5, 2, null, false)).toEqual({
      recheck: null,
      since: 5,
      triggered: false,
    });
    expect(nextRecheckSide(true, false, true, 5, 2, "cpu", false)).toEqual({
      recheck: "cpu",
      since: 6,
      triggered: false,
    });
    expect(nextRecheckSide(true, false, true, 5, 2, null, true)).toEqual({
      recheck: null,
      since: 6,
      triggered: false,
    });
  });

  it("rejects negative/NaN since or invalid threshold", () => {
    expect(() => nextRecheckSide(true, false, true, -1, 2, null, false)).toThrow("since");
    expect(() => nextRecheckSide(true, false, true, Number.NaN, 2, null, false)).toThrow("since");
    expect(() => nextRecheckSide(true, false, true, 0, 0, null, false)).toThrow("threshold");
    expect(() => nextRecheckSide(true, false, true, 0, Number.POSITIVE_INFINITY, null, false)).toThrow("threshold");
  });
});

describe("buildGpuTokensPlan", () => {
  it("builds separate and shared classifier plans with defensive channel copy", () => {
    const weights = makeWeights();
    const plan = buildGpuTokensPlan({ dim: 64, vocab: 256, sharedClassifier: false, softcap: 30.0 }, weights, 16384, 8);
    expect(plan.classifier).toEqual({
      rows: 256,
      n: 64,
      packing: gpuPacking("int8"),
      at: [4096, 8192],
    });
    expect(plan.embedding).toEqual({
      rows: 256,
      n: 64,
      packing: gpuPacking("int8"),
      at: [1280, 1536],
    });
    expect(plan.outliers).toBe(true);
    expect(plan.softcap).toBe(30.0);

    // Mutating original channels array must not affect built plan
    weights.channels.push(99);
    expect(plan.channels).toEqual([2, 5]);

    const shared = buildGpuTokensPlan(
      { dim: 64, vocab: 256, sharedClassifier: true, softcap: 0 },
      { ...makeWeights(), channels: [] },
      0,
      1,
    );
    expect(shared.embedding).toBeNull();
    expect(shared.outliers).toBe(false);
  });

  it("rejects missing classifier, invalid bounds, and malformed offset pairs", () => {
    const baseShape = { dim: 64, vocab: 256, sharedClassifier: false, softcap: 0 };
    const weights = makeWeights();

    expect(() => buildGpuTokensPlan(baseShape, { ...weights, wcls: null }, 0, 4)).toThrow("missing classifier matrix");
    expect(() => buildGpuTokensPlan({ ...baseShape, dim: 0 }, weights, 0, 4)).toThrow("shape.dim");
    expect(() => buildGpuTokensPlan({ ...baseShape, vocab: -1 }, weights, 0, 4)).toThrow("shape.vocab");
    expect(() => buildGpuTokensPlan({ ...baseShape, softcap: Number.NaN }, weights, 0, 4)).toThrow("shape.softcap");
    expect(() => buildGpuTokensPlan(baseShape, weights, -1, 4)).toThrow("gpuIds");
    expect(() => buildGpuTokensPlan(baseShape, weights, 0, 0)).toThrow("tokensMost");

    const badWcls: Held = { rows: 256, n: 64, kind: "int8", layer: () => [1024] };
    expect(() => buildGpuTokensPlan(baseShape, { ...weights, wcls: badWcls }, 0, 4)).toThrow("wcls.layer(0)");

    const negWcls: Held = { rows: 256, n: 64, kind: "int8", layer: () => [-8, 0] };
    expect(() => buildGpuTokensPlan(baseShape, { ...weights, wcls: negWcls }, 0, 4)).toThrow("wcls.layer(0)[0]");
  });
});

describe("buildGpuMatricesPlan", () => {
  it("builds uniform, per-layer-packed, kind-scoped, and stack-placed matrix plans", () => {
    const stackPlaces = [0, -1, 1];
    const shape = makeShape({
      layers: 3,
      kinds: ["attention", "convolution", "attention"],
      gpuKinds: [{ kind: "convolution", names: ["conv_w"], unfit: null, plan: {} }],
      counts: { wq: 2 },
      stackPlaces: { wq: stackPlaces },
    });

    const wq: Held = {
      rows: 64,
      n: 64,
      kind: "layers",
      layer: () => [0, 0],
      layers: [
        { rows: 64, n: 64, kind: "int8", layer: () => [100, 200] },
        { rows: 64, n: 64, kind: "ternary", layer: () => [300, 400] },
      ],
    };
    const convW: Held = {
      rows: 64,
      n: 4,
      kind: "int8",
      layer: (l: number) => [1000 + l * 64, 2000 + l * 64],
    };

    const plan = buildGpuMatricesPlan(shape, () => ({ wq, conv_w: convW }), true);
    expect(plan.wq.packing).toBe("layers");
    expect(plan.wq.packings).toEqual([gpuPacking("int8"), gpuPacking("ternary")]);
    expect(plan.wq.layers).toEqual([
      [100, 200],
      [300, 400],
    ]);
    expect(plan.wq.at).toEqual([0, -1, 1]);
    // Defensive copy of stackPlaces
    stackPlaces.push(99);
    expect(plan.wq.at).toEqual([0, -1, 1]);

    expect(plan.conv_w.of).toBe("convolution");
    expect(plan.conv_w.layers).toEqual([[1000, 2000]]);
  });

  it("rejects mismatched per-layer counts and invalid matrix dimensions/offsets", () => {
    const shape = makeShape({ layers: 2 });

    const mismatch: Held = {
      rows: 64,
      n: 64,
      kind: "layers",
      layer: () => [0, 0],
      layers: [{ rows: 64, n: 64, kind: "int8", layer: () => [0, 0] }],
    };
    expect(() => buildGpuMatricesPlan(shape, () => ({ wq: mismatch }), false)).toThrow(
      "The matrix wq has 1 layers of their own kinds, and the GPU's plan 2.",
    );

    const zeroRows: Held = { rows: 0, n: 64, kind: "int8", layer: () => [0, 0] };
    expect(() => buildGpuMatricesPlan(shape, () => ({ wq: zeroRows }), false)).toThrow("wq.rows");

    const badOffsets: Held = { rows: 64, n: 64, kind: "int8", layer: () => [16, -4] };
    expect(() => buildGpuMatricesPlan(shape, () => ({ wq: badOffsets }), false)).toThrow("wq.layer(0)[1]");

    expect(() => buildGpuMatricesPlan(makeShape({ layers: -1 }), () => ({}), false)).toThrow("shape.layers");
  });
});
