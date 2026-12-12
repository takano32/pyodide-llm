// tests/unit/runtime-forward-engine-types.test.ts (T1711): Contract & resilience tests for forward/engine-types.ts.
import { describe, expect, it } from "vitest";
import {
  type ErgoWeights,
  type ForwardExtensions,
  type GatedResidualWeights,
  isStackedVectorName,
  type MadeBounds,
  resolveStalledMs,
  STACKED_VECTORS,
  STALLED_MS,
  type StackedVectorName,
  validateErgoWeights,
  validateForwardExtensions,
  validateGatedResidualWeights,
  validateMadeBounds,
} from "../../src/runtime/forward/engine-types.ts";

function makeValidGatedResidual(layers = 2): GatedResidualWeights {
  const vec = () => new Float32Array([0.25, -0.5, 1.0]);
  return {
    wDown: Array.from({ length: layers }, vec),
    wRead: Array.from({ length: layers }, vec),
    wWrite: Array.from({ length: layers }, vec),
    wMix: Array.from({ length: layers }, vec),
  };
}

describe("STACKED_VECTORS, STALLED_MS, and resolveStalledMs", () => {
  it("recognizes canonical stacked vector names and rejects unknown names", () => {
    expect(STACKED_VECTORS).toEqual(["q_norm", "k_norm", "q_norm_wide", "k_norm_wide"]);
    const matched: StackedVectorName[] = [];
    for (const candidate of ["q_norm", "k_norm", "q_norm_wide", "k_norm_wide", "v_norm", ""]) {
      if (isStackedVectorName(candidate)) {
        matched.push(candidate);
      }
    }
    expect(matched).toEqual(["q_norm", "k_norm", "q_norm_wide", "k_norm_wide"]);
    expect(isStackedVectorName("wq")).toBe(false);
    expect(isStackedVectorName("Q_NORM")).toBe(false);
  });

  it("resolves default STALLED_MS and guards invalid timeout overrides", () => {
    expect(STALLED_MS).toBe(10000);
    expect(resolveStalledMs(undefined)).toBe(10000);
    expect(resolveStalledMs(250)).toBe(250);
    expect(() => resolveStalledMs(0)).toThrow(Error);
    expect(() => resolveStalledMs(-1)).toThrow(Error);
    expect(() => resolveStalledMs(Number.NaN)).toThrow(Error);
    expect(() => resolveStalledMs(Number.POSITIVE_INFINITY)).toThrow(Error);
    expect(() => resolveStalledMs(Number.NEGATIVE_INFINITY)).toThrow(Error);
  });
});

describe("validateGatedResidualWeights & validateErgoWeights", () => {
  it("accepts valid gatedResidual weights and rejects length, empty, and non-finite violations", () => {
    const valid = makeValidGatedResidual(2);
    expect(() => validateGatedResidualWeights(valid)).not.toThrow();
    expect(() => validateGatedResidualWeights(valid, 2)).not.toThrow();

    expect(() => validateGatedResidualWeights(valid, 3)).toThrow("does not match expected 3");
    expect(() => validateGatedResidualWeights(valid, -1)).toThrow("non-negative safe integer");

    const mismatched: GatedResidualWeights = {
      ...makeValidGatedResidual(2),
      wMix: [new Float32Array([1.0])],
    };
    expect(() => validateGatedResidualWeights(mismatched)).toThrow("gatedResidual.wMix length");

    const emptyLayer: GatedResidualWeights = {
      ...makeValidGatedResidual(1),
      wRead: [new Float32Array(0)],
    };
    expect(() => validateGatedResidualWeights(emptyLayer, 1)).toThrow("must be non-empty");

    const withNaN: GatedResidualWeights = {
      ...makeValidGatedResidual(1),
      wWrite: [new Float32Array([0.1, Number.NaN])],
    };
    expect(() => validateGatedResidualWeights(withNaN, 1)).toThrow("must be finite");

    const withInf: GatedResidualWeights = {
      ...makeValidGatedResidual(1),
      wDown: [new Float32Array([Number.POSITIVE_INFINITY])],
    };
    expect(() => validateGatedResidualWeights(withInf, 1)).toThrow("must be finite");
  });

  it("accepts sparse ErgoWeights and rejects mismatched, empty, or non-finite entries", () => {
    const empty: ErgoWeights = {};
    expect(() => validateErgoWeights(empty, 2)).not.toThrow();

    const valid: ErgoWeights = {
      routerBias: [new Float32Array([0.1, 0.2]), null],
      expertNorms: [null, new Float32Array([1.0])],
      residualNorms: [new Float32Array([1.0]), new Float32Array([1.0])],
      residualGates: [null, null],
      useSigmoid: true,
    };
    expect(() => validateErgoWeights(valid, 2)).not.toThrow();
    expect(() => validateErgoWeights(valid, 3)).toThrow("ergo.routerBias length");

    expect(() =>
      validateErgoWeights({ expertNorms: [new Float32Array(0)] }, 1),
    ).toThrow("must be non-empty");
    expect(() =>
      validateErgoWeights({ residualGates: [new Float32Array([Number.NEGATIVE_INFINITY])] }, 1),
    ).toThrow("must be finite");
  });
});

describe("validateForwardExtensions & validateMadeBounds", () => {
  it("validates ForwardExtensions cleanly and propagates nested errors", () => {
    expect(() => validateForwardExtensions(undefined, 2)).not.toThrow();
    expect(() => validateForwardExtensions({}, 2)).not.toThrow();

    const full: ForwardExtensions = {
      ngramPle: null,
      expertCache: null,
      expertCacheFactory: null,
      sparseAttn: {
        qIndex: (_layer: number, xb: Float32Array) => xb,
        kIndex: (_layer: number, _pos: number) => new Float32Array([1.0]),
      },
      gatedResidual: makeValidGatedResidual(2),
      ergo: { routerBias: [new Float32Array([0.5]), null], useSigmoid: false },
    };
    expect(() => validateForwardExtensions(full, 2)).not.toThrow();
    expect(() => validateForwardExtensions(full, 4)).toThrow("does not match expected 4");
  });

  it("validates MadeBounds memory spans and numeric device/buffer limits", () => {
    const memory = new WebAssembly.Memory({ initial: 2, maximum: 2 }); // 128 KiB
    const valid: MadeBounds = {
      memory,
      base: 1024,
      size: 65536,
      gpuRoom: 0,
      deviceMemory: 8,
      maxBufferSize: 128 * 1024 * 1024,
      stalledMs: 5000,
      extensions: { gatedResidual: makeValidGatedResidual(2) },
    };
    expect(() => validateMadeBounds(valid, 2)).not.toThrow();

    // Boundary: exact end of buffer is allowed
    expect(() =>
      validateMadeBounds({ memory, base: 0, size: memory.buffer.byteLength }),
    ).not.toThrow();

    // Out-of-bounds memory span
    expect(() =>
      validateMadeBounds({ memory, base: 1, size: memory.buffer.byteLength }),
    ).toThrow("exceeds buffer length");
    expect(() => validateMadeBounds({ memory, base: -1, size: 16 })).toThrow("non-negative safe integer");
    expect(() => validateMadeBounds({ memory, base: 0, size: -1 })).toThrow("non-negative safe integer");
    expect(() => validateMadeBounds({ memory, base: 1.5, size: 16 })).toThrow("non-negative safe integer");

    // Numeric device/buffer/stalled bounds
    expect(() => validateMadeBounds({ memory, base: 0, size: 16, gpuRoom: -1 })).toThrow("gpuRoom");
    expect(() => validateMadeBounds({ memory, base: 0, size: 16, gpuRoom: Number.NaN })).toThrow("gpuRoom");
    expect(() => validateMadeBounds({ memory, base: 0, size: 16, deviceMemory: 0 })).toThrow("deviceMemory");
    expect(() => validateMadeBounds({ memory, base: 0, size: 16, deviceMemory: Number.POSITIVE_INFINITY })).toThrow(
      "deviceMemory",
    );
    expect(() => validateMadeBounds({ memory, base: 0, size: 16, maxBufferSize: -10 })).toThrow("maxBufferSize");
    expect(() => validateMadeBounds({ memory, base: 0, size: 16, stalledMs: 0 })).toThrow("stalledMs");
  });
});
