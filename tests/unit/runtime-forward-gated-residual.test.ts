// tests/unit/runtime-forward-gated-residual.test.ts (T1717):
// Unit and contract tests for src/runtime/forward/gated-residual.ts.
import { describe, expect, it } from "vitest";
import {
  computeResidualGatesCpu,
  gatedResidualReadCpu,
  gatedResidualWriteCpu,
  MAX_RESIDUAL_STREAMS,
} from "../../src/runtime/forward/gated-residual.ts";

function makeValidGateOpts(overrides?: Partial<{
  streams: Float32Array;
  wDown: Float32Array;
  wRead: Float32Array;
  wWrite: Float32Array;
  wMix: Float32Array;
  numStreams: number;
  dim: number;
  rank: number;
}>) {
  const numStreams = overrides?.numStreams ?? 2;
  const dim = overrides?.dim ?? 3;
  const rank = overrides?.rank ?? 2;
  return {
    streams: overrides?.streams ?? new Float32Array(numStreams * dim).fill(1),
    wDown: overrides?.wDown ?? new Float32Array(rank * dim),
    wRead: overrides?.wRead ?? new Float32Array(numStreams * rank),
    wWrite: overrides?.wWrite ?? new Float32Array(numStreams * rank),
    wMix: overrides?.wMix ?? new Float32Array(numStreams * numStreams * rank),
    numStreams,
    dim,
    rank,
  };
}

describe("computeResidualGatesCpu", () => {
  it("produces 0.5 sigmoid gates and uniform softmax mix for zero weights", () => {
    const gates = computeResidualGatesCpu(makeValidGateOpts({ numStreams: 4, dim: 8, rank: 2 }));
    expect(gates.alpha.length).toBe(4);
    expect(gates.beta.length).toBe(4);
    expect(gates.mix.length).toBe(16);

    for (let s = 0; s < 4; s++) {
      expect(gates.alpha[s]).toBeCloseTo(0.5, 6);
      expect(gates.beta[s]).toBeCloseTo(0.5, 6);
      let rowSum = 0;
      for (let j = 0; j < 4; j++) {
        const val = gates.mix[s * 4 + j] ?? 0;
        expect(val).toBeCloseTo(0.25, 6);
        rowSum += val;
      }
      expect(rowSum).toBeCloseTo(1.0, 6);
    }
  });

  it("matches exact hand-calculated low-rank gate projections", () => {
    // S=2, D=2, R=1
    // streams: [[2, 4], [4, 2]] -> mean = [3, 3]
    // wDown: [[0.5, -0.5]] -> h = [0]
    // Change streams to [[2, 0], [4, 2]] -> mean = [3, 1]
    // wDown: [[1, -1]] -> h = [2]
    // wRead: [[0.5], [-0.5]] -> a = [1, -1]
    // wWrite: [[0], [1]] -> b = [0, 2]
    // wMix (2x2x1): [[0, 0.5], [1, 0]] -> row0 logits [0, 1], row1 logits [2, 0]
    const gates = computeResidualGatesCpu({
      streams: new Float32Array([2, 0, 4, 2]),
      wDown: new Float32Array([1, -1]),
      wRead: new Float32Array([0.5, -0.5]),
      wWrite: new Float32Array([0, 1]),
      wMix: new Float32Array([0, 0.5, 1, 0]),
      numStreams: 2,
      dim: 2,
      rank: 1,
    });

    const sig = (x: number) => 1 / (1 + Math.exp(-x));
    expect(gates.alpha[0]).toBeCloseTo(sig(1), 6);
    expect(gates.alpha[1]).toBeCloseTo(sig(-1), 6);
    expect(gates.beta[0]).toBeCloseTo(0.5, 6);
    expect(gates.beta[1]).toBeCloseTo(sig(2), 6);

    const p00 = 1 / (1 + Math.exp(1));
    const p01 = Math.exp(1) / (1 + Math.exp(1));
    const p10 = Math.exp(2) / (Math.exp(2) + 1);
    const p11 = 1 / (Math.exp(2) + 1);
    expect(gates.mix[0]).toBeCloseTo(p00, 6);
    expect(gates.mix[1]).toBeCloseTo(p01, 6);
    expect(gates.mix[2]).toBeCloseTo(p10, 6);
    expect(gates.mix[3]).toBeCloseTo(p11, 6);
  });

  it("handles single-stream edge case and oversized backing buffers with trailing data", () => {
    const streams = new Float32Array([3, Number.NaN]); // only index 0 is active
    const gates = computeResidualGatesCpu({
      streams,
      wDown: new Float32Array([1, Number.POSITIVE_INFINITY]),
      wRead: new Float32Array([0, Number.NaN]),
      wWrite: new Float32Array([0, Number.NaN]),
      wMix: new Float32Array([5, Number.NaN]),
      numStreams: 1,
      dim: 1,
      rank: 1,
    });
    expect(gates.alpha[0]).toBeCloseTo(0.5, 6);
    expect(gates.beta[0]).toBeCloseTo(0.5, 6);
    expect(gates.mix[0]).toBeCloseTo(1.0, 6);
  });

  it("avoids float32 softmax NaN overflow on large finite logits", () => {
    // 1e15 * 1e15 * 1e15 = 1e45 (> float32 max ~3.4e38, finite in float64)
    const gates = computeResidualGatesCpu({
      streams: new Float32Array([1e15, 1e15]),
      wDown: new Float32Array([1e15]),
      wRead: new Float32Array([1e15, -1e15]),
      wWrite: new Float32Array([-1e15, 1e15]),
      wMix: new Float32Array([1e15, 0, 0, 1e15]),
      numStreams: 2,
      dim: 1,
      rank: 1,
    });
    for (let i = 0; i < 2; i++) {
      expect(Number.isFinite(gates.alpha[i])).toBe(true);
      expect(Number.isFinite(gates.beta[i])).toBe(true);
      const rowSum = (gates.mix[i * 2] ?? 0) + (gates.mix[i * 2 + 1] ?? 0);
      expect(rowSum).toBeCloseTo(1.0, 6);
    }
    expect(gates.mix[0]).toBeCloseTo(1.0, 6);
    expect(gates.mix[1]).toBeCloseTo(0.0, 6);
    expect(gates.mix[2]).toBeCloseTo(0.0, 6);
    expect(gates.mix[3]).toBeCloseTo(1.0, 6);
  });

  it("rejects invalid dimensions, upper limits, undersized buffers, and non-finite inputs", () => {
    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, MAX_RESIDUAL_STREAMS + 1]) {
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ numStreams: bad }))).toThrow(Error);
    }
    for (const bad of [0, -2, 2.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ dim: bad }))).toThrow(Error);
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ rank: bad }))).toThrow(Error);
    }

    // Undersized buffers
    expect(() => computeResidualGatesCpu(makeValidGateOpts({ streams: new Float32Array(5) }))).toThrow("smaller than required");
    expect(() => computeResidualGatesCpu(makeValidGateOpts({ wDown: new Float32Array(5) }))).toThrow("smaller than required");
    expect(() => computeResidualGatesCpu(makeValidGateOpts({ wRead: new Float32Array(3) }))).toThrow("smaller than required");
    expect(() => computeResidualGatesCpu(makeValidGateOpts({ wWrite: new Float32Array(3) }))).toThrow("smaller than required");
    expect(() => computeResidualGatesCpu(makeValidGateOpts({ wMix: new Float32Array(7) }))).toThrow("smaller than required");

    // Non-finite values in each buffer
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ streams: new Float32Array([bad, 0, 0, 0, 0, 0]) }))).toThrow("non-finite");
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ wDown: new Float32Array([0, bad, 0, 0, 0, 0]) }))).toThrow("non-finite");
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ wRead: new Float32Array([0, 0, bad, 0]) }))).toThrow("non-finite");
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ wWrite: new Float32Array([0, 0, 0, bad]) }))).toThrow("non-finite");
      expect(() => computeResidualGatesCpu(makeValidGateOpts({ wMix: new Float32Array([0, 0, 0, 0, 0, 0, 0, bad]) }))).toThrow("non-finite");
    }
  });
});

describe("gatedResidualReadCpu", () => {
  it("computes exact weighted collapse across streams without mutating inputs", () => {
    const streams = new Float32Array([1, 2, 3, 4, 5, 6]);
    const alpha = new Float32Array([0.25, 0.75]);
    const out = gatedResidualReadCpu(streams, alpha, 2, 3);
    expect(Array.from(out)).toEqual([3.25, 4.25, 5.25]);
    expect(Array.from(streams)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(Array.from(alpha)).toEqual([0.25, 0.75]);
  });

  it("rejects invalid dimensions, undersized buffers, and non-finite inputs", () => {
    const okStreams = new Float32Array(6);
    const okAlpha = new Float32Array([0.5, 0.5]);
    expect(() => gatedResidualReadCpu(okStreams, okAlpha, 0, 3)).toThrow(Error);
    expect(() => gatedResidualReadCpu(okStreams, okAlpha, 2, 0)).toThrow(Error);
    expect(() => gatedResidualReadCpu(okStreams, okAlpha, Number.NaN, 3)).toThrow(Error);
    expect(() => gatedResidualReadCpu(new Float32Array(5), okAlpha, 2, 3)).toThrow("smaller than required");
    expect(() => gatedResidualReadCpu(okStreams, new Float32Array(1), 2, 3)).toThrow("smaller than required");
    expect(() => gatedResidualReadCpu(new Float32Array([Number.NaN, 0, 0, 0, 0, 0]), okAlpha, 2, 3)).toThrow("non-finite");
    expect(() => gatedResidualReadCpu(okStreams, new Float32Array([0.5, Number.POSITIVE_INFINITY]), 2, 3)).toThrow("non-finite");
  });
});

describe("gatedResidualWriteCpu", () => {
  it("mixes streams and adds gated sublayer output accurately, and preserves streams under identity mix", () => {
    const streams = new Float32Array([1, 2, 10, 20]);
    const sublayerOut = new Float32Array([5, -5]);

    // Identity mix + zero beta -> exact copy of streams
    const idOut = gatedResidualWriteCpu(
      streams,
      sublayerOut,
      new Float32Array([0, 0]),
      new Float32Array([1, 0, 0, 1]),
      2,
      2,
    );
    expect(Array.from(idOut)).toEqual([1, 2, 10, 20]);

    // Non-trivial mix + beta
    const mixed = gatedResidualWriteCpu(
      streams,
      sublayerOut,
      new Float32Array([0.5, 1.0]),
      new Float32Array([0.2, 0.8, 0.6, 0.4]),
      2,
      2,
    );
    // stream 0: 0.5*[5,-5] + 0.2*[1,2] + 0.8*[10,20] = [2.5+0.2+8, -2.5+0.4+16] = [10.7, 13.9]
    // stream 1: 1.0*[5,-5] + 0.6*[1,2] + 0.4*[10,20] = [5+0.6+4, -5+1.2+8] = [9.6, 4.2]
    expect(mixed[0]).toBeCloseTo(10.7, 5);
    expect(mixed[1]).toBeCloseTo(13.9, 5);
    expect(mixed[2]).toBeCloseTo(9.6, 5);
    expect(mixed[3]).toBeCloseTo(4.2, 5);
  });

  it("runs deterministically end-to-end with computeResidualGatesCpu and gatedResidualReadCpu", () => {
    const opts = makeValidGateOpts({
      streams: new Float32Array([0.5, -0.25, 1.0, -0.5, 0.75, 0.25]),
      wDown: new Float32Array([0.2, -0.1, 0.3, -0.2, 0.4, 0.1]),
      wRead: new Float32Array([0.5, -0.3, 0.1, 0.4]),
      wWrite: new Float32Array([-0.2, 0.6, 0.3, -0.1]),
      wMix: new Float32Array([0.1, 0.2, -0.1, 0.3, 0.4, -0.2, 0.0, 0.5]),
      numStreams: 2,
      dim: 3,
      rank: 2,
    });
    const gates1 = computeResidualGatesCpu(opts);
    const read1 = gatedResidualReadCpu(opts.streams, gates1.alpha, 2, 3);
    const write1 = gatedResidualWriteCpu(opts.streams, read1, gates1.beta, gates1.mix, 2, 3);

    const gates2 = computeResidualGatesCpu(opts);
    const read2 = gatedResidualReadCpu(opts.streams, gates2.alpha, 2, 3);
    const write2 = gatedResidualWriteCpu(opts.streams, read2, gates2.beta, gates2.mix, 2, 3);

    expect(Array.from(write1)).toEqual(Array.from(write2));
    for (let i = 0; i < write1.length; i++) {
      expect(Number.isFinite(write1[i])).toBe(true);
    }
  });

  it("rejects invalid dimensions, undersized buffers, and non-finite inputs", () => {
    const streams = new Float32Array(6);
    const sub = new Float32Array(3);
    const beta = new Float32Array(2);
    const mix = new Float32Array(4);

    expect(() => gatedResidualWriteCpu(streams, sub, beta, mix, 0, 3)).toThrow(Error);
    expect(() => gatedResidualWriteCpu(streams, sub, beta, mix, 2, -1)).toThrow(Error);
    expect(() => gatedResidualWriteCpu(new Float32Array(5), sub, beta, mix, 2, 3)).toThrow("smaller than required");
    expect(() => gatedResidualWriteCpu(streams, new Float32Array(2), beta, mix, 2, 3)).toThrow("smaller than required");
    expect(() => gatedResidualWriteCpu(streams, sub, new Float32Array(1), mix, 2, 3)).toThrow("smaller than required");
    expect(() => gatedResidualWriteCpu(streams, sub, beta, new Float32Array(3), 2, 3)).toThrow("smaller than required");

    expect(() => gatedResidualWriteCpu(new Float32Array([Number.NaN, 0, 0, 0, 0, 0]), sub, beta, mix, 2, 3)).toThrow("non-finite");
    expect(() => gatedResidualWriteCpu(streams, new Float32Array([0, Number.POSITIVE_INFINITY, 0]), beta, mix, 2, 3)).toThrow("non-finite");
    expect(() => gatedResidualWriteCpu(streams, sub, new Float32Array([0, Number.NEGATIVE_INFINITY]), mix, 2, 3)).toThrow("non-finite");
    expect(() => gatedResidualWriteCpu(streams, sub, beta, new Float32Array([0, 0, Number.NaN, 0]), 2, 3)).toThrow("non-finite");
  });
});
