// tests/unit/runtime-gpu-convolution.test.ts (T1805): Unit & resilience tests for src/runtime/gpu/convolution.ts.
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ENGINE } from "../../src/runtime/shaders/engine.ts";

interface FakeBuffer {
  size: number;
  usage: number;
  data: Float32Array;
  mapped: boolean;
  unmappedCount: number;
  throwOnGetMappedRange?: boolean;
  mapAsync: (mode: number) => Promise<void>;
  getMappedRange: () => ArrayBuffer;
  unmap: () => void;
}

const allocatedBuffers: FakeBuffer[] = [];
const uniformPayloads: Uint32Array[] = [];
const dispatchedCalls: { pipeline: string; group: unknown; x: number; y?: number }[] = [];

function makeFakeBuffer(size: number, usage = 0): FakeBuffer {
  const buf: FakeBuffer = {
    size,
    usage,
    data: new Float32Array(Math.max(1, size / 4)),
    mapped: false,
    unmappedCount: 0,
    async mapAsync(_mode: number) {
      buf.mapped = true;
    },
    getMappedRange() {
      if (buf.throwOnGetMappedRange) {
        throw new Error("mapped range failure");
      }
      return buf.data.buffer.slice(0, buf.size);
    },
    unmap() {
      buf.mapped = false;
      buf.unmappedCount += 1;
    },
  };
  allocatedBuffers.push(buf);
  return buf;
}

vi.mock("../../src/runtime/gpu/device.ts", () => ({
  STORAGE: 0x80,
  COPY_DST: 0x08,
  COPY_SRC: 0x04,
  MAP_READ: 0x01,
  within: async <T>(p: Promise<T>, _what: string): Promise<T> => p,
  buffer: (_m: unknown, size: number, usage = 0x80, owned?: unknown[]) => {
    const b = makeFakeBuffer(size, usage);
    if (owned) owned.push(b);
    return b;
  },
  uniform: (_m: unknown, data: Uint32Array) => {
    uniformPayloads.push(new Uint32Array(data));
    return makeFakeBuffer(data.byteLength, 0x40);
  },
  pipelineOf: async (_m: unknown, code: string) => (code === ENGINE.SHORT_CONV ? "SHORT_CONV" : "CONV_STATE"),
  bind: (_m: unknown, pipeline: string, entries: unknown[]) => ({ pipeline, entries }),
  dispatch: (_pass: unknown, pipeline: string, group: unknown, x: number, y?: number) => {
    dispatchedCalls.push({ pipeline, group, x, y });
  },
}));

import { convolution } from "../../src/runtime/gpu/convolution.ts";

interface FakeModelOptions {
  batch?: number;
  dim?: number;
  taps?: number;
  kinds?: string[];
  hasConvPlan?: boolean;
  hasConvVec?: boolean;
  hasTokenState?: boolean;
}

function makeFakeModel(opts: FakeModelOptions = {}) {
  const dim = opts.dim ?? 8;
  const taps = opts.taps ?? 3;
  const kinds = opts.kinds ?? ["convolution", "attention", "convolution"];
  const writes: { target: FakeBuffer; offset: number; data: Float32Array }[] = [];
  const winLayers = kinds.filter((k) => k === "convolution").map((_, i) => ({ tag: `win-${i}` }));
  const woutLayers = kinds.filter((k) => k === "convolution").map((_, i) => ({ tag: `wout-${i}` }));

  return {
    writes,
    model: {
      plan: {
        batch: opts.batch ?? 4,
        dim,
        kinds,
        convolution: opts.hasConvPlan === false ? null : { taps },
      },
      device: {
        queue: {
          writeBuffer(target: FakeBuffer, offset: number, data: Float32Array) {
            writes.push({ target, offset, data: new Float32Array(data) });
            target.data.set(data, offset / 4);
          },
        },
      },
      block: {
        xb: makeFakeBuffer(dim * 4),
        step: makeFakeBuffer(16),
        quantizeXb: { tag: "qxb" },
      },
      tokens:
        opts.hasTokenState === false
          ? undefined
          : {
              xb: makeFakeBuffer(dim * 4),
              step: makeFakeBuffer(16),
              u: { quantizeNormed: makeFakeBuffer(16) },
            },
      weights: {
        vectors: {
          conv: opts.hasConvVec === false ? undefined : makeFakeBuffer(taps * dim * 4),
          attentionPost: makeFakeBuffer(dim * 4),
        },
        matrices: {
          win: { pieces: [{ layers: winLayers }] },
          wout: { pieces: [{ layers: woutLayers }] },
        },
      },
    },
  };
}

function runBlock(fakeModel: unknown) {
  return Reflect.apply(convolution.block, convolution, [fakeModel]);
}

beforeEach(() => {
  allocatedBuffers.length = 0;
  uniformPayloads.length = 0;
  dispatchedCalls.length = 0;
});

describe("gpu/convolution (T1805)", () => {
  it("declares win/wout matrices and validates plan dimensions on block()", async () => {
    expect(convolution.matrices()).toEqual({ mix: ["win"], join: ["wout"] });

    await expect(runBlock(makeFakeModel({ hasConvPlan: false }).model)).rejects.toThrow("missing convolution plan");
    await expect(runBlock(makeFakeModel({ batch: 0 }).model)).rejects.toThrow("plan.batch");
    await expect(runBlock(makeFakeModel({ dim: -4 }).model)).rejects.toThrow("plan.dim");
    await expect(runBlock(makeFakeModel({ taps: 0 }).model)).rejects.toThrow("plan.convolution.taps");
    await expect(runBlock(makeFakeModel({ kinds: ["attention", "attention"] }).model)).rejects.toThrow(
      "at least one convolution layer",
    );
  });

  it("allocates state/mixed buffers, enforces layer/count bounds, and handles last vs non-last steps", async () => {
    const { model } = makeFakeModel({ batch: 2, dim: 8, taps: 3, kinds: ["convolution", "convolution"] });
    const blk = await runBlock(model);
    expect(blk.states).toHaveLength(1);
    expect(blk.states[0].bytes).toBe(2 * 3 * 8 * 4);

    // Out-of-bounds place rejected
    expect(() =>
      blk.layer({
        place: 2,
        product: () => [],
        out: () => [],
      }),
    ).toThrow("out of bounds");
    expect(() =>
      blk.layer({
        place: -1,
        product: () => [],
        out: () => [],
      }),
    ).toThrow("out of bounds");

    // Normal non-last step dispatches both SHORT_CONV and CONV_STATE and runs quantize/wout
    const multipliedCalls: unknown[] = [];
    const quantizedCalls: unknown[] = [];
    const step = blk.layer({
      place: 1,
      product: (name: string) => [{ name }],
      out: (name: string) => [{ name }],
    });
    expect(Array.from(uniformPayloads.at(-1) ?? [])).toEqual([8, 3, 24, 0]);

    // Invalid count when !last
    expect(() =>
      step({
        pass: {},
        count: 0,
        last: false,
        multiplied: () => {},
        quantized: () => {},
      }),
    ).toThrow("convolution dispatch count");

    const doneNonLast = step({
      pass: {},
      count: 2,
      last: false,
      multiplied: (p: unknown) => multipliedCalls.push(p),
      quantized: (q: unknown) => quantizedCalls.push(q),
    });
    expect(doneNonLast).toBe(false);
    expect(multipliedCalls).toHaveLength(2);
    expect(quantizedCalls).toHaveLength(1);
    expect(dispatchedCalls.map((d) => d.pipeline)).toEqual(["SHORT_CONV", "CONV_STATE"]);
    expect(dispatchedCalls[0].y).toBe(2);

    // Last layer skips SHORT_CONV, quantize, and wout, returning true
    dispatchedCalls.length = 0;
    multipliedCalls.length = 0;
    quantizedCalls.length = 0;
    const doneLast = step({
      pass: {},
      count: 0,
      last: true,
      multiplied: (p: unknown) => multipliedCalls.push(p),
      quantized: (q: unknown) => quantizedCalls.push(q),
    });
    expect(doneLast).toBe(true);
    expect(multipliedCalls).toHaveLength(1);
    expect(quantizedCalls).toHaveLength(0);
    expect(dispatchedCalls.map((d) => d.pipeline)).toEqual(["CONV_STATE"]);
  });

  it("validates token step indices and builds token pass sequence", async () => {
    const { model } = makeFakeModel({ dim: 8, taps: 3, kinds: ["convolution"] });
    const blk = await runBlock(model);
    const tok = await blk.tokens({
      params: (rows: number, n: number) => ({ rows, n }),
      layers: [0],
    });

    const stepArgs = {
      l: 0,
      place: 0,
      matrix: (_role: string, _w: unknown, _inp: unknown, _p: unknown, _rows: number, _out: unknown) => [
        "MAT",
        {},
        1,
        1,
      ],
      plain: () => ({ quantize: [["Q", {}, 1, 1]], input: [] }),
      joining: () => [["JOIN", {}, 1, 1]],
      normed: { norm: [["NORM", {}, 1, 1]], quantize: [], input: [] },
    };

    const passes = tok.step(stepArgs);
    expect(passes.map((p: unknown[]) => p[0])).toEqual(["NORM", "MAT", "SHORT_CONV", "CONV_STATE", "Q", "JOIN"]);

    expect(() => tok.step({ ...stepArgs, place: 1 })).toThrow("convolution token place");
    expect(() => tok.step({ ...stepArgs, l: 1 })).toThrow("convolution token layer");

    const { model: noTokens } = makeFakeModel({ hasTokenState: false, kinds: ["convolution"] });
    const blkNoTok = await runBlock(noTokens);
    const tokNoState = await blkNoTok.tokens({
      params: (rows: number, n: number) => ({ rows, n }),
      layers: [0],
    });
    expect(() => tokNoState.step(stepArgs)).toThrow("missing convolution token state");
  });

  it("verifies first() numerical stability on zero-scale rows and guarantees read.unmap() on error", async () => {
    const dim = 4;
    const taps = 3;
    const { model, writes } = makeFakeModel({ dim, taps, kinds: ["convolution"] });
    const blk = await runBlock(model);
    const owned: FakeBuffer[] = [];
    const first = blk.first(owned);

    expect(owned).toHaveLength(1);
    const readBuf = owned[0];
    const rows0 = writes[0].data;
    expect(rows0).toHaveLength(taps * dim);

    // Simulate exact shifted rows + all-zero `now` (tests largest(now) === 0 without NaN)
    const expectedAfter = new Float32Array(taps * dim);
    expectedAfter.set(rows0.subarray(dim), 0);
    // last row stays all zeros because mixedOut is all zeros
    const copyCalls: number[] = [];
    first.copies({
      copyBufferToBuffer(_src: unknown, _so: number, dst: FakeBuffer, _do: number, size: number) {
        copyCalls.push(size);
        dst.data.set(expectedAfter);
      },
    });
    expect(copyCalls).toEqual([taps * dim * 4]);

    const resZero = await first.then({
      xn: new Float64Array(dim),
      matmul: (name: string) => (name === "win" ? new Float64Array(3 * dim) : new Float64Array(dim)),
      vectorOf: () => new Float32Array(taps * dim).fill(1),
      behind: (v: Float64Array) => v,
      off: (a: Float32Array, b: Float64Array) => {
        let m = 0;
        for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
        return m;
      },
      largest: (v: Float64Array) => {
        let m = 0;
        for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i]));
        return m;
      },
      line: 1e-4,
    });
    expect(resZero.wrong).toBeNull();
    expect(readBuf.mapped).toBe(false);
    expect(readBuf.unmappedCount).toBe(1);

    // Force getMappedRange() to throw and verify read.unmap() STILL runs via finally
    readBuf.throwOnGetMappedRange = true;
    await expect(
      first.then({
        xn: new Float64Array(dim),
        matmul: () => new Float64Array(3 * dim),
        vectorOf: () => new Float32Array(taps * dim),
        behind: (v: Float64Array) => v,
        off: () => 0,
        largest: () => 1,
        line: 1e-4,
      }),
    ).rejects.toThrow("mapped range failure");
    expect(readBuf.mapped).toBe(false);
    expect(readBuf.unmappedCount).toBe(2);
  });
});
