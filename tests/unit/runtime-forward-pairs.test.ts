import { describe, expect, it } from "vitest";
import type { Plan } from "../../src/runtime/contracts/plan.ts";
import { BETTER } from "../../src/runtime/forward/choice.ts";
import { pairsChosen } from "../../src/runtime/forward/pairs.ts";
import type { Kernels } from "../../src/runtime/jobs.ts";

function isKernels(record: Record<string, unknown>): record is Kernels {
  return typeof record === "object" && record !== null;
}

type MatmulFn = (
  xout: number,
  xq: number,
  xs: number,
  wq: number,
  ws: number,
  n: number,
  r0: number,
  r1: number,
  three: number,
) => void;

function makeKernels(overrides: {
  signed_dots?: (out: number, a: number, b: number) => void;
  mul_mat_vec_t2?: MatmulFn;
  mul_mat_vec_t2_i16?: MatmulFn;
}): Kernels {
  const record: Record<string, unknown> = { ...overrides };
  if (!isKernels(record)) throw new Error("invalid mock kernels");
  return record;
}

function makeBumpAlloc(start = 64): { alloc: (bytes: number) => number; sizes: number[] } {
  let top = start;
  const sizes: number[] = [];
  const alloc = (bytes: number): number => {
    sizes.push(bytes);
    const at = top;
    top += Math.ceil(bytes / 64) * 64;
    return at;
  };
  return { alloc, sizes };
}

function x86SignedDots(memory: WebAssembly.Memory): (out: number, a: number, b: number) => void {
  return (out: number, a: number, b: number) => {
    const u8 = new Uint8Array(memory.buffer);
    const i32 = new Int32Array(memory.buffer);
    for (let lane = 0; lane < 4; lane++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const idx = lane * 4 + k;
        sum += u8[a + idx] * u8[b + idx];
      }
      i32[out / 4 + lane] = sum;
    }
  };
}

function arm64SignedDots(memory: WebAssembly.Memory): (out: number, a: number, b: number) => void {
  return (out: number, a: number, b: number) => {
    const i8 = new Int8Array(memory.buffer);
    const i32 = new Int32Array(memory.buffer);
    for (let lane = 0; lane < 4; lane++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const idx = lane * 4 + k;
        sum += i8[a + idx] * i8[b + idx];
      }
      i32[out / 4 + lane] = sum;
    }
  };
}

function sampleTernaryTensors(rows = 128, n = 256): Plan["tensors"] {
  return {
    w1: { kind: "ternary", offset: 1024, shape: [rows, n], group: 128, scales: 2048 },
  };
}

describe("forward/pairs.ts", () => {
  it("short-circuits when relaxed is null, direct is true, or no valid ternary tensor exists", () => {
    const memory = new WebAssembly.Memory({ initial: 2 });
    let allocCalls = 0;
    const alloc = (bytes: number): number => {
      allocCalls++;
      return bytes;
    };
    const noop: MatmulFn = () => {};
    const kernels = makeKernels({
      signed_dots: x86SignedDots(memory),
      mul_mat_vec_t2: noop,
      mul_mat_vec_t2_i16: noop,
    });

    expect(
      pairsChosen({
        relaxed: null,
        memory,
        alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: true,
      }),
    ).toBe(false);

    expect(
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: true,
        clock: () => 0,
        pairs: true,
      }),
    ).toBe(false);

    expect(
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc,
        base: 0,
        tensors: {
          wq: { kind: "int8", offset: 0, shape: [64, 128], group: 128, scales: 8192 },
          rms_final_weight: { kind: "ternary", offset: 0, shape: [128], group: 128, scales: 32 },
        },
        direct: false,
        clock: () => 0,
        pairs: true,
      }),
    ).toBe(false);

    expect(
      pairsChosen({
        relaxed: makeKernels({ signed_dots: x86SignedDots(memory), mul_mat_vec_t2: noop }),
        memory,
        alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: true,
      }),
    ).toBe(false);

    expect(allocCalls).toBe(0);
  });

  it("honors explicit pairs override without probing or timing, and falls back if required kernels are missing", () => {
    const memory = new WebAssembly.Memory({ initial: 2 });
    let allocCalls = 0;
    let clockCalls = 0;
    const alloc = (): number => {
      allocCalls++;
      return 64;
    };
    const clock = (): number => {
      clockCalls++;
      return 1;
    };
    const partial = makeKernels({ mul_mat_vec_t2_i16: () => {} });

    expect(
      pairsChosen({
        relaxed: partial,
        memory,
        alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock,
        pairs: true,
      }),
    ).toBe(true);

    expect(
      pairsChosen({
        relaxed: partial,
        memory,
        alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock,
        pairs: false,
      }),
    ).toBe(false);

    expect(
      pairsChosen({
        relaxed: partial,
        memory,
        alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock,
        pairs: undefined,
      }),
    ).toBe(false);

    expect(allocCalls).toBe(0);
    expect(clockCalls).toBe(0);
  });

  it("rejects arm64 signed_dots and prevents stale-memory false positives while zeroing probe scratch", () => {
    const memory = new WebAssembly.Memory({ initial: 2 });
    let matmulCalls = 0;
    const matmul: MatmulFn = () => {
      matmulCalls++;
    };

    // arm64 signed-by-signed produces -4 per lane, not 4 * 255
    const bump1 = makeBumpAlloc(64);
    const armKernels = makeKernels({
      signed_dots: arm64SignedDots(memory),
      mul_mat_vec_t2: matmul,
      mul_mat_vec_t2_i16: matmul,
    });
    expect(
      pairsChosen({
        relaxed: armKernels,
        memory,
        alloc: bump1.alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toBe(false);
    expect(bump1.sizes).toEqual([48]);
    expect(matmulCalls).toBe(0);
    // probe scratch is cleaned up (zeroed)
    expect(Array.from(new Uint8Array(memory.buffer, 64, 48)).every((b) => b === 0)).toBe(true);

    // Pre-fill output lanes with 4 * 255 (1020) and use a no-op signed_dots: must NOT false-positive
    const i32 = new Int32Array(memory.buffer);
    for (let lane = 0; lane < 4; lane++) i32[64 / 4 + 8 + lane] = 4 * 255;
    const noopKernels = makeKernels({
      signed_dots: () => {},
      mul_mat_vec_t2: matmul,
      mul_mat_vec_t2_i16: matmul,
    });
    expect(
      pairsChosen({
        relaxed: noopKernels,
        memory,
        alloc: makeBumpAlloc(64).alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toBe(false);
    expect(Array.from(new Uint8Array(memory.buffer, 64, 48)).every((b) => b === 0)).toBe(true);

    // If signed_dots throws, probe scratch is still zeroed via finally
    const throwingKernels = makeKernels({
      signed_dots: () => {
        throw new Error("probe failure");
      },
      mul_mat_vec_t2: matmul,
      mul_mat_vec_t2_i16: matmul,
    });
    expect(() =>
      pairsChosen({
        relaxed: throwingKernels,
        memory,
        alloc: makeBumpAlloc(128).alloc,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toThrow("probe failure");
    expect(Array.from(new Uint8Array(memory.buffer, 128, 48)).every((b) => b === 0)).toBe(true);
  });

  it("selects widest ternary matrix, caps rows by MOST_BYTES, clamps tiny warmup width, and alternates rounds", () => {
    const memory = new WebAssembly.Memory({ initial: 4 });
    const bump = makeBumpAlloc(64);
    const order: number[] = [];
    const seenWidths: number[] = [];
    const seenArgs: { w: number; s: number; n: number; taken: number }[] = [];
    let t2Calls = 0;
    let t2i16Calls = 0;

    // 3D stacked tensor [4, 20000, 512]: rowBytes = 512 / 4 = 128, MOST_BYTES / 128 = 16384 < 20000
    const tensors: Plan["tensors"] = {
      wq: { kind: "ternary", offset: 100, shape: [2, 64, 64], group: 128, scales: 500 },
      w1: { kind: "ternary", offset: 4096, shape: [4, 20000, 512], group: 128, scales: 8192 },
    };

    let now = 0;
    const kernels = makeKernels({
      signed_dots: x86SignedDots(memory),
      mul_mat_vec_t2: (_out, _xq, _xs, w, s, n, _r0, r1) => {
        t2Calls++;
        if (r1 === 1) seenWidths.push(n);
        else {
          seenArgs.push({ w, s, n, taken: r1 });
          if (t2Calls > 1002) {
            order.push(0);
            now += 10;
          }
        }
      },
      mul_mat_vec_t2_i16: (_out, _xq, _xs, w, s, n, _r0, r1) => {
        t2i16Calls++;
        if (r1 === 1) seenWidths.push(n);
        else {
          seenArgs.push({ w, s, n, taken: r1 });
          if (t2i16Calls > 1002) {
            order.push(1);
            now += 8;
          }
        }
      },
    });

    const chosen = pairsChosen({
      relaxed: kernels,
      memory,
      alloc: bump.alloc,
      base: 256,
      tensors,
      direct: false,
      clock: () => now,
      pairs: undefined,
    });

    expect(chosen).toBe(true);
    // 1000 tiny + 2 warm + 11 timed = 1013 calls each
    expect(t2Calls).toBe(1013);
    expect(t2i16Calls).toBe(1013);
    expect(seenWidths.every((w) => w === 128)).toBe(true);
    expect(seenArgs[0]).toEqual({ w: 256 + 4096, s: 256 + 8192, n: 512, taken: 16384 });
    // 11 rounds alternating [0, 1] on even rounds and [1, 0] on odd rounds
    expect(order).toEqual([0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);

    // When n < 128, tiny warmup width is clamped to n
    const smallWidths: number[] = [];
    const smallKernels = makeKernels({
      signed_dots: x86SignedDots(memory),
      mul_mat_vec_t2: (_out, _xq, _xs, _w, _s, n, _r0, r1) => {
        if (r1 === 1) smallWidths.push(n);
      },
      mul_mat_vec_t2_i16: (_out, _xq, _xs, _w, _s, n, _r0, r1) => {
        if (r1 === 1) smallWidths.push(n);
      },
    });
    pairsChosen({
      relaxed: smallKernels,
      memory,
      alloc: makeBumpAlloc(64).alloc,
      base: 0,
      tensors: sampleTernaryTensors(8, 64),
      direct: false,
      clock: () => 1,
      pairs: undefined,
    });
    expect(smallWidths.length).toBe(2000);
    expect(smallWidths.every((w) => w === 64)).toBe(true);
  });

  it("applies BETTER threshold strictly and filters corrupted/negative/NaN clock deltas", () => {
    const memory = new WebAssembly.Memory({ initial: 2 });

    const runWithDurations = (t2Durations: number[], t2i16Durations: number[]): boolean => {
      let now = 0;
      let t2Idx = 0;
      let t2i16Idx = 0;
      let t2Total = 0;
      let t2i16Total = 0;
      let pendingDelta = 0;
      let readingEnd = false;

      const kernels = makeKernels({
        signed_dots: x86SignedDots(memory),
        mul_mat_vec_t2: () => {
          t2Total++;
          if (t2Total > 1002) {
            pendingDelta = t2Durations[t2Idx % t2Durations.length];
            t2Idx++;
          }
        },
        mul_mat_vec_t2_i16: () => {
          t2i16Total++;
          if (t2i16Total > 1002) {
            pendingDelta = t2i16Durations[t2i16Idx % t2i16Durations.length];
            t2i16Idx++;
          }
        },
      });

      const clock = (): number => {
        if (!readingEnd) {
          readingEnd = true;
          return now;
        }
        readingEnd = false;
        const end = now + pendingDelta;
        if (Number.isFinite(end) && end >= 0) now = end;
        return end;
      };

      return pairsChosen({
        relaxed: kernels,
        memory,
        alloc: makeBumpAlloc(64).alloc,
        base: 0,
        tensors: sampleTernaryTensors(32, 128),
        direct: false,
        clock,
        pairs: undefined,
      });
    };

    // Exact boundary: min(i16) === BETTER * min(i32) -> false (strictly less required)
    expect(runWithDurations([100], [100 * BETTER])).toBe(false);
    // Just below boundary -> true
    expect(runWithDurations([100], [100 * BETTER - 0.01])).toBe(true);
    // Negative jump in t2_i16 must NOT falsely select true when valid samples are slower
    expect(runWithDurations([10], [-50, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12])).toBe(false);
    // Isolated NaN / Infinity does not poison Math.min
    expect(runWithDurations([Number.NaN, 100, Number.POSITIVE_INFINITY], [Number.NaN, 80])).toBe(true);
    // All corrupted timings fall back safely to false
    expect(runWithDurations([Number.NaN], [10])).toBe(false);
    expect(runWithDurations([10], [-1])).toBe(false);
  });

  it("filters malformed tensor shapes, rejects invalid offsets/allocations, and zeroes out scratch on error", () => {
    const memory = new WebAssembly.Memory({ initial: 2 });
    const noop: MatmulFn = () => {};
    const kernels = makeKernels({
      signed_dots: x86SignedDots(memory),
      mul_mat_vec_t2: noop,
      mul_mat_vec_t2_i16: noop,
    });

    // All ternary tensors have invalid dimensions -> returns false without allocating
    let allocCalled = false;
    expect(
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc: () => {
          allocCalled = true;
          return 64;
        },
        base: 0,
        tensors: {
          w1: { kind: "ternary", offset: 0, shape: [0, 128], group: 128, scales: 0 },
          w2: { kind: "ternary", offset: 0, shape: [-8, 128], group: 128, scales: 0 },
          w3: { kind: "ternary", offset: 0, shape: [Number.NaN, 128], group: 128, scales: 0 },
        },
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toBe(false);
    expect(allocCalled).toBe(false);

    // Unaligned or out-of-bounds probe offset throws Error
    expect(() =>
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc: () => 66,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toThrow("unsignedSecond: invalid probe buffer offset");

    expect(() =>
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc: () => memory.buffer.byteLength - 16,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toThrow("unsignedSecond: invalid probe buffer offset");

    // Negative allocation offset throws Error
    expect(() =>
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc: () => -4,
        base: 0,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toThrow("pairsChosen: invalid probe allocation offset");

    // Negative base throws Error
    expect(() =>
      pairsChosen({
        relaxed: kernels,
        memory,
        alloc: makeBumpAlloc(64).alloc,
        base: -1,
        tensors: sampleTernaryTensors(),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toThrow("pairsChosen: invalid tensor base/offset/scales");

    // Out scratch buffer is zeroed in finally even if a matmul kernel throws
    let outOffset = -1;
    const dirtyAndThrow = makeKernels({
      signed_dots: x86SignedDots(memory),
      mul_mat_vec_t2: (out) => {
        outOffset = out;
        new Uint8Array(memory.buffer, out, 32).fill(0xab);
        throw new Error("kernel boom");
      },
      mul_mat_vec_t2_i16: noop,
    });
    expect(() =>
      pairsChosen({
        relaxed: dirtyAndThrow,
        memory,
        alloc: makeBumpAlloc(64).alloc,
        base: 0,
        tensors: sampleTernaryTensors(8, 128),
        direct: false,
        clock: () => 0,
        pairs: undefined,
      }),
    ).toThrow("kernel boom");
    expect(outOffset).toBeGreaterThan(0);
    expect(Array.from(new Uint8Array(memory.buffer, outOffset, 32)).every((b) => b === 0)).toBe(true);
  });
});
