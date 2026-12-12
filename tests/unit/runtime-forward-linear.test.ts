// tests/unit/runtime-forward-linear.test.ts (T1723): Unit & contract tests for src/runtime/forward/linear.ts.
import { describe, expect, it } from "vitest";
import type { Layer, Plan } from "../../src/runtime/contracts/plan.ts";
import { keyValueCache } from "../../src/runtime/forward/cache.ts";
import type { Core, Held, Product, Room } from "../../src/runtime/forward/kinds.ts";
import { DELTA_MOST, linear } from "../../src/runtime/forward/linear.ts";
import { REASONS } from "../../src/runtime/forward/reasons.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";
import { KIND, type Kernels } from "../../src/runtime/jobs.ts";

function isKernels(value: object): value is Kernels {
  return (
    "mul_mat_vec_f32" in value &&
    typeof value.mul_mat_vec_f32 === "function" &&
    "convolve" in value &&
    typeof value.convolve === "function" &&
    "rms_norm" in value &&
    typeof value.rms_norm === "function" &&
    "swiglu" in value &&
    typeof value.swiglu === "function"
  );
}

function makeDummyLayer(place = 0): Layer {
  return {
    kind: "linear",
    place,
    rope: false,
    window: 0,
    local: false,
    head: 4,
    kv_heads: 1,
    rotary: 0,
    wide: false,
    stack: place,
    double: false,
    ffn: place,
    kept: -1,
    reads: -1,
  };
}

function makeSizes(overrides: Partial<Sizes> = {}): Sizes {
  return {
    dim: 4,
    hidden: 8,
    heads: 2,
    kvHeads: 1,
    seqLen: 16,
    kinds: ["linear", "linear", "linear", "attention"],
    widths: {
      q: 4,
      kv: 4,
      linear: { mixed: 16, keys: 4, read: 8 },
      rotated: [],
    },
    gate: false,
    headGate: false,
    numbers: {
      linear: { every: 4, key_heads: 2, value_heads: 4, key_dim: 2, value_dim: 2, conv: 3 },
      convolution: null,
      tiled: false,
    },
    ...overrides,
  };
}

function makePlan(sizes: Sizes, overrides: Partial<Plan> = {}): Plan {
  return {
    arch: "qwen35",
    dim: sizes.dim,
    hidden_dim: sizes.hidden,
    n_layers: sizes.kinds.length,
    n_heads: sizes.heads,
    n_kv_heads: sizes.kvHeads,
    head_size: sizes.dim / sizes.heads,
    vocab_size: 32,
    seq_len: sizes.seqLen,
    rotary: 0,
    parallel_residual: false,
    kv_start: 4,
    rms_norm_eps: 1e-5,
    shared_classifier: true,
    int8: false,
    relaxed: false,
    tensors: {},
    derived: {},
    outliers: [],
    linear: sizes.numbers.linear ?? null,
    unturned: [],
    convolution: null,
    rotated: 0,
    half_kv: false,
    tiled: Boolean(sizes.numbers.tiled),
    own_kinds: false,
    layers: sizes.kinds.map((_, i) => makeDummyLayer(i)),
    widths: sizes.widths,
    activation: "silu",
    layer_norm: false,
    gated_ffn: true,
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    moe: null,
    sparse_attn: null,
    gated_residual: null,
    ngram_ple: null,
    ...overrides,
  };
}

function makeHeld(rows: number, n: number): Held {
  return {
    rows,
    n,
    kind: "f32",
    layer: (l: number) => [l * rows * n * 4],
  };
}

function createTestRoom(byteLength = 32768, initialFill = 0, startCursor = 4096) {
  const buffer = new ArrayBuffer(byteLength);
  if (initialFill !== 0) {
    new Uint8Array(buffer).fill(initialFill);
  }
  let cursor = startCursor;
  const allocCalls: number[] = [];
  let overrideNextAlloc: number | null = null;
  let failNextAlloc = false;

  const room: Room = {
    alloc(bytes: number): number {
      allocCalls.push(bytes);
      if (failNextAlloc) {
        failNextAlloc = false;
        throw new Error("Simulated OOM during room.alloc");
      }
      if (overrideNextAlloc !== null) {
        const at = overrideNextAlloc;
        overrideNextAlloc = null;
        return at;
      }
      if (cursor + bytes > buffer.byteLength) {
        throw new Error(`Allocation of ${bytes} bytes exceeds room (${buffer.byteLength}).`);
      }
      const at = cursor;
      cursor += bytes;
      return at;
    },
    get F(): Float32Array {
      return new Float32Array(buffer);
    },
    get U(): Uint8Array {
      return new Uint8Array(buffer);
    },
    get H(): Uint16Array {
      return new Uint16Array(buffer);
    },
  };

  return {
    room,
    allocCalls,
    setNextAlloc(offset: number) {
      overrideNextAlloc = offset;
    },
    failAllocOnce() {
      failNextAlloc = true;
    },
  };
}

type SetupOptions = {
  sizes?: Sizes;
  planOverrides?: Partial<Plan>;
  eps?: number;
  S?: number;
  at?: Record<string, number>;
  matrices?: Partial<Record<string, Held | null>>;
  floatOffsets?: Partial<Record<string, number>>;
  initialFill?: number;
  byteLength?: number;
  onMatmuls?: (input: number, count: number, list: Product[]) => void;
  onPhase?: (jobs: number[][]) => void;
  onMulMatVec?: (out: number, x: number, w: number, n: number, start: number, end: number) => void;
};

function createCore(options: SetupOptions = {}) {
  const sizes = options.sizes ?? makeSizes();
  const plan = makePlan(sizes, options.planOverrides);
  const roomCtrl = createTestRoom(options.byteLength ?? 32768, options.initialFill ?? 0, 4096);
  const { room } = roomCtrl;

  const matmulCalls: Array<{ input: number; count: number; list: Product[] }> = [];
  const phaseCalls: number[][][] = [];
  const convolveCalls: Array<{ out: number; taps: number; rows: number; width: number; tapsCount: number }> = [];
  const rmsCalls: Array<{ out: number; x: number; w: number; n: number; eps: number }> = [];
  const swigluCalls: Array<{ out: number; gate: number; up: number; n: number }> = [];

  const kernelStub: object = {
    mul_mat_vec_f32(out: number, x: number, w: number, n: number, start: number, end: number) {
      if (options.onMulMatVec) {
        options.onMulMatVec(out, x, w, n, start, end);
      }
    },
    convolve(out: number, taps: number, rows: number, width: number, tapsCount: number) {
      convolveCalls.push({ out, taps, rows, width, tapsCount });
    },
    rms_norm(out: number, x: number, w: number, n: number, eps: number) {
      rmsCalls.push({ out, x, w, n, eps });
    },
    swiglu(out: number, gate: number, up: number, n: number) {
      swigluCalls.push({ out, gate, up, n });
    },
  };
  if (!isKernels(kernelStub)) {
    throw new Error("Test kernel stub failed Kernels type guard.");
  }

  const defaultMatrices: Record<string, Held | null> = {
    wqkv: makeHeld(16, sizes.dim),
    wz: makeHeld(8, sizes.dim),
    wout: makeHeld(sizes.dim, 8),
  };
  const matrixMap: Record<string, Held | null> = { ...defaultMatrices };
  if (options.matrices) {
    for (const [kName, val] of Object.entries(options.matrices)) {
      if (val !== undefined) matrixMap[kName] = val;
    }
  }

  const defaultFloats: Record<string, number> = {
    wb: 2048,
    wa: 2304,
    conv: 2560,
    dt_bias: 3072,
    decay: 3200,
    delta_norm: 3328,
  };
  const floatMap: Record<string, number> = { ...defaultFloats };
  if (options.floatOffsets) {
    for (const [kName, val] of Object.entries(options.floatOffsets)) {
      if (val !== undefined) floatMap[kName] = val;
    }
  }

  const defaultAt: Record<string, number> = {
    xb: 0,
    xb2: 64,
    mixed: 128,
    conv: 192,
    z: 256,
    work: 320,
    tiled: 384,
  };
  const at: Record<string, number> = { ...defaultAt, ...(options.at ?? {}) };

  const core: Core = {
    plan,
    sizes,
    eps: options.eps ?? 1e-5,
    k: kernelStub,
    room,
    floats: (name) => floatMap[name] ?? 0,
    matrix: (name) => matrixMap[name] ?? null,
    at,
    S: options.S ?? 512,
    matmuls(input, count, list) {
      matmulCalls.push({ input, count, list });
      options.onMatmuls?.(input, count, list);
    },
    phase(jobs) {
      phaseCalls.push(jobs);
      options.onPhase?.(jobs);
    },
    cache: keyValueCache({
      room,
      k: kernelStub,
      kvDim: sizes.widths.kv,
      half: false,
      start: 4,
      seqLen: sizes.seqLen,
    }),
  };

  return {
    core,
    roomCtrl,
    matmulCalls,
    phaseCalls,
    convolveCalls,
    rmsCalls,
    swigluCalls,
  };
}

describe("runtime/forward/linear metadata, sizing, and GPU contract", () => {
  it("exposes DELTA_MOST and GPU tensor/vector/plan/alone metadata", () => {
    expect(DELTA_MOST).toBe(128);
    const sizes = makeSizes();
    const gpu = linear.gpu;
    expect(gpu).toBeDefined();
    if (!gpu) return;

    expect(gpu.names).toEqual(["wqkv", "wz", "wout", "conv", "wb", "wa", "dtBias", "decay", "deltaNorm"]);
    expect(gpu.matrices).toEqual(["wqkv", "wz", "wout"]);
    expect(gpu.vectors?.(sizes)).toEqual({
      conv: ["conv", 3 * 16],
      wb: ["wb", 4 * 4],
      wa: ["wa", 4 * 4],
      dtBias: ["dt_bias", 4],
      decay: ["decay", 4],
      deltaNorm: ["delta_norm", 2],
    });
    expect(gpu.plan?.(sizes)).toEqual({
      linear: { keyHeads: 2, valueHeads: 4, keyDim: 2, valueDim: 2, taps: 3 },
    });
    expect(gpu.unfit?.(sizes)).toBeNull();

    const alone = gpu.alone;
    expect(alone).toBeDefined();
    if (!alone) return;
    expect(alone.matrices(sizes, {}, 0)).toEqual({
      wqkv: 16 * 4,
      wz: 8 * 4,
      wout: 8 * 4,
    });
    // 4 * (4*2*2 + 2*3*16 + 2*4*4 + 2*4 + 2) = 4 * (16 + 96 + 32 + 8 + 2) = 616
    expect(alone.held?.(sizes)).toBe(616);
    expect(alone.state?.(sizes)).toBe(4 * 4 * 2 * 2);
  });

  it("flags GPU unfit when key_dim > DELTA_MOST, value_dim > DELTA_MOST, or value_heads not divisible by key_heads", () => {
    const base = makeSizes();
    const lin = base.numbers.linear;
    if (!lin) throw new Error("expected linear");

    const wideKey = makeSizes({ numbers: { ...base.numbers, linear: { ...lin, key_dim: DELTA_MOST + 1 } } });
    expect(linear.gpu?.unfit?.(wideKey)).toBe(REASONS.linear);

    const wideVal = makeSizes({ numbers: { ...base.numbers, linear: { ...lin, value_dim: DELTA_MOST + 1 } } });
    expect(linear.gpu?.unfit?.(wideVal)).toBe(REASONS.linear);

    const unevenHeads = makeSizes({ numbers: { ...base.numbers, linear: { ...lin, key_heads: 3, value_heads: 4 } } });
    expect(linear.gpu?.unfit?.(unevenHeads)).toBe(REASONS.linear);

    const exactLimit = makeSizes({ numbers: { ...base.numbers, linear: { ...lin, key_dim: DELTA_MOST, value_dim: DELTA_MOST } } });
    expect(linear.gpu?.unfit?.(exactLimit)).toBeNull();
  });

  it("computes layers, widths, frame, state, and staged accurately", () => {
    const sizes = makeSizes();
    expect(linear.layers?.({ linear: null }, 4)).toBeNull();
    expect(linear.layers?.({ linear: sizes.numbers.linear }, 0)).toEqual([]);
    expect(linear.layers?.({ linear: sizes.numbers.linear }, 8)).toEqual([true, true, true, false, true, true, true, false]);

    expect(linear.widths?.({ linear: null })).toEqual({});
    expect(linear.widths?.({ linear: sizes.numbers.linear })).toEqual({
      linear: { keys: 4, read: 8, mixed: 16 },
    });

    expect(linear.frame(sizes)).toEqual({
      arrays: [
        ["mixed", 64],
        ["conv", 64],
        ["z", 32],
        ["work", 64],
      ],
      widest: 8,
    });

    const tiledSizes = makeSizes({ numbers: { ...sizes.numbers, tiled: true } });
    expect(linear.frame(tiledSizes)).toEqual({
      arrays: [
        ["mixed", 64],
        ["conv", 64],
        ["z", 32],
        ["work", 64],
        ["tiled", 32],
      ],
      widest: 8,
    });

    // stateBytes = 4*2*2*4 = 64; convBytes = 3*16*4 = 192; keyDim*4 = 8
    expect(linear.state?.(sizes, 3)).toEqual([4 * 64, 3 * 192, 8, 8]);
    expect(linear.staged?.(sizes, 3)).toBe(3 * (64 + 192));
    expect(linear.state?.(sizes, 0)).toEqual([64, 0, 8, 8]);
    expect(linear.staged?.(sizes, 0)).toBe(0);
  });

  it("rejects missing linear numbers/widths and invalid numeric bounds", () => {
    const noNumbers = makeSizes({ numbers: { linear: null, convolution: null } });
    expect(() => linear.frame(noNumbers)).toThrow(/not the numbers of the layers of its kind/);

    const noWidths = makeSizes({ widths: { q: 4, kv: 4, linear: null, rotated: [] } });
    expect(() => linear.frame(noWidths)).toThrow(/not the numbers of the layers of its kind/);

    expect(() => linear.layers?.({ linear: { every: 0, key_heads: 2, value_heads: 4, key_dim: 2, value_dim: 2, conv: 3 } }, 4)).toThrow(
      /linear\.every/,
    );
    expect(() => linear.layers?.({ linear: makeSizes().numbers.linear }, -1)).toThrow(/layer count/);
    expect(() => linear.widths?.({ linear: { every: 4, key_heads: 0, value_heads: 4, key_dim: 2, value_dim: 2, conv: 3 } })).toThrow(
      /linear\.key_heads/,
    );
    expect(() => linear.state?.(makeSizes(), -1)).toThrow(/linear layer count/);
    expect(() => linear.staged?.(makeSizes(), 1.5)).toThrow(/linear layer count/);
  });
});

describe("runtime/forward/linear make, step execution, staging, and clear", () => {
  it("initializes state, conv rows, and norm weights cleanly, and executes multi-token step with slot swaps", () => {
    const dtBiasOff = 3072;
    const decayOff = 3200;
    const { core, roomCtrl, matmulCalls, phaseCalls, convolveCalls, rmsCalls, swigluCalls } = createCore({
      initialFill: 0xaa,
      floatOffsets: { dt_bias: dtBiasOff, decay: decayOff },
      onMulMatVec(out, _x, w, _n, _start, end) {
        // Distinguish wb vs wa by checking out vs work offset
        const idx = out / 4;
        if (w === 2048) {
          // wb outputs: logits for beta sigmoid
          for (let h = 0; h < end; h++) core.room.F[idx + h] = h === 0 ? 0 : 2;
        } else {
          // wa outputs: test both softplus branches (step > 20 vs step <= 20)
          for (let h = 0; h < end; h++) core.room.F[idx + h] = h === 0 ? 25 : 0;
        }
      },
    });

    const layers = linear.make(core, 2);
    // Allocations: states (3*64=192), conv (2*192=384), qUnit (8), kUnit (8)
    expect(roomCtrl.allocCalls).toEqual([192, 384, 8, 8]);
    const statesAt = 4096;
    const convRows = 4096 + 192;
    const qUnit = convRows + 384;
    const kUnit = qUnit + 8;

    // State and conv buffers must be zero-initialized despite 0xaa fill
    for (let i = statesAt / 4; i < (statesAt + 192) / 4; i++) expect(core.room.F[i]).toBe(0);
    for (let i = convRows / 4; i < (convRows + 384) / 4; i++) expect(core.room.F[i]).toBe(0);
    // qUnit = 1 / keyDim = 0.5, kUnit = 1 / sqrt(keyDim)
    expect(core.room.F[qUnit / 4]).toBeCloseTo(0.5, 6);
    expect(core.room.F[kUnit / 4]).toBeCloseTo(1 / Math.sqrt(2), 6);

    // Seed dt_bias and decay for layer 0 (4 value heads)
    for (let h = 0; h < 4; h++) {
      core.room.F[dtBiasOff / 4 + h] = 0;
      core.room.F[decayOff / 4 + h] = -0.5;
    }
    // Seed mixed inputs for tokens 0 and 1
    for (let i = 0; i < 16; i++) {
      core.room.F[core.at.mixed / 4 + i] = i + 1;
      core.room.F[(core.at.mixed + core.S) / 4 + i] = 100 + i;
    }

    const step0 = layers.layer(0, makeDummyLayer(0));
    // Zero tokens is a clean no-op
    step0(0, 0);
    expect(matmulCalls).toHaveLength(0);
    expect(phaseCalls).toHaveLength(0);

    // Run 2 tokens through layer 0
    step0(2, 0);

    expect(matmulCalls).toHaveLength(2);
    expect(matmulCalls[0].count).toBe(2);
    expect(matmulCalls[0].list).toHaveLength(2);
    expect(matmulCalls[1].input).toBe(core.at.xb);
    expect(matmulCalls[1].count).toBe(2);

    // Verify beta sigmoid and decay softplus (including step > 20 branch) on token 0 work buffer
    const w0 = core.at.work / 4;
    expect(core.room.F[w0]).toBeCloseTo(0.5, 6);
    expect(core.room.F[w0 + 1]).toBeCloseTo(1 / (1 + Math.exp(-2)), 6);
    expect(core.room.F[w0 + 4]).toBeCloseTo(Math.exp(-0.5 * 25), 6);
    expect(core.room.F[w0 + 5]).toBeCloseTo(Math.exp(-0.5 * Math.log1p(1)), 6);

    // Verify conv ring buffer shifted: oldest=0, middle=token0, newest=token1
    expect(core.room.F[convRows / 4]).toBe(0);
    expect(core.room.F[convRows / 4 + 16]).toBe(1);
    expect(core.room.F[convRows / 4 + 32]).toBe(100);

    // Verify phase delta_rule slot swapping:
    // Token 0 reads slot 0, writes spare 2 -> slots[0]=2, spare=0
    // Token 1 reads slot 2, writes spare 0 -> slots[0]=0, spare=2
    expect(phaseCalls).toHaveLength(2);
    expect(phaseCalls[0][0][0]).toBe(KIND.delta_rule);
    expect(phaseCalls[0][0][2]).toBe(statesAt + 0 * 64);
    expect(phaseCalls[0][0][3]).toBe(statesAt + 2 * 64);
    expect(phaseCalls[1][0][2]).toBe(statesAt + 2 * 64);
    expect(phaseCalls[1][0][3]).toBe(statesAt + 0 * 64);

    // Verify convolve, rms_norm (2*keyHeads + valueHeads per token), and swiglu counts
    expect(convolveCalls).toHaveLength(2);
    expect(rmsCalls).toHaveLength(2 * (2 * 2 + 4));
    expect(swigluCalls).toHaveLength(2);
  });

  it("reorders value heads into at.tiled when plan.tiled is enabled", () => {
    const sizes = makeSizes({ numbers: { ...makeSizes().numbers, tiled: true } });
    const { core, matmulCalls } = createCore({ sizes });
    const layers = linear.make(core, 1);

    // Seed xb with 4 value heads of value_dim=2: [10,11, 20,21, 30,31, 40,41]
    // keyHeads=2, valueHeads=4, per=2:
    // h=0 -> from head 0 (10,11); h=1 -> from head 2 (30,31); h=2 -> from head 1 (20,21); h=3 -> from head 3 (40,41)
    core.room.F.set([10, 11, 20, 21, 30, 31, 40, 41], core.at.xb / 4);
    layers.layer(0, makeDummyLayer(0))(1, 0);

    const tiledOut = Array.from(core.room.F.slice(core.at.tiled / 4, core.at.tiled / 4 + 8));
    expect(tiledOut).toEqual([10, 11, 30, 31, 20, 21, 40, 41]);
    expect(matmulCalls[1].input).toBe(core.at.tiled);
  });

  it("round-trips active slots and conv rows through staging put/take and resets on clear", () => {
    const { core } = createCore({
      onPhase(jobs) {
        // Write a distinct marker into the destination state slot
        const dst = jobs[0][3];
        core.room.F[dst / 4] = 77.5;
      },
    });
    const layers = linear.make(core, 2);
    const staging = layers.staging;
    expect(staging).toBeDefined();
    if (!staging) return;
    expect(staging.bytes).toBe(2 * (64 + 192));

    // Advance layer 0 by 1 token so slots[0] becomes spare (slot 2) with marker 77.5
    core.room.F[core.at.mixed / 4] = 9.25;
    layers.layer(0, makeDummyLayer(0))(1, 0);

    // Put active state into staging buffer at offset 16384
    const stageOff = 16384;
    staging.put(stageOff);
    // Layer 0 active state is first in staging buffer
    expect(core.room.F[stageOff / 4]).toBe(77.5);
    // Layer 0 newest conv row is at stageOff + 128 (states) + 2*64 (tap index 2)
    expect(core.room.F[(stageOff + 128 + 128) / 4]).toBe(9.25);

    // Clear zeroes all states and conv rows and resets slot table
    layers.clear?.();
    const statesAt = 4096;
    const convRows = statesAt + 192;
    expect(core.room.F[statesAt / 4]).toBe(0);
    expect(core.room.F[(statesAt + 128) / 4]).toBe(0);
    expect(core.room.F[(convRows + 128) / 4]).toBe(0);

    // Take restores staging buffer back into current active slots and conv rows
    staging.take(stageOff);
    expect(core.room.F[statesAt / 4]).toBe(77.5);
    expect(core.room.F[(convRows + 128) / 4]).toBe(9.25);
  });

  it("handles count=0 layers cleanly without corrupting state", () => {
    const { core } = createCore();
    const layers = linear.make(core, 0);
    expect(layers.staging?.bytes).toBe(0);
    layers.staging?.put(0);
    layers.staging?.take(0);
    layers.clear?.();
    expect(() => layers.layer(0, makeDummyLayer(0))).toThrow(/out of bounds/);
  });
});

describe("runtime/forward/linear error guards and atomic rollback", () => {
  it("validates make() preconditions, alignment, matrices, and room allocation", () => {
    const { core: dimMismatch } = createCore({ planOverrides: { dim: 8 } });
    expect(() => linear.make(dimMismatch, 1)).toThrow(/does not match sizes\.dim/);

    const { core: badEps } = createCore({ eps: -1 });
    expect(() => linear.make(badEps, 1)).toThrow(/eps/);

    const { core: badS } = createCore({ S: 6 });
    expect(() => linear.make(badS, 1)).toThrow(/4-byte aligned/);

    const { core: badAt } = createCore({ at: { xb: 2 } });
    expect(() => linear.make(badAt, 1)).toThrow(/at\.xb/);

    const { core: missingWqkv } = createCore({ matrices: { wqkv: null } });
    expect(() => linear.make(missingWqkv, 1)).toThrow(/requires the 'wqkv' matrix/);

    const { core: missingWz } = createCore({ matrices: { wz: null } });
    expect(() => linear.make(missingWz, 1)).toThrow(/requires the 'wz' matrix/);

    const { core: missingWout } = createCore({ matrices: { wout: null } });
    expect(() => linear.make(missingWout, 1)).toThrow(/requires the 'wout' matrix/);

    const { core: badFloat } = createCore({ floatOffsets: { wb: 3 } });
    expect(() => linear.make(badFloat, 1)).toThrow(/wb offset/);

    // Tiled mode with uneven value_heads / key_heads
    const base = makeSizes();
    const lin = base.numbers.linear;
    if (!lin) throw new Error("expected linear");
    const unevenTiled = makeSizes({
      numbers: { ...base.numbers, linear: { ...lin, key_heads: 3, value_heads: 4 }, tiled: true },
    });
    const { core: badTiled } = createCore({ sizes: unevenTiled });
    expect(() => linear.make(badTiled, 1)).toThrow(/multiple of key_heads/);

    // Simulated OOM and unaligned allocation from room.alloc
    const { core: oomCore, roomCtrl: oomCtrl } = createCore();
    oomCtrl.failAllocOnce();
    expect(() => linear.make(oomCore, 1)).toThrow(/Simulated OOM/);

    const { core: unalignedCore, roomCtrl: unalignedCtrl } = createCore();
    unalignedCtrl.setNextAlloc(4098);
    expect(() => linear.make(unalignedCore, 1)).toThrow(/4-byte aligned/);
  });

  it("rejects invalid layer indices, token counts, and out-of-bounds staging offsets", () => {
    const { core } = createCore();
    const layers = linear.make(core, 2);

    expect(() => layers.layer(-1, makeDummyLayer(0))).toThrow(/linear layer index/);
    expect(() => layers.layer(2, makeDummyLayer(2))).toThrow(/out of bounds/);
    expect(() => layers.layer(0, makeDummyLayer(0))(-1, 0)).toThrow(/token count/);
    expect(() => layers.layer(0, makeDummyLayer(0))(Number.NaN, 0)).toThrow(/token count/);

    expect(() => layers.staging?.put(-4)).toThrow(/staging put offset/);
    expect(() => layers.staging?.put(core.room.U.byteLength)).toThrow(/exceeds room memory/);
    expect(() => layers.staging?.take(-4)).toThrow(/staging take offset/);
    expect(() => layers.staging?.take(core.room.U.byteLength)).toThrow(/exceeds room memory/);
  });

  it("rolls back slots, spare, state slot contents, and conv rows atomically when a mid-step error occurs", () => {
    let phaseCount = 0;
    const { core, phaseCalls } = createCore({
      onPhase(jobs) {
        phaseCount += 1;
        const dst = jobs[0][3];
        core.room.F[dst / 4] = phaseCount * 11;
        if (phaseCount === 2) {
          throw new Error("Simulated worker thread abort on token 1");
        }
      },
    });
    const layers = linear.make(core, 1);
    const statesAt = 4096;
    const convRows = statesAt + 2 * 64;

    // Seed known baseline state in slot 0 and conv rows
    core.room.F[statesAt / 4] = 42;
    core.room.F[convRows / 4] = 7;
    core.room.F[core.at.mixed / 4] = 99;
    core.room.F[(core.at.mixed + core.S) / 4] = 101;

    const step0 = layers.layer(0, makeDummyLayer(0));
    expect(() => step0(2, 0)).toThrow(/Simulated worker thread abort/);

    // State slot 0 and conv rows must be restored to pre-call values
    expect(core.room.F[statesAt / 4]).toBe(42);
    expect(core.room.F[convRows / 4]).toBe(7);

    // Subsequent valid call must still read from slot 0 and write to spare slot 1 (slots/spare rolled back!)
    phaseCount = 0;
    phaseCalls.length = 0;
    step0(1, 0);
    expect(phaseCalls).toHaveLength(1);
    expect(phaseCalls[0][0][2]).toBe(statesAt + 0 * 64);
    expect(phaseCalls[0][0][3]).toBe(statesAt + 1 * 64);
  });
});
