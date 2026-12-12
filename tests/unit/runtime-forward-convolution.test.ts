// tests/unit/runtime-forward-convolution.test.ts (T1710): Unit & contract tests for src/runtime/forward/convolution.ts.
import { describe, expect, it } from "vitest";
import type { Layer, Plan } from "../../src/runtime/contracts/plan.ts";
import { keyValueCache } from "../../src/runtime/forward/cache.ts";
import { convolution } from "../../src/runtime/forward/convolution.ts";
import type { Core, Held, Product, Room } from "../../src/runtime/forward/kinds.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";
import type { Kernels } from "../../src/runtime/jobs.ts";

function isKernels(value: object): value is Kernels {
  return "short_conv" in value && typeof value.short_conv === "function";
}

function makeDummyLayer(place = 0): Layer {
  return {
    kind: "convolution",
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
    heads: 1,
    kvHeads: 1,
    seqLen: 16,
    kinds: ["convolution", "attention", "convolution"],
    widths: { q: 4, kv: 4, linear: null, rotated: [] },
    gate: false,
    headGate: false,
    numbers: {
      linear: null,
      convolution: { layers: "cac", taps: 3 },
    },
    ...overrides,
  };
}

function makePlan(sizes: Sizes, overrides: Partial<Plan> = {}): Plan {
  return {
    arch: "lfm2",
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
    linear: sizes.numbers.linear,
    unturned: [],
    convolution: sizes.numbers.convolution,
    rotated: 0,
    half_kv: false,
    tiled: false,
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

function createTestRoom(byteLength = 4096, initialFill = 0, startCursor = 256) {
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
    failOnce() {
      failNextAlloc = true;
    },
  };
}

interface ShortConvCall {
  out: number;
  taps: number;
  rows: number;
  mixed: number;
  dim: number;
  tapsCount: number;
}

interface MatmulCall {
  input: number;
  count: number;
  list: Product[];
}

function createTestCore(options?: {
  sizes?: Sizes;
  plan?: Plan;
  roomBytes?: number;
  roomFill?: number;
  at?: Record<string, number>;
  S?: number;
  tapsOffset?: number;
  win?: Held | null;
  wout?: Held | null;
  onShortConv?: (call: ShortConvCall, room: Room) => void;
  onMatmuls?: (call: MatmulCall) => void;
}) {
  const sizes = options?.sizes ?? makeSizes();
  const plan = options?.plan ?? makePlan(sizes);
  const testRoom = createTestRoom(options?.roomBytes ?? 4096, options?.roomFill ?? 0);
  const shortConvCalls: ShortConvCall[] = [];
  const matmulCalls: MatmulCall[] = [];
  const win = options && "win" in options ? (options.win ?? null) : makeHeld(sizes.dim * 3, sizes.dim);
  const wout = options && "wout" in options ? (options.wout ?? null) : makeHeld(sizes.dim, sizes.dim);
  const tapsOffset = options?.tapsOffset ?? 64;

  const kernelsObj = {
    short_conv(out: number, taps: number, rows: number, mixed: number, dim: number, tapsCount: number): void {
      const call: ShortConvCall = { out, taps, rows, mixed, dim, tapsCount };
      shortConvCalls.push(call);
      if (options?.onShortConv) {
        options.onShortConv(call, testRoom.room);
      } else {
        // Default deterministic kernel behavior: write token marker into newest row and out
        const newestRow = rows / 4 + (tapsCount - 1) * dim;
        const val = shortConvCalls.length;
        for (let i = 0; i < dim; i++) {
          testRoom.room.F[newestRow + i] = val * 10 + i;
          testRoom.room.F[out / 4 + i] = val * 100 + i;
        }
      }
    },
    to_f16(): number {
      return 0;
    },
    from_f16(): void {},
  };

  if (!isKernels(kernelsObj)) {
    throw new Error("Test kernels fixture failed type guard.");
  }

  const cache = keyValueCache({
    room: testRoom.room,
    k: kernelsObj,
    kvDim: sizes.widths.kv,
    half: false,
    start: 4,
    seqLen: sizes.seqLen,
  });

  const core: Core = {
    plan,
    sizes,
    eps: 1e-5,
    k: kernelsObj,
    room: testRoom.room,
    floats(name) {
      if (name === "conv") return tapsOffset;
      return 0;
    },
    matrix(name) {
      if (name === "win") return win;
      if (name === "wout") return wout;
      return null;
    },
    at: options?.at ?? { xb: 1024, xb2: 1280, mixed: 1536 },
    S: options?.S ?? 64,
    matmuls(input, count, list) {
      const call: MatmulCall = { input, count, list };
      matmulCalls.push(call);
      if (options?.onMatmuls) {
        options.onMatmuls(call);
      }
    },
    phase() {},
    cache,
  };

  return {
    core,
    testRoom,
    shortConvCalls,
    matmulCalls,
    win,
    wout,
  };
}

describe("T1710: runtime/forward/convolution.ts guards, state transitions, and cleanup", () => {
  describe("metadata, GPU descriptors, layers, frame, state, and staged sizing", () => {
    it("exposes expected GPU descriptors and plan numbers", () => {
      const sizes = makeSizes({ dim: 8, numbers: { linear: null, convolution: { layers: "ccac", taps: 4 } } });
      expect(convolution.gpu?.names).toEqual(["win", "wout", "conv"]);
      expect(convolution.gpu?.matrices).toEqual(["win", "wout"]);
      expect(convolution.gpu?.vectors?.(sizes)).toEqual({ conv: ["conv", 32] });
      expect(convolution.gpu?.plan?.(sizes)).toEqual({ convolution: { taps: 4 } });
    });

    it("maps layer strings to booleans and returns null when convolution is absent", () => {
      expect(convolution.layers?.({ linear: null, convolution: null }, 4)).toBeNull();
      expect(convolution.layers?.({ linear: null, convolution: { layers: "cacca", taps: 3 } }, 5)).toEqual([
        true,
        false,
        true,
        true,
        false,
      ]);
      expect(convolution.layers?.({ linear: null, convolution: { layers: "", taps: 3 } }, 0)).toEqual([]);
    });

    it("computes frame, state, and staged byte counts consistently", () => {
      const sizes = makeSizes({ dim: 6, numbers: { linear: null, convolution: { layers: "cc", taps: 3 } } });
      expect(convolution.frame(sizes)).toEqual({ arrays: [["mixed", 3 * 6 * 4]] });
      expect(convolution.state?.(sizes, 2)).toEqual([2 * 3 * 6 * 4]);
      expect(convolution.staged?.(sizes, 2)).toBe(2 * 3 * 6 * 4);
      expect(convolution.state?.(sizes, 0)).toEqual([0]);
      expect(convolution.staged?.(sizes, 0)).toBe(0);
    });

    it("rejects missing convolution metadata, invalid taps/dim, short layers string, and overflow", () => {
      const noConv = makeSizes({ numbers: { linear: null, convolution: null } });
      expect(() => convolution.frame(noConv)).toThrowError(
        "The plan has a layer that keeps a state, and not the numbers of the layers of its kind.",
      );
      expect(() => convolution.state?.(noConv, 1)).toThrowError(/numbers of the layers of its kind/);
      expect(() => convolution.gpu?.plan?.(noConv)).toThrowError(/numbers of the layers of its kind/);

      for (const badTaps of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
        const s = makeSizes({ numbers: { linear: null, convolution: { layers: "c", taps: badTaps } } });
        expect(() => convolution.frame(s)).toThrowError(/convolution\.taps/);
      }
      for (const badDim of [0, -4, 2.5, Number.NaN, Number.POSITIVE_INFINITY]) {
        const s = makeSizes({ dim: badDim });
        expect(() => convolution.frame(s)).toThrowError(/sizes\.dim/);
      }

      const huge = makeSizes({ dim: 1e15, numbers: { linear: null, convolution: { layers: "c", taps: 100 } } });
      expect(() => convolution.state?.(huge, 1)).toThrowError(/overflows safe integer/);
      expect(() => convolution.gpu?.vectors?.(huge)).toThrowError(/overflows safe integer/);

      expect(() => convolution.state?.(makeSizes(), -1)).toThrowError(/non-negative safe integer/);
      expect(() => convolution.staged?.(makeSizes(), 1.5)).toThrowError(/non-negative safe integer/);
      expect(() => convolution.layers?.({ linear: null, convolution: { layers: "ca", taps: 3 } }, 3)).toThrowError(
        /shorter than layer count/,
      );
      expect(() => convolution.layers?.({ linear: null, convolution: { layers: "ca", taps: 3 } }, -1)).toThrowError(
        /layer count/,
      );
    });
  });

  describe("make(), layer execution, clear(), and staging round-trip", () => {
    it("zero-initializes dirty room memory on make() and runs multi-token rolling shifts accurately", () => {
      const { core, testRoom, shortConvCalls, matmulCalls, win, wout } = createTestCore({
        roomFill: 0xff,
      });
      const layers = convolution.make(core, 2);
      const convBytes = 3 * 4 * 4; // taps=3, dim=4, f32=4 -> 48 bytes/layer
      expect(layers.staging?.bytes).toBe(2 * convBytes);

      const convRows = 256; // startCursor of createTestRoom
      // Memory allocated for convRows must be zeroed despite dirty room fill
      const initialSlice = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + 2 * convBytes) / 4));
      expect(initialSlice.every((v) => v === 0)).toBe(true);

      const step0 = layers.layer(0, makeDummyLayer(0));
      const step1 = layers.layer(1, makeDummyLayer(1));

      // 0-token step is a clean no-op
      step0(0, 0);
      expect(matmulCalls).toHaveLength(0);
      expect(shortConvCalls).toHaveLength(0);

      // Run 2 tokens on layer 0
      step0(2, 0);
      expect(matmulCalls).toEqual([
        { input: 1024, count: 2, list: [[win, 1536, 64, 0]] },
        { input: 1024, count: 2, list: [[wout, 1280, 64, 0]] },
      ]);
      expect(shortConvCalls).toEqual([
        { out: 1024, taps: 64, rows: convRows, mixed: 1536, dim: 4, tapsCount: 3 },
        { out: 1024 + 64, taps: 64, rows: convRows, mixed: 1536 + 64, dim: 4, tapsCount: 3 },
      ]);

      // After 2 tokens: row 0 = [0,0,0,0], row 1 = token 1 ([10,11,12,13]), row 2 = token 2 ([20,21,22,23])
      const layer0Rows = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + convBytes) / 4));
      expect(layer0Rows).toEqual([0, 0, 0, 0, 10, 11, 12, 13, 20, 21, 22, 23]);

      // Layer 1's rows remain untouched (all zeros)
      const layer1RowsBefore = Array.from(
        testRoom.room.F.slice((convRows + convBytes) / 4, (convRows + 2 * convBytes) / 4),
      );
      expect(layer1RowsBefore.every((v) => v === 0)).toBe(true);

      // Run 1 token on layer 1 and check taps offset advances by convBytes
      step1(1, 0);
      expect(shortConvCalls[2]).toEqual({
        out: 1024,
        taps: 64 + convBytes,
        rows: convRows + convBytes,
        mixed: 1536,
        dim: 4,
        tapsCount: 3,
      });
    });

    it("supports staging put/take round-trip and clear() without corrupting neighbors", () => {
      const { core, testRoom } = createTestCore();
      const layers = convolution.make(core, 2);
      const convBytes = 3 * 4 * 4;
      const totalBytes = 2 * convBytes;
      const convRows = 256;

      layers.layer(0, makeDummyLayer(0))(2, 0);
      layers.layer(1, makeDummyLayer(1))(1, 0);

      const saved = new Float32Array(testRoom.room.F.slice(convRows / 4, (convRows + totalBytes) / 4));
      expect(saved.some((v) => v !== 0)).toBe(true);

      // Stage out to offset 2048
      const stageOffset = 2048;
      layers.staging?.put(stageOffset);

      // Clear state and verify it is zeroed
      layers.clear?.();
      const afterClear = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + totalBytes) / 4));
      expect(afterClear.every((v) => v === 0)).toBe(true);

      // Restore from staging and verify exact match
      layers.staging?.take(stageOffset);
      const restored = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + totalBytes) / 4));
      expect(restored).toEqual(Array.from(saved));
    });

    it("handles count = 0 cleanly as a no-op for clear/staging and rejects layer(0)", () => {
      const { core } = createTestCore({ win: null, wout: null });
      const layers = convolution.make(core, 0);
      expect(layers.staging?.bytes).toBe(0);
      expect(() => layers.clear?.()).not.toThrow();
      expect(() => layers.staging?.put(0)).not.toThrow();
      expect(() => layers.staging?.take(0)).not.toThrow();
      expect(() => layers.layer(0, makeDummyLayer(0))).toThrowError(/out of bounds/);
    });
  });

  describe("boundary and invalid-state guards", () => {
    it("validates make() inputs, alignment, missing matrices, and allocation failures", () => {
      const sizes = makeSizes({ dim: 4 });
      const badPlan = makePlan(sizes, { dim: 8 });
      expect(() => convolution.make(createTestCore({ sizes, plan: badPlan }).core, 1)).toThrowError(
        /does not match sizes\.dim/,
      );

      expect(() => convolution.make(createTestCore().core, -1)).toThrowError(/convolution layer count/);
      expect(() => convolution.make(createTestCore({ S: 62 }).core, 1)).toThrowError(/4-byte aligned/);
      expect(() => convolution.make(createTestCore({ at: { xb: 1024, xb2: 1280 } }).core, 1)).toThrowError(/at\.mixed/);
      expect(() => convolution.make(createTestCore({ at: { xb: 1026, xb2: 1280, mixed: 1536 } }).core, 1)).toThrowError(
        /4-byte aligned/,
      );
      expect(() => convolution.make(createTestCore({ tapsOffset: 65 }).core, 1)).toThrowError(/4-byte aligned/);
      expect(() => convolution.make(createTestCore({ win: null }).core, 1)).toThrowError(/requires the 'win' matrix/);
      expect(() => convolution.make(createTestCore({ wout: null }).core, 1)).toThrowError(/requires the 'wout' matrix/);

      const oomFixture = createTestCore();
      oomFixture.testRoom.failOnce();
      expect(() => convolution.make(oomFixture.core, 1)).toThrowError(/Simulated OOM/);

      const badAllocAlign = createTestCore();
      badAllocAlign.testRoom.setNextAlloc(258);
      expect(() => convolution.make(badAllocAlign.core, 1)).toThrowError(/convRows must be 4-byte aligned/);

      const badAllocBounds = createTestCore({ roomBytes: 512 });
      badAllocBounds.testRoom.setNextAlloc(500);
      expect(() => convolution.make(badAllocBounds.core, 1)).toThrowError(/exceeds room memory/);
    });

    it("rejects out-of-bounds layer indices, invalid token counts, and out-of-bounds staging offsets", () => {
      const { core } = createTestCore({ roomBytes: 1024 });
      const layers = convolution.make(core, 2);

      expect(() => layers.layer(-1, makeDummyLayer(0))).toThrowError(/non-negative safe integer/);
      expect(() => layers.layer(2, makeDummyLayer(2))).toThrowError(/out of bounds/);
      expect(() => layers.layer(0.5, makeDummyLayer(0))).toThrowError(/non-negative safe integer/);

      const step0 = layers.layer(0, makeDummyLayer(0));
      expect(() => step0(-1, 0)).toThrowError(/token count/);
      expect(() => step0(1.5, 0)).toThrowError(/token count/);
      expect(() => step0(Number.NaN, 0)).toThrowError(/token count/);

      expect(() => layers.staging?.put(-4)).toThrowError(/staging put offset/);
      expect(() => layers.staging?.put(1000)).toThrowError(/exceeds room memory/);
      expect(() => layers.staging?.take(-4)).toThrowError(/staging take offset/);
      expect(() => layers.staging?.take(1000)).toThrowError(/exceeds room memory/);
    });
  });

  describe("error rollback and state cleanup guarantees", () => {
    it("restores rolling convolution rows if short_conv throws mid-batch", () => {
      let callCount = 0;
      const { core, testRoom } = createTestCore({
        onShortConv(call, room) {
          callCount++;
          if (callCount === 3) {
            throw new Error("Simulated kernel failure on token 2");
          }
          const newestRow = call.rows / 4 + (call.tapsCount - 1) * call.dim;
          for (let i = 0; i < call.dim; i++) {
            room.F[newestRow + i] = callCount * 10 + i;
          }
        },
      });
      const layers = convolution.make(core, 1);
      const convRows = 256;
      const convBytes = 3 * 4 * 4;
      const step0 = layers.layer(0, makeDummyLayer(0));

      // Establish known valid state with 1 token
      step0(1, 0);
      const baseline = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + convBytes) / 4));
      expect(baseline).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 10, 11, 12, 13]);

      // Second call runs 3 tokens and fails on the 2nd token (callCount === 3)
      expect(() => step0(3, 1)).toThrowError("Simulated kernel failure on token 2");

      // State must be rolled back to exact baseline, not half-shifted
      const afterFailure = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + convBytes) / 4));
      expect(afterFailure).toEqual(baseline);
    });

    it("restores rolling convolution rows if output matmul throws after the convolution loop", () => {
      let matmulCount = 0;
      const { core, testRoom } = createTestCore({
        onMatmuls() {
          matmulCount++;
          // First 2 matmuls belong to the baseline step; fail on the 4th (wout of second step)
          if (matmulCount === 4) {
            throw new Error("Simulated wout matmul failure");
          }
        },
      });
      const layers = convolution.make(core, 1);
      const convRows = 256;
      const convBytes = 3 * 4 * 4;
      const step0 = layers.layer(0, makeDummyLayer(0));

      step0(1, 0);
      const baseline = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + convBytes) / 4));

      expect(() => step0(1, 1)).toThrowError("Simulated wout matmul failure");

      const afterFailure = Array.from(testRoom.room.F.slice(convRows / 4, (convRows + convBytes) / 4));
      expect(afterFailure).toEqual(baseline);
    });
  });
});
