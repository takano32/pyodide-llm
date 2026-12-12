// tests/unit/runtime-forward-perlayer.test.ts (T1730): Unit & contract tests for src/runtime/forward/perlayer.ts.
import { describe, expect, it } from "vitest";
import type { Activation, Layer, Plan, Stored, Tensors } from "../../src/runtime/contracts/plan.ts";
import { keyValueCache } from "../../src/runtime/forward/cache.ts";
import type { Core, Held, Product, Room } from "../../src/runtime/forward/kinds.ts";
import { type Rows, perLayer, tableHole } from "../../src/runtime/forward/perlayer.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";
import type { Kernels } from "../../src/runtime/jobs.ts";

function isKernels(value: object): value is Kernels {
  return (
    "rms_norm" in value &&
    typeof value.rms_norm === "function" &&
    "geglu" in value &&
    typeof value.geglu === "function" &&
    "swiglu" in value &&
    typeof value.swiglu === "function" &&
    "add" in value &&
    typeof value.add === "function"
  );
}

function makeDummyLayer(place = 0): Layer {
  return {
    kind: "attention",
    place,
    rope: true,
    window: 0,
    local: false,
    head: 4,
    kv_heads: 1,
    rotary: 4,
    wide: false,
    stack: place,
    double: false,
    ffn: place,
    kept: place,
    reads: place,
  };
}

function makeSizes(dim = 8, nLayers = 2): Sizes {
  return {
    dim,
    hidden: dim * 2,
    heads: 2,
    kvHeads: 1,
    seqLen: 16,
    kinds: Array.from({ length: nLayers }, () => "attention"),
    widths: { q: dim, kv: dim / 2, linear: null, rotated: [] },
    gate: false,
    headGate: false,
    numbers: { linear: null, convolution: null },
  };
}

function makePlan(options?: {
  dim?: number;
  nLayers?: number;
  width?: number;
  vocab?: number;
  kind?: Stored;
  group?: number;
  offset?: number;
  scales?: number;
  activation?: Activation;
  tensors?: Tensors;
}): Plan {
  const dim = options?.dim ?? 8;
  const nLayers = options?.nLayers ?? 2;
  const width = options?.width ?? 4;
  const vocab = options?.vocab ?? 10;
  const kind = options?.kind ?? "int8";
  const group = options?.group ?? (kind === "int8" ? 4 : 0);
  const offset = options?.offset ?? 1000;
  const scales = options?.scales ?? (kind === "int8" ? 5000 : 0);
  const sizes = makeSizes(dim, nLayers);
  const tensors: Tensors = options?.tensors ?? {
    per_layer_table: {
      kind,
      offset,
      scales,
      group,
      shape: [vocab, nLayers * width],
    },
    per_layer_norm: {
      kind: "f32",
      offset: 0,
      scales: 0,
      group: 0,
      shape: [width],
    },
  };
  return {
    arch: "gemma4",
    dim,
    hidden_dim: sizes.hidden,
    n_layers: nLayers,
    n_heads: sizes.heads,
    n_kv_heads: sizes.kvHeads,
    head_size: dim / sizes.heads,
    vocab_size: vocab,
    seq_len: sizes.seqLen,
    rotary: 4,
    parallel_residual: false,
    kv_start: 4,
    rms_norm_eps: 1e-5,
    shared_classifier: true,
    int8: false,
    relaxed: false,
    tensors,
    derived: {},
    outliers: [],
    linear: null,
    unturned: [],
    convolution: null,
    rotated: 0,
    half_kv: false,
    tiled: false,
    own_kinds: false,
    layers: Array.from({ length: nLayers }, (_, i) => makeDummyLayer(i)),
    widths: sizes.widths,
    activation: options?.activation ?? "gelu",
    layer_norm: false,
    gated_ffn: true,
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    moe: null,
    sparse_attn: null,
    gated_residual: null,
    ngram_ple: null,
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

function createTestRoom(byteLength = 16384, initialFill = 0, startCursor = 256) {
  const buffer = new ArrayBuffer(byteLength);
  if (initialFill !== 0) {
    new Uint8Array(buffer).fill(initialFill);
  }
  let cursor = startCursor;
  const allocCalls: number[] = [];
  const allocOffsets: number[] = [];
  let failAtCall: number | null = null;

  const room: Room = {
    alloc(bytes: number): number {
      const idx = allocCalls.length;
      allocCalls.push(bytes);
      if (failAtCall !== null && idx === failAtCall) {
        throw new Error(`Simulated OOM on alloc #${idx}`);
      }
      if (cursor + bytes > buffer.byteLength) {
        throw new Error(`Allocation of ${bytes} bytes exceeds room (${buffer.byteLength}).`);
      }
      const at = cursor;
      cursor += bytes;
      allocOffsets.push(at);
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
    allocOffsets,
    failOnAlloc(index: number) {
      failAtCall = index;
    },
  };
}

type KernelEvent =
  | { op: "matmuls"; input: number; count: number; list: Product[] }
  | { op: "rms_norm"; out: number; x: number; w: number; n: number; eps: number }
  | { op: "geglu" | "swiglu"; out: number; a: number; b: number; n: number }
  | { op: "add"; a: number; b: number; n: number };

function createTestCore(options?: {
  plan?: Plan;
  eps?: number;
  roomBytes?: number;
  roomFill?: number;
  at?: Record<string, number>;
  S?: number;
  normOffset?: number;
  postOffset?: number;
  projection?: Held | null;
  gates?: Held | null;
  projections?: Held | null;
}) {
  const plan = options?.plan ?? makePlan();
  const sizes = makeSizes(plan.dim, plan.n_layers);
  const testRoom = createTestRoom(options?.roomBytes ?? 16384, options?.roomFill ?? 0);
  const events: KernelEvent[] = [];

  const projection = options && "projection" in options ? (options.projection ?? null) : makeHeld(8, plan.dim);
  const gates = options && "gates" in options ? (options.gates ?? null) : makeHeld(4, plan.dim);
  const projections = options && "projections" in options ? (options.projections ?? null) : makeHeld(plan.dim, 4);

  const kernelsObj = {
    rms_norm(out: number, x: number, w: number, n: number, eps: number): void {
      events.push({ op: "rms_norm", out, x, w, n, eps });
    },
    geglu(out: number, a: number, b: number, n: number): void {
      events.push({ op: "geglu", out, a, b, n });
    },
    swiglu(out: number, a: number, b: number, n: number): void {
      events.push({ op: "swiglu", out, a, b, n });
    },
    add(a: number, b: number, n: number): void {
      events.push({ op: "add", a, b, n });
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
    eps: options?.eps ?? 1e-5,
    k: kernelsObj,
    room: testRoom.room,
    floats(name) {
      if (name === "per_layer_norm") return options?.normOffset ?? 64;
      if (name === "ple_post") return options?.postOffset ?? 128;
      return 0;
    },
    matrix(name) {
      if (name === "per_layer_projection") return projection;
      if (name === "ple_gate") return gates;
      if (name === "ple_proj") return projections;
      return null;
    },
    at: options?.at ?? { x: 4096, hb: 5120, xb2: 6144 },
    S: options?.S ?? 64,
    matmuls(input, count, list) {
      events.push({ op: "matmuls", input, count, list });
    },
    phase() {},
    cache,
  };

  return {
    core,
    testRoom,
    events,
    projection,
    gates,
    projections,
  };
}

describe("T1730: runtime/forward/perlayer.ts guards, state transitions, and cleanup", () => {
  describe("normal paths: int8, f32, f16 tables and gelu/silu activations", () => {
    it("returns null when the plan has no per_layer_table", () => {
      const { core } = createTestCore({ plan: makePlan({ tensors: {} }) });
      expect(perLayer(core, () => {})).toBeNull();
    });

    it("executes int8 packed inputs(), layer(), and rowsOf() with gelu/geglu and cleans read scratch", () => {
      const plan = makePlan({ dim: 8, nLayers: 2, width: 4, vocab: 10, kind: "int8", group: 4, activation: "gelu" });
      const { core, testRoom, events, projection, gates, projections } = createTestCore({ plan, roomFill: 0xaa });
      const reads: Array<[number, number, number]> = [];
      const rows: Rows = (offset, bytes, to) => {
        reads.push([offset, bytes, to]);
        if (offset < 5000) {
          for (let i = 0; i < bytes; i++) testRoom.room.U[to + i] = (i - 2) & 255;
        } else {
          new Float32Array(testRoom.room.U.buffer, to, 2).set([0.5, -2.0]);
        }
      };

      const ple = perLayer(core, rows);
      expect(ple).not.toBeNull();
      if (!ple) return;
      expect(ple.width).toBe(4);

      const inputsAddr = testRoom.allocOffsets[0];
      const readAddr = testRoom.allocOffsets[1];
      const readBytes = testRoom.allocCalls[1];
      // 2 layers * 4 width = 8 values -> 32 bytes/token; BATCH=16 -> 512 bytes
      expect(testRoom.allocCalls[0]).toBe(16 * 8 * 4);
      // Initial buffers are zeroed despite dirty roomFill
      expect(Array.from(testRoom.room.F.slice(inputsAddr / 4, inputsAddr / 4 + 16)).every((v) => v === 0)).toBe(true);

      ple.inputs([3, 7], 2);
      expect(events[0]).toEqual({ op: "matmuls", input: 4096, count: 2, list: [[projection, inputsAddr, 32, 0]] });
      // 2 tokens * 2 layers = 4 rms_norm calls
      expect(events.filter((e) => e.op === "rms_norm")).toHaveLength(4);
      expect(reads).toEqual([
        [1000 + 3 * 8, 8, readAddr],
        [5000 + 3 * 8, 8, readAddr + 64],
        [1000 + 7 * 8, 8, readAddr],
        [5000 + 7 * 8, 8, readAddr + 64],
      ]);

      const expectedRow = Array.from({ length: 8 }, (_, i) => Math.fround((i - 2) * (i < 4 ? 0.5 : -2.0)));
      expect(Array.from(testRoom.room.F.slice(inputsAddr / 4, inputsAddr / 4 + 8))).toEqual(expectedRow);
      expect(Array.from(testRoom.room.F.slice(inputsAddr / 4 + 8, inputsAddr / 4 + 16))).toEqual(expectedRow);

      // Scratch read buffer must be zeroed after addRow completes
      expect(Array.from(testRoom.room.U.slice(readAddr, readAddr + readBytes)).every((b) => b === 0)).toBe(true);

      // layer(1, 2) uses geglu and advances post norm by 1 * D (32 bytes)
      events.length = 0;
      ple.layer(1, 2);
      expect(events).toEqual([
        { op: "matmuls", input: 4096, count: 2, list: [[gates, 5120, 64, 1]] },
        { op: "geglu", out: 5120, a: 5120, b: inputsAddr + 16, n: 4 },
        { op: "geglu", out: 5120 + 64, a: 5120 + 64, b: inputsAddr + 32 + 16, n: 4 },
        { op: "matmuls", input: 5120, count: 2, list: [[projections, 6144, 64, 1]] },
        { op: "rms_norm", out: 6144, x: 6144, w: 128 + 32, n: 8, eps: 1e-5 },
        { op: "add", a: 4096, b: 6144, n: 8 },
        { op: "rms_norm", out: 6144 + 64, x: 6144 + 64, w: 128 + 32, n: 8, eps: 1e-5 },
        { op: "add", a: 4096 + 64, b: 6144 + 64, n: 8 },
      ]);

      // rowsOf writes standalone rows to target offset
      const outTarget = 8192;
      ple.rowsOf([5], 1, outTarget);
      expect(Array.from(testRoom.room.F.slice(outTarget / 4, outTarget / 4 + 8))).toEqual(expectedRow);
    });

    it("supports f32 table with silu/swiglu and f16 table decoding", () => {
      const f32Plan = makePlan({ dim: 8, nLayers: 2, width: 4, kind: "f32", activation: "silu" });
      const f32Fix = createTestCore({ plan: f32Plan });
      const f32Ple = perLayer(f32Fix.core, (_offset, bytes, to) => {
        const view = new Float32Array(f32Fix.testRoom.room.U.buffer, to, bytes / 4);
        for (let i = 0; i < view.length; i++) view[i] = i + 1.25;
      });
      expect(f32Ple).not.toBeNull();
      if (!f32Ple) return;
      f32Ple.inputs([2], 1);
      f32Fix.events.length = 0;
      f32Ple.layer(0, 1);
      expect(f32Fix.events.some((e) => e.op === "swiglu")).toBe(true);

      // f16 table: 0x3c00 = 1.0, 0xc000 = -2.0
      const f16Plan = makePlan({ dim: 8, nLayers: 1, width: 2, kind: "f16", activation: "gelu" });
      const f16Fix = createTestCore({ plan: f16Plan });
      const f16Ple = perLayer(f16Fix.core, (_offset, _bytes, to) => {
        f16Fix.testRoom.room.H[to / 2] = 0x3c00;
        f16Fix.testRoom.room.H[to / 2 + 1] = 0xc000;
      });
      expect(f16Ple).not.toBeNull();
      if (!f16Ple) return;
      const target = 8192;
      f16Ple.rowsOf([0], 1, target);
      expect(Array.from(f16Fix.testRoom.room.F.slice(target / 4, target / 4 + 2))).toEqual([1.0, -2.0]);
    });

    it("treats count = 0 as a clean no-op for rowsOf, inputs, and layer", () => {
      const { core, events } = createTestCore();
      let readCalls = 0;
      const ple = perLayer(core, () => {
        readCalls++;
      });
      expect(ple).not.toBeNull();
      if (!ple) return;
      ple.rowsOf([], 0, 8192);
      ple.inputs([], 0);
      ple.layer(0, 0);
      expect(readCalls).toBe(0);
      expect(events).toHaveLength(0);
    });
  });

  describe("tableHole() contract and guards", () => {
    it("computes exact [start, end) ranges for int8, f32, f16, and returns null when absent", () => {
      expect(tableHole({})).toBeNull();
      expect(
        tableHole({
          per_layer_table: { kind: "int8", offset: 1000, scales: 5000, group: 4, shape: [10, 8] },
        }),
      ).toEqual([1000, 5000 + 10 * 8]);
      expect(
        tableHole({
          per_layer_table: { kind: "f32", offset: 2000, scales: 0, group: 0, shape: [5, 8] },
        }),
      ).toEqual([2000, 2000 + 5 * 8 * 4]);
      expect(
        tableHole({
          per_layer_table: { kind: "f16", offset: 2000, scales: 0, group: 0, shape: [5, 8] },
        }),
      ).toEqual([2000, 2000 + 5 * 8 * 2]);
    });

    it("rejects unsupported kinds, bad shapes/groups, and inverted ranges in tableHole", () => {
      expect(() =>
        tableHole({
          per_layer_table: { kind: "ternary", offset: 1000, scales: 5000, group: 4, shape: [10, 8] },
        }),
      ).toThrowError('This engine reads no row of a table stored as "ternary".');
      expect(() =>
        tableHole({
          per_layer_table: { kind: "u8", offset: 1000, scales: 0, group: 0, shape: [10, 8] },
        }),
      ).toThrowError('This engine reads no row of a table stored as "u8".');
      expect(() =>
        tableHole({
          per_layer_table: { kind: "int8", offset: 1000, scales: 5000, group: 3, shape: [10, 8] },
        }),
      ).toThrowError(/must be divisible by group/);
      expect(() =>
        tableHole({
          per_layer_table: { kind: "int8", offset: 9000, scales: 100, group: 4, shape: [2, 8] },
        }),
      ).toThrowError(/precedes start/);
    });
  });

  describe("boundary and invalid-state guards", () => {
    it("rejects malformed plan config, missing tensors/matrices, bad alignment, and alloc failures", () => {
      // missing per_layer_norm
      const noNorm = makePlan({
        tensors: {
          per_layer_table: { kind: "f32", offset: 0, scales: 0, group: 0, shape: [4, 8] },
        },
      });
      expect(() => perLayer(createTestCore({ plan: noNorm }).core, () => {})).toThrowError("missing per_layer_norm");

      // unsupported activation
      const badAct = makePlan({ activation: "relu2" });
      expect(() => perLayer(createTestCore({ plan: badAct }).core, () => {})).toThrowError(
        'This engine has no gate whose activation is "relu2".',
      );

      // unsupported table storage kinds
      const ternary = makePlan({ kind: "ternary", group: 4, scales: 5000 });
      expect(() => perLayer(createTestCore({ plan: ternary }).core, () => {})).toThrowError(
        'This engine reads no row of a table stored as "ternary".',
      );
      const rawU8 = makePlan({ kind: "u8", group: 0, scales: 0 });
      expect(() => perLayer(createTestCore({ plan: rawU8 }).core, () => {})).toThrowError(
        'This engine reads no row of a table stored as "u8".',
      );

      // mismatched row width
      const badShape = makePlan({
        dim: 8,
        nLayers: 2,
        width: 4,
        tensors: {
          per_layer_table: { kind: "f32", offset: 0, scales: 0, group: 0, shape: [10, 12] },
          per_layer_norm: { kind: "f32", offset: 0, scales: 0, group: 0, shape: [4] },
        },
      });
      expect(() => perLayer(createTestCore({ plan: badShape }).core, () => {})).toThrowError(/does not match layers \* width/);

      // non-divisible group
      const badGroup = makePlan({ kind: "int8", group: 3 });
      expect(() => perLayer(createTestCore({ plan: badGroup }).core, () => {})).toThrowError(/must be divisible by group/);

      // invalid eps, missing matrices, unaligned offsets, OOM
      expect(() => perLayer(createTestCore({ eps: Number.NaN }).core, () => {})).toThrowError(/eps must be/);
      expect(() => perLayer(createTestCore({ projection: null }).core, () => {})).toThrowError(/per_layer_projection/);
      expect(() => perLayer(createTestCore({ gates: null }).core, () => {})).toThrowError(/ple_gate/);
      expect(() => perLayer(createTestCore({ projections: null }).core, () => {})).toThrowError(/ple_proj/);
      expect(() => perLayer(createTestCore({ S: 62 }).core, () => {})).toThrowError(/4-byte aligned/);
      expect(() => perLayer(createTestCore({ at: { x: 4098, hb: 5120, xb2: 6144 } }).core, () => {})).toThrowError(
        /at\.x must be 4-byte aligned/,
      );

      const oomFix = createTestCore();
      oomFix.testRoom.failOnAlloc(1);
      expect(() => perLayer(oomFix.core, () => {})).toThrowError(/Simulated OOM on alloc #1/);
    });

    it("enforces token id, batch capacity, layer index, and target memory bounds", () => {
      const { core } = createTestCore({ roomBytes: 8192 });
      const ple = perLayer(core, () => {});
      expect(ple).not.toBeNull();
      if (!ple) return;

      expect(() => ple.inputs([0], 17)).toThrowError(/exceeds per-layer inputs batch capacity/);
      expect(() => ple.inputs([0], 2)).toThrowError(/smaller than count/);
      expect(() => ple.inputs([10], 1)).toThrowError(/out of bounds for per_layer_table vocab/);
      expect(() => ple.inputs([-1], 1)).toThrowError(/token id/);
      expect(() => ple.layer(-1, 1)).toThrowError(/layer index/);
      expect(() => ple.layer(2, 1)).toThrowError(/out of bounds for 2 layers/);
      expect(() => ple.layer(0, 17)).toThrowError(/exceeds per-layer inputs batch capacity/);
      expect(() => ple.rowsOf([0], 1, 8180)).toThrowError(/exceeds room memory/);
      expect(() => ple.rowsOf([0], 1, 8002)).toThrowError(/4-byte aligned/);
    });
  });

  describe("resource cleanup guarantees on error", () => {
    it("zeroes read scratch and partially written rowsOf/inputs buffers when rows() throws mid-batch", () => {
      const plan = makePlan({ dim: 8, nLayers: 2, width: 4, vocab: 10, kind: "f32" });
      const { core, testRoom } = createTestCore({ plan });
      let failOnCall = 2;
      let calls = 0;
      const rows: Rows = (_offset, bytes, to) => {
        calls++;
        const view = new Float32Array(testRoom.room.U.buffer, to, bytes / 4);
        view.fill(42.5);
        if (calls === failOnCall) {
          throw new Error("Simulated OPFS read failure");
        }
      };

      const ple = perLayer(core, rows);
      expect(ple).not.toBeNull();
      if (!ple) return;

      const inputsAddr = testRoom.allocOffsets[0];
      const readAddr = testRoom.allocOffsets[1];
      const readBytes = testRoom.allocCalls[1];

      // Fail on 2nd token of rowsOf
      const outTarget = 8192;
      expect(() => ple.rowsOf([1, 2], 2, outTarget)).toThrowError("Simulated OPFS read failure");
      expect(Array.from(testRoom.room.U.slice(readAddr, readAddr + readBytes)).every((b) => b === 0)).toBe(true);
      expect(Array.from(testRoom.room.F.slice(outTarget / 4, outTarget / 4 + 16)).every((v) => v === 0)).toBe(true);

      // Fail on 2nd token of inputs()
      calls = 0;
      failOnCall = 2;
      expect(() => ple.inputs([1, 2], 2)).toThrowError("Simulated OPFS read failure");
      expect(Array.from(testRoom.room.U.slice(readAddr, readAddr + readBytes)).every((b) => b === 0)).toBe(true);
      expect(Array.from(testRoom.room.F.slice(inputsAddr / 4, inputsAddr / 4 + 16)).every((v) => v === 0)).toBe(true);

      // Subsequent valid call succeeds cleanly
      failOnCall = 999;
      ple.inputs([1], 1);
      expect(Array.from(testRoom.room.F.slice(inputsAddr / 4, inputsAddr / 4 + 8)).every((v) => v === 42.5)).toBe(true);
    });
  });
});
