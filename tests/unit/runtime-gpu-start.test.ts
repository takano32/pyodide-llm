// tests/unit/runtime-gpu-start.test.ts (T1819): Unit & contract tests for src/runtime/gpu/start.ts.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Opened, Started } from "../../src/runtime/contracts/gpu/protocol.ts";

type FakeGpuError = { message: string } | null;

type FakeModel = {
  device: {
    queue: { onSubmittedWorkDone: () => Promise<void> };
    popErrorScope: () => Promise<FakeGpuError>;
  };
  adapter: { info: { vendor: string } };
  key: string;
  weights: { unjoined: string | null };
};

type MockState = {
  model: FakeModel | null;
  stopping: boolean;
  lost: string | null;
  openDeviceOk: boolean;
  openDeviceReason: string | null;
  uploadBytes: number;
  uploadLayersBytes: number;
  tablesOnBytes: number;
  uploadRestBytes: number;
  isUnwritten: boolean;
  scopeErrors: [FakeGpuError, FakeGpuError];
  blocks: Array<{ count: number; ms: number }>;
  chooseTokensError: Error | null;
  prepareError: Error | null;
  onSubmittedWorkDoneSyncThrow: boolean;
  routedCalls: Array<{ offset: number; len: number }>;
  growCalls: number[];
  unusableCalls: string[];
  endCalls: number;
  stopAskedCalls: number;
  openDeviceCalls: number;
  timeBlocksCalls: number;
};

const mockState: MockState = {
  model: null,
  stopping: false,
  lost: null,
  openDeviceOk: true,
  openDeviceReason: null,
  uploadBytes: 1024,
  uploadLayersBytes: 512,
  tablesOnBytes: 128,
  uploadRestBytes: 256,
  isUnwritten: false,
  scopeErrors: [null, null],
  blocks: [{ count: 16, ms: 2.5 }],
  chooseTokensError: null,
  prepareError: null,
  onSubmittedWorkDoneSyncThrow: false,
  routedCalls: [],
  growCalls: [],
  unusableCalls: [],
  endCalls: 0,
  stopAskedCalls: 0,
  openDeviceCalls: 0,
  timeBlocksCalls: 0,
};

function makeFakeModel(): FakeModel {
  let scopeIndex = 0;
  return {
    device: {
      queue: {
        onSubmittedWorkDone() {
          if (mockState.onSubmittedWorkDoneSyncThrow) {
            throw new Error("queue lost");
          }
          return Promise.resolve();
        },
      },
      popErrorScope() {
        const err = mockState.scopeErrors[scopeIndex] ?? null;
        scopeIndex += 1;
        return Promise.resolve(err);
      },
    },
    adapter: { info: { vendor: "test-gpu" } },
    key: "test-key",
    weights: { unjoined: null },
  };
}

vi.mock("../../src/runtime/gpu/device.ts", () => ({
  get model() {
    return mockState.model;
  },
  get stopping() {
    return mockState.stopping;
  },
  get lost() {
    return mockState.lost;
  },
  clock: () => 1000,
  describe: () => "Test GPU Adapter",
  whyOf: (error: unknown) => (error instanceof Error ? error.message : String(error)),
  within: <T>(promise: Promise<T>) => promise,
  stopAsked() {
    mockState.stopAskedCalls += 1;
    mockState.stopping = true;
  },
  handed() {},
  unusable(reason: string) {
    mockState.unusableCalls.push(reason);
    mockState.model = null;
  },
  end() {
    mockState.endCalls += 1;
    mockState.model = null;
  },
  async openDevice(_plan: unknown, onFail: (reason: string) => void) {
    mockState.openDeviceCalls += 1;
    if (!mockState.openDeviceOk) {
      if (mockState.openDeviceReason) onFail(mockState.openDeviceReason);
      return false;
    }
    mockState.model = makeFakeModel();
    return true;
  },
}));

vi.mock("../../src/runtime/gpu/weights.ts", () => ({
  upload: async () => mockState.uploadBytes,
  uploadLayers: async () => mockState.uploadLayersBytes,
  uploadRest: async () => mockState.uploadRestBytes,
  tablesOn: () => mockState.tablesOnBytes,
  unwritten: () => mockState.isUnwritten,
  routed: (_m: unknown, offset: number, bytes: Uint8Array) => {
    mockState.routedCalls.push({ offset, len: bytes.length });
  },
}));

vi.mock("../../src/runtime/gpu/forms.ts", () => ({
  chooseAttention: async () => {},
  chooseMatrices: async () => {},
  formsSaid: () => ({ form: "tiled", attention: "flash", forms: [], remembered: false }),
}));

vi.mock("../../src/runtime/gpu/block.ts", () => ({
  prepare: async () => {
    if (mockState.prepareError) throw mockState.prepareError;
  },
  bindLayers: () => {},
  grow: (_m: unknown, positions: number) => {
    mockState.growCalls.push(positions);
  },
  timeBlocks: async () => {
    mockState.timeBlocksCalls += 1;
    return mockState.blocks;
  },
}));

vi.mock("../../src/runtime/gpu/tokenforms.ts", () => ({
  chooseTokens: async () => {
    if (mockState.chooseTokensError) throw mockState.chooseTokensError;
  },
  tokensSaid: () => null,
}));

function makeOpenedPlan(overrides: Partial<Opened> = {}): Opened {
  return {
    layers: 2,
    matrices: {},
    tables: {
      classifier: { rows: 16, n: 8, packing: "int8", at: [0, 0] },
      embedding: null,
    },
    force: {},
    remembered: undefined,
    ...overrides,
  };
}

function makeStartedPlan(overrides: Partial<Started> = {}): Started {
  return {
    convolution: null,
    linear: null,
    dim: 16,
    hidden: 32,
    layers: 2,
    heads: 4,
    kvHeads: 2,
    headSize: 4,
    turned: 4,
    seqLen: 64,
    kvStart: 16,
    eps: 1e-5,
    layerNorm: false,
    parallel: false,
    activation: "silu",
    windows: [0, 0],
    local: [],
    localCos: 0,
    localSin: 0,
    kinds: ["attention", "attention"],
    places: [0, 1],
    rotated: null,
    shapes: [
      { head: 4, kvHeads: 2, wide: false, stack: 0, kept: 0, reads: 0, double: false, turned: 4 },
      { head: 4, kvHeads: 2, wide: false, stack: 1, kept: 1, reads: 1, double: false, turned: 4 },
    ],
    blockLayers: 2,
    valueNorm: false,
    perLayer: null,
    batch: 32,
    matrices: {},
    codebooks: 0,
    vectors: {
      attention: { at: 0, size: 16 },
      ffn: { at: 64, size: 16 },
    },
    rows: 0,
    tokens: null,
    cos: 0,
    sin: 0,
    staging: 0,
    force: {},
    remembered: undefined,
    direct: false,
    words: { done: 0, failed: 1, beat: 2, wanted: 3 },
    ...overrides,
  };
}

async function loadStartModule() {
  vi.resetModules();
  return import("../../src/runtime/gpu/start.ts");
}

beforeEach(() => {
  mockState.model = null;
  mockState.stopping = false;
  mockState.lost = null;
  mockState.openDeviceOk = true;
  mockState.openDeviceReason = null;
  mockState.uploadBytes = 1024;
  mockState.uploadLayersBytes = 512;
  mockState.tablesOnBytes = 128;
  mockState.uploadRestBytes = 256;
  mockState.isUnwritten = false;
  mockState.scopeErrors = [null, null];
  mockState.blocks = [{ count: 16, ms: 2.5 }];
  mockState.chooseTokensError = null;
  mockState.prepareError = null;
  mockState.onSubmittedWorkDoneSyncThrow = false;
  mockState.routedCalls = [];
  mockState.growCalls = [];
  mockState.unusableCalls = [];
  mockState.endCalls = 0;
  mockState.stopAskedCalls = 0;
  mockState.openDeviceCalls = 0;
  mockState.timeBlocksCalls = 0;
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("runtime/gpu/start normal startup, direct streaming, and fallbacks", () => {
  it("completes non-direct start(), grows KV to bounded initial positions, and posts ready", async () => {
    const posted: unknown[] = [];
    vi.stubGlobal("postMessage", (msg: unknown) => posted.push(msg));
    const { start } = await loadStartModule();
    const memory = new WebAssembly.Memory({ initial: 1 });
    let tick = 1000;
    const now = () => {
      const current = tick;
      tick += 250;
      return current;
    };

    await start(memory, makeStartedPlan({ kvStart: 16, batch: 32, seqLen: 24 }), now);

    // min(16, 24)=16, min(32, 24)=24 -> max(16, 24)=24
    expect(mockState.growCalls).toEqual([24]);
    expect(mockState.timeBlocksCalls).toBe(1);
    expect(mockState.unusableCalls).toEqual([]);
    expect(posted).toEqual([
      {
        type: "ready",
        adapter: "Test GPU Adapter",
        key: "test-key",
        bytes: 1024,
        seconds: 0.25,
        form: "tiled",
        attention: "flash",
        forms: [],
        remembered: false,
        blocks: [{ count: 16, ms: 2.5 }],
        tokens: null,
        tokensWhy: undefined,
      },
    ]);
  });

  it("falls back tokens to CPU cleanly when chooseTokens throws and skips timing on force.quick", async () => {
    const posted: unknown[] = [];
    vi.stubGlobal("postMessage", (msg: unknown) => posted.push(msg));
    mockState.chooseTokensError = new Error("naga rejected token shader");
    const { start } = await loadStartModule();
    const memory = new WebAssembly.Memory({ initial: 1 });

    await start(
      memory,
      makeStartedPlan({
        force: { quick: true },
        tokens: {
          classifier: { rows: 16, n: 8, packing: "int8", at: [0, 0] },
          embedding: null,
          final: 0,
          finalBias: 0,
          positions: 0,
          outliers: false,
          channels: [],
          ids: 0,
          most: 4,
          softcap: 0,
        },
      }),
    );

    expect(mockState.timeBlocksCalls).toBe(0);
    expect(posted).toHaveLength(1);
    expect(posted[0]).toMatchObject({
      type: "ready",
      blocks: [],
      tokensWhy: "naga rejected token shader",
    });
  });

  it("drains backlog on open(), routes weights, updates flow atomics, and finishes direct start()", async () => {
    const posted: unknown[] = [];
    vi.stubGlobal("postMessage", (msg: unknown) => posted.push(msg));
    const { open, take, start } = await loadStartModule();
    const shared = new SharedArrayBuffer(8);
    const flow = new BigInt64Array(shared);

    open(makeOpenedPlan(), shared);
    // Called immediately while open() is still awaiting openDevice -> queued in backlog
    take({ type: "weights", offset: 0, bytes: new Uint8Array([1, 2, 3, 4]) });
    await Promise.resolve();
    await Promise.resolve();

    // Direct start waits for opening, then adds uploadRest
    const memory = new WebAssembly.Memory({ initial: 1 });
    await start(memory, makeStartedPlan({ direct: true, force: { quick: true } }));

    expect(mockState.routedCalls).toEqual([{ offset: 0, len: 4 }]);
    expect(Atomics.load(flow, 0)).toBe(4n);
    expect(posted).toHaveLength(1);
    expect(posted[0]).toMatchObject({
      type: "ready",
      bytes: 512 + 128 + 256,
    });
  });
});

describe("runtime/gpu/start WebGPU error scopes, boundaries, and cleanup", () => {
  it("reports unusable when WebGPU validation or OOM error scopes fail or device is lost", async () => {
    const posted: unknown[] = [];
    vi.stubGlobal("postMessage", (msg: unknown) => posted.push(msg));
    mockState.scopeErrors = [{ message: "naga validation: binding mismatch" }, null];
    const { start } = await loadStartModule();
    const memory = new WebAssembly.Memory({ initial: 1 });

    await start(memory, makeStartedPlan({ force: { quick: true } }));
    expect(posted).toEqual([]);
    expect(mockState.unusableCalls).toHaveLength(1);
    expect(mockState.unusableCalls[0]).toContain("the GPU did not take the layers");
    expect(mockState.unusableCalls[0]).toContain("naga validation: binding mismatch");

    // Device lost before ready
    mockState.unusableCalls = [];
    mockState.scopeErrors = [null, null];
    mockState.lost = "GPU device lost: destroyed";
    await start(memory, makeStartedPlan({ force: { quick: true } }));
    expect(mockState.unusableCalls).toEqual(["GPU device lost: destroyed"]);
  });

  it("rejects invalid plan dimensions and malformed open/take inputs without deadlocking flow", async () => {
    const { open, take, start } = await loadStartModule();
    const memory = new WebAssembly.Memory({ initial: 1 });

    await start(memory, makeStartedPlan({ dim: 0 }));
    await start(memory, makeStartedPlan({ heads: 4, kvHeads: 3 }));
    await start(memory, makeStartedPlan({ eps: -1 }));
    await start(memory, makeStartedPlan({ batch: 0 }));
    expect(mockState.openDeviceCalls).toBe(0);
    expect(mockState.unusableCalls).toHaveLength(4);

    // Undersized SharedArrayBuffer in open() sets failure cleanly without throwing
    mockState.unusableCalls = [];
    open(makeOpenedPlan(), new SharedArrayBuffer(4));
    await start(memory, makeStartedPlan({ direct: true }));
    expect(mockState.unusableCalls).toHaveLength(1);
    expect(mockState.unusableCalls[0]).toContain("invalid GPU flow SharedArrayBuffer");

    // Negative offset and sync throw on onSubmittedWorkDone still notify flow[0] (no deadlock)
    const shared = new SharedArrayBuffer(8);
    const flow = new BigInt64Array(shared);
    mockState.onSubmittedWorkDoneSyncThrow = true;
    open(makeOpenedPlan(), shared);
    await Promise.resolve();
    await Promise.resolve();
    take({ type: "weights", offset: 0, bytes: new Uint8Array(8) });
    take({ type: "weights", offset: -4, bytes: new Uint8Array(4) });
    expect(Atomics.load(flow, 0)).toBe(12n);
  });

  it("cleans up via end() on stop() when idle or when start() fails during stop", async () => {
    const { start, stop } = await loadStartModule();
    stop();
    expect(mockState.stopAskedCalls).toBe(1);
    expect(mockState.endCalls).toBe(1);

    // Error during start() after stop() was requested calls end() instead of unusable()
    mockState.stopping = false;
    mockState.endCalls = 0;
    mockState.unusableCalls = [];
    mockState.prepareError = new Error("aborted during prepare");
    const memory = new WebAssembly.Memory({ initial: 1 });
    mockState.stopping = true;
    await start(memory, makeStartedPlan());
    expect(mockState.unusableCalls).toEqual([]);
    expect(mockState.endCalls).toBeGreaterThanOrEqual(1);
  });
});
