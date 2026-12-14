// tests/unit/runtime-gpu.test.ts (T1769): Unit & contract tests for src/runtime/gpu.ts.
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Opened, Started, ToGpu } from "../../src/runtime/contracts/gpu/protocol.ts";
import type { GpuHandlers } from "../../src/runtime/gpu/dispatcher.ts";

async function loadGpuModule() {
  vi.stubGlobal("onmessage", null);
  vi.resetModules();
  return import("../../src/runtime/gpu/dispatcher.ts");
}

function makeOpenedPlan(): Opened {
  return {
    layers: 1,
    matrices: {},
    tables: {
      classifier: { rows: 16, n: 8, packing: "int8", at: [0, 0] },
      embedding: null,
    },
    force: {},
    remembered: undefined,
  };
}

function makeStartedPlan(): Started {
  return {
    convolution: null,
    linear: null,
    dim: 8,
    hidden: 16,
    layers: 1,
    heads: 2,
    kvHeads: 2,
    headSize: 4,
    turned: 4,
    seqLen: 16,
    kvStart: 4,
    eps: 1e-5,
    layerNorm: false,
    parallel: false,
    activation: "silu",
    windows: [0],
    local: [],
    localCos: 0,
    localSin: 0,
    kinds: ["attention"],
    places: [0],
    rotated: null,
    shapes: [{ head: 4, kvHeads: 2, wide: false, stack: 0, kept: 0, reads: 0, double: false, turned: 4 }],
    blockLayers: 1,
    valueNorm: false,
    perLayer: null,
    batch: 8,
    matrices: {},
    codebooks: 0,
    vectors: {
      attention: { at: 0, size: 8 },
      ffn: { at: 32, size: 8 },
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
  };
}

function makeTokensMessage(serial = 2): Extract<ToGpu, { type: "tokens" }> {
  return {
    type: "tokens",
    serial,
    count: 1,
    pos: 0,
    from: 0,
    token: 1,
    history: [],
    length: 0,
    written: 0,
    cache: null,
    settings: { temperature: 0, topp: 1, penalty: 1, topK: 0, minP: 0, presence: 0, stops: [] },
    randoms: [0.5],
  };
}

function createSpyHandlers(overrides: Partial<GpuHandlers> = {}) {
  const calls: Array<{ name: string; args: unknown[] }> = [];
  const handlers: GpuHandlers = {
    open(plan, flow) {
      calls.push({ name: "open", args: [plan, flow] });
    },
    take(data) {
      calls.push({ name: "take", args: [data] });
    },
    start(memory, plan) {
      calls.push({ name: "start", args: [memory, plan] });
    },
    prompt(data) {
      calls.push({ name: "prompt", args: [data] });
    },
    generate(data) {
      calls.push({ name: "generate", args: [data] });
    },
    keysOf(data) {
      calls.push({ name: "keysOf", args: [data] });
    },
    stop() {
      calls.push({ name: "stop", args: [] });
    },
    ...overrides,
  };
  return { handlers, calls };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("runtime/gpu createGpuDispatcher routing and lifecycle", () => {
  it("routes all seven ToGpu message types to their exact handlers", async () => {
    const { createGpuDispatcher } = await loadGpuModule();
    const { handlers, calls } = createSpyHandlers();
    const errors: string[] = [];
    const dispatch = createGpuDispatcher(handlers, (reason) => errors.push(reason));

    const openPlan = makeOpenedPlan();
    const flow = new SharedArrayBuffer(16);
    const weightsMsg: Extract<ToGpu, { type: "weights" }> = {
      type: "weights",
      offset: 64,
      bytes: new Uint8Array([1, 2, 3, 4]),
    };
    const memory = new WebAssembly.Memory({ initial: 1 });
    const startPlan = makeStartedPlan();
    const promptMsg: Extract<ToGpu, { type: "prompt" }> = { type: "prompt", serial: 1, count: 4, pos: 0 };
    const tokensMsg = makeTokensMessage(2);
    const keysMsg: Extract<ToGpu, { type: "keys" }> = { type: "keys", serial: 3, count: 4, pos: 0 };

    expect(dispatch({ type: "open", plan: openPlan, flow })).toBe(true);
    expect(dispatch(weightsMsg)).toBe(true);
    expect(dispatch({ type: "start", memory, plan: startPlan })).toBe(true);
    expect(dispatch(promptMsg)).toBe(true);
    expect(dispatch(tokensMsg)).toBe(true);
    expect(dispatch(keysMsg)).toBe(true);
    expect(dispatch({ type: "stop" })).toBe(true);

    expect(errors).toEqual([]);
    expect(calls.map((c) => c.name)).toEqual(["open", "take", "start", "prompt", "generate", "keysOf", "stop"]);
    expect(calls[0].args).toEqual([openPlan, flow]);
    expect(calls[1].args).toEqual([weightsMsg]);
    expect(calls[2].args).toEqual([memory, startPlan]);
    expect(calls[3].args).toEqual([promptMsg]);
    expect(calls[4].args).toEqual([tokensMsg]);
    expect(calls[5].args).toEqual([keysMsg]);
  });

  it("ignores duplicate stop and all subsequent messages after stop without double cleanup", async () => {
    const { createGpuDispatcher } = await loadGpuModule();
    const { handlers, calls } = createSpyHandlers();
    const errors: string[] = [];
    const dispatch = createGpuDispatcher(handlers, (reason) => errors.push(reason));

    expect(dispatch({ type: "stop" })).toBe(true);
    expect(dispatch({ type: "stop" })).toBe(false);
    expect(dispatch({ type: "prompt", serial: 1, count: 1, pos: 0 })).toBe(false);
    expect(dispatch({ type: "keys", serial: 2, count: 1, pos: 0 })).toBe(false);
    expect(dispatch(makeTokensMessage(3))).toBe(false);
    expect(dispatch(null)).toBe(false);

    expect(calls.map((c) => c.name)).toEqual(["stop"]);
    expect(errors).toEqual([]);
  });
});

describe("runtime/gpu boundary validation and error propagation", () => {
  it("rejects null, undefined, and invalid numeric payloads cleanly", async () => {
    const { createGpuDispatcher } = await loadGpuModule();
    const { handlers, calls } = createSpyHandlers();
    const errors: string[] = [];
    const dispatch = createGpuDispatcher(handlers, (reason) => errors.push(reason));

    expect(dispatch(null)).toBe(false);
    expect(dispatch(undefined)).toBe(false);
    expect(dispatch({ type: "weights", offset: -1, bytes: new Uint8Array(4) })).toBe(false);
    expect(dispatch({ type: "weights", offset: 1.5, bytes: new Uint8Array(4) })).toBe(false);
    expect(dispatch({ type: "prompt", serial: -1, count: 1, pos: 0 })).toBe(false);
    expect(dispatch(makeTokensMessage(Number.NaN))).toBe(false);
    expect(dispatch({ type: "keys", serial: -5, count: 1, pos: 0 })).toBe(false);

    expect(calls).toHaveLength(0);
    expect(errors).toEqual([
      "Malformed GPU worker message",
      "Malformed GPU worker message",
      "Invalid GPU 'weights' message payload",
      "Invalid GPU 'weights' message payload",
      "Invalid GPU 'prompt' message payload",
      "Invalid GPU 'tokens' message payload",
      "Invalid GPU 'keys' message payload",
    ]);
  });

  it("catches synchronous handler throws and asynchronous rejections and reports them safely", async () => {
    const { createGpuDispatcher } = await loadGpuModule();
    const errors: string[] = [];
    const { handlers } = createSpyHandlers({
      prompt() {
        throw new Error("device lost during prompt");
      },
      keysOf() {
        throw new Error("");
      },
      start() {
        return Promise.reject(new Error("async shader compile failure"));
      },
      stop() {
        throw new Error("cleanup error");
      },
    });
    const dispatch = createGpuDispatcher(handlers, (reason) => errors.push(reason));

    expect(dispatch({ type: "prompt", serial: 1, count: 2, pos: 0 })).toBe(false);
    expect(dispatch({ type: "keys", serial: 2, count: 2, pos: 0 })).toBe(false);
    expect(dispatch({ type: "start", memory: new WebAssembly.Memory({ initial: 1 }), plan: makeStartedPlan() })).toBe(true);
    await Promise.resolve();
    await Promise.resolve();

    // Stop still latches stopped=true even if stop() throws
    expect(dispatch({ type: "stop" })).toBe(false);
    expect(dispatch({ type: "stop" })).toBe(false);

    expect(errors).toEqual([
      "device lost during prompt",
      "GPU worker dispatch error",
      "async shader compile failure",
      "cleanup error",
    ]);
  });

  it("reports failures through postMessage by default and survives missing or throwing postMessage", async () => {
    const { createGpuDispatcher } = await loadGpuModule();
    const posted: unknown[] = [];
    vi.stubGlobal("postMessage", (msg: unknown) => posted.push(msg));
    const { handlers } = createSpyHandlers();
    const dispatch = createGpuDispatcher(handlers);

    expect(dispatch(null)).toBe(false);
    expect(posted).toEqual([{ type: "failed", reason: "Malformed GPU worker message" }]);

    // Missing postMessage does not throw
    vi.stubGlobal("postMessage", undefined);
    expect(dispatch(null)).toBe(false);

    // Throwing postMessage does not throw
    vi.stubGlobal("postMessage", () => {
      throw new Error("channel closed");
    });
    expect(dispatch(null)).toBe(false);
  });

  it("attaches top-level onmessage on import and safely handles malformed events", async () => {
    const posted: unknown[] = [];
    vi.stubGlobal("postMessage", (msg: unknown) => posted.push(msg));
    let installed: ((event: MessageEvent<ToGpu>) => void) | null = null;
    vi.stubGlobal("onmessage", null);

    vi.resetModules();
    await import("../../src/runtime/gpu.ts");
    const maybeHandler: unknown = Reflect.get(globalThis, "onmessage");
    expect(typeof maybeHandler).toBe("function");
    if (typeof maybeHandler === "function") {
      installed = (event) => {
        Reflect.apply(maybeHandler, globalThis, [event]);
      };
    }
    expect(installed).not.toBeNull();
    if (installed) {
      installed(new MessageEvent("message", { data: null }));
    }
    expect(posted).toEqual([{ type: "failed", reason: "Malformed GPU worker message" }]);
  });
});
