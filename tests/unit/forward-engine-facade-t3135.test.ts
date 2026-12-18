import { describe, expect, it, vi } from "vitest";
import type { Bound, CacheView, ForwardBackend } from "../../src/runtime/forward/backend.ts";
import { createEngineFacade } from "../../src/runtime/forward/engine-facade.ts";
import type { EngineFacadeDeps } from "../../src/runtime/forward/engine-facade.ts";
import type { Chosen, GpuSideController, Side } from "../../src/runtime/forward/gpusidehelpers.ts";
import type { Short, Threads } from "../../src/runtime/forward/threads.ts";
import { BATCH } from "../../src/runtime/jobs.ts";

interface MockContext {
  deps: EngineFacadeDeps;
  state: {
    searching: boolean;
    count: number;
    lost: boolean;
    short: Short | null;
    chosen: Chosen | null;
    status: string | undefined;
    ready: Chosen | null | undefined;
    whyNot: string | null;
    stepsWhyNot: string | null | undefined;
    promptTokens: number;
    sampled: number;
    lastSide: Side | undefined;
  };
  spies: {
    use: ReturnType<typeof vi.fn<Threads["use"]>>;
    find: ReturnType<typeof vi.fn<Threads["find"]>>;
    stop: ReturnType<typeof vi.fn<Threads["stop"]>>;
    threadsGenBegan: ReturnType<typeof vi.fn<Threads["generationBegan"]>>;
    gpuGenBegan: ReturnType<typeof vi.fn<GpuSideController["generationBegan"]>>;
    put: ReturnType<typeof vi.fn<GpuSideController["put"]>>;
    generateMany: ReturnType<typeof vi.fn<GpuSideController["generateMany"]>>;
    promptBlock: ReturnType<typeof vi.fn<GpuSideController["promptBlock"]>>;
    tokenBlock: ReturnType<typeof vi.fn<GpuSideController["tokenBlock"]>>;
    activeBind: ReturnType<typeof vi.fn<ForwardBackend["bind"]>>;
    activeForward: ReturnType<typeof vi.fn<ForwardBackend["forward"]>>;
    activeForwardMany: ReturnType<typeof vi.fn<ForwardBackend["forwardMany"]>>;
    activeRelease: ReturnType<typeof vi.fn<ForwardBackend["release"]>>;
    activeKV: ReturnType<typeof vi.fn<ForwardBackend["keysAndValues"]>>;
    run: ReturnType<typeof vi.fn<EngineFacadeDeps["run"]>>;
    through: ReturnType<typeof vi.fn<EngineFacadeDeps["through"]>>;
  };
  logits: Float32Array;
}

function makeDeps(overrides?: Partial<Pick<EngineFacadeDeps, "dim" | "vocab" | "direct" | "backend" | "gpuIds" | "pairs">>): MockContext {
  const dim = overrides?.dim ?? 4;
  const vocab = overrides?.vocab ?? 3;
  const logits = new Float32Array(vocab);

  const state: MockContext["state"] = {
    searching: false,
    count: 2,
    lost: false,
    short: null,
    chosen: { matrices: "tiled-int8", attention: "flash-v1", key: "dev-key", remembered: false, seconds: 0.4 },
    status: "gpu ready",
    ready: { matrices: "tiled-int8", attention: "flash-v1", key: "dev-key", remembered: false, seconds: 0.4 },
    whyNot: null,
    stepsWhyNot: null,
    promptTokens: 128,
    sampled: 17,
    lastSide: undefined,
  };

  const use = vi.fn<Threads["use"]>(async (n: number) => {
    state.count = n;
    return n;
  });
  const find = vi.fn<Threads["find"]>(async () => state.count);
  const stop = vi.fn<Threads["stop"]>(() => {});
  const threadsGenBegan = vi.fn<Threads["generationBegan"]>(() => {});
  const threads: Threads = {
    phase: () => {},
    searchLog: () => [],
    use,
    find,
    generationBegan: threadsGenBegan,
    tokenBegan: () => false,
    tokenEnded: () => {},
    stop,
    get count() {
      return state.count;
    },
    get lost() {
      return state.lost;
    },
    get searching() {
      return state.searching;
    },
    get short() {
      return state.short;
    },
  };

  const gpuGenBegan = vi.fn<GpuSideController["generationBegan"]>(() => {});
  const put = vi.fn<GpuSideController["put"]>((side: Side) => {
    state.lastSide = side;
  });
  const generateMany = vi.fn<GpuSideController["generateMany"]>(() => [7, 8]);
  const promptBlock = vi.fn<GpuSideController["promptBlock"]>(() => 32);
  const tokenBlock = vi.fn<GpuSideController["tokenBlock"]>(() => 8);
  const notePromise = Promise.resolve("gpu note");

  const onGpu: GpuSideController = {
    generationBegan: gpuGenBegan,
    prompt: () => {},
    cpuWrote: () => {},
    cpuStepBegan: () => false,
    cpuStepEnded: () => {},
    generateMany,
    put,
    notHere: () => new Error("GPU-only model cannot run CPU forwardEmbeddings"),
    release: async () => true,
    gettingReady: () => false,
    promptBlock,
    tokenBlock,
    keysAndValues: () => ({ keys: new Float32Array(0), values: new Float32Array(0) }),
    note: notePromise,
    get status() {
      return state.status;
    },
    get chosen() {
      return state.chosen;
    },
    get ready() {
      return state.ready;
    },
    get whyNot() {
      return state.whyNot;
    },
    get stepsWhyNot() {
      return state.stepsWhyNot;
    },
    get promptTokens() {
      return state.promptTokens;
    },
    get sampled() {
      return state.sampled;
    },
  };

  const activeBind = vi.fn<ForwardBackend["bind"]>(() => {});
  const activeForward = vi.fn<ForwardBackend["forward"]>((token: number, pos: number) => {
    for (let i = 0; i < vocab; i++) {
      logits[i] = token * 10 + pos + i * 0.1;
    }
    return token;
  });
  const activeForwardMany = vi.fn<ForwardBackend["forwardMany"]>(() => {});
  const activeRelease = vi.fn<ForwardBackend["release"]>(async () => true);
  const kvResult: CacheView = { keys: new Float32Array([1, 2]), values: new Float32Array([3, 4]) };
  const activeKV = vi.fn<ForwardBackend["keysAndValues"]>(() => kvResult);

  const active: ForwardBackend = {
    kind: "cpu",
    bind: activeBind,
    forward: activeForward,
    forwardMany: activeForwardMany,
    release: activeRelease,
    keysAndValues: activeKV,
    places: () => [],
  };

  const run = vi.fn<EngineFacadeDeps["run"]>((tokens: number[], pos: number, _needLogits: boolean, hiddenOut?: Float32Array) => {
    if (!hiddenOut) return;
    for (let i = 0; i < tokens.length; i++) {
      for (let d = 0; d < dim; d++) {
        hiddenOut[i * dim + d] = (tokens[i] ?? 0) * 100 + (pos + i) * 10 + d;
      }
    }
  });
  const through = vi.fn<EngineFacadeDeps["through"]>(() => {});

  const memory = new WebAssembly.Memory({ initial: 1 });
  const inFrame: readonly [string, number][] = [["layer0", 12.5]];

  const deps: EngineFacadeDeps = {
    memory,
    dim,
    vocab,
    direct: overrides?.direct ?? false,
    backend: overrides?.backend ?? "wasm-simd",
    inFrame,
    gpuIds: overrides?.gpuIds ?? 1,
    pairs: overrides?.pairs ?? true,
    threads,
    onGpu,
    active,
    logitsView: () => logits,
    run,
    through,
  };

  return {
    deps,
    state,
    spies: {
      use,
      find,
      stop,
      threadsGenBegan,
      gpuGenBegan,
      put,
      generateMany,
      promptBlock,
      tokenBlock,
      activeBind,
      activeForward,
      activeForwardMany,
      activeRelease,
      activeKV,
      run,
      through,
    },
    logits,
  };
}

describe("T3135.3.3 forward/engine-facade", () => {
  it("exposes metadata, thread getters/methods, GPU status getters/setters, and lifecycle delegations", async () => {
    const ctx = makeDeps({ backend: "wasm-relaxed", gpuIds: 64, pairs: true });
    const facade = createEngineFacade(ctx.deps);

    expect(facade.backend).toBe("wasm-relaxed");
    expect(facade.frame).toEqual([["layer0", 12.5]]);
    expect(facade.pairs).toBe(true);
    expect(facade.memoryBytes()).toBe(65536);
    expect(facade.logits()).toBe(ctx.logits);

    // Thread getters & methods
    expect(facade.threads).toBe(2);
    expect(facade.searching).toBe(false);
    expect(facade.lostThreads).toBe(false);
    expect(facade.threadsShort).toBeNull();
    ctx.state.searching = true;
    ctx.state.lost = true;
    ctx.state.short = "alone";
    expect(facade.searching).toBe(true);
    expect(facade.lostThreads).toBe(true);
    expect(facade.threadsShort).toContain("GPU alone");
    ctx.state.short = "lost";
    expect(facade.threadsShort).toContain("software thread stopped");
    ctx.state.short = "letGo";
    expect(facade.threadsShort).toContain("let go of");

    await expect(facade.setThreads(4)).resolves.toBe(4);
    expect(ctx.spies.use).toHaveBeenCalledWith(4);
    await expect(facade.findThreads()).resolves.toBe(4);
    facade.stopThreads();
    expect(ctx.spies.stop).toHaveBeenCalledTimes(1);
    expect(facade.searchLog()).toEqual([]);

    // newGeneration notifies both threads and GPU side
    facade.newGeneration();
    expect(ctx.spies.threadsGenBegan).toHaveBeenCalledTimes(1);
    expect(ctx.spies.gpuGenBegan).toHaveBeenCalledTimes(1);

    // GPU getters & setter
    expect(facade.promptBlock).toBe(32);
    expect(facade.tokenBlock).toBe(8);
    expect(facade.gpuForm).toBe("tiled-int8");
    expect(facade.gpuAttention).toBe("flash-v1");
    await expect(facade.gpu).resolves.toBe("gpu note");
    expect(facade.gpuStatus).toBe("gpu ready");
    expect(facade.gpuReady).toEqual(ctx.state.ready);
    expect(facade.gpuWhyNot).toBeNull();
    expect(facade.gpuTokens).toBe(128);
    expect(facade.gpuSampled).toBe(17);
    expect(facade.gpuTokensWhyNot).toBeNull();
    expect(facade.gpuTokensPlanned).toBe(true);
    facade.gpuSide = "cpu";
    expect(ctx.spies.put).toHaveBeenCalledWith("cpu");
    expect(ctx.state.lastSide).toBe("cpu");
    expect(facade.generateMany(1, 0, [1], 1, 2, 0, 1, 1, [], [])).toEqual([7, 8]);

    // Active backend delegations
    const bound: Bound = new Float32Array(3);
    facade.bind(bound);
    expect(ctx.spies.activeBind).toHaveBeenCalledWith(bound);
    facade.forwardMany([1, 2], 5);
    expect(ctx.spies.activeForwardMany).toHaveBeenCalledWith([1, 2], 5);
    expect(facade.forward(9, 3, false)).toBe(9);
    expect(ctx.spies.activeForward).toHaveBeenCalledWith(9, 3, false);
    expect(facade.forward(4, 1)).toBe(4);
    expect(ctx.spies.activeForward).toHaveBeenCalledWith(4, 1, true);
    expect(facade.keysAndValues(0, 2).keys).toEqual(new Float32Array([1, 2]));
    await expect(facade.release()).resolves.toBe(true);
    expect(ctx.spies.activeRelease).toHaveBeenCalledTimes(1);

    // gpuIds === 0 => gpuTokensPlanned is false, chosen === null => undefined form/attention
    const ctxNoGpu = makeDeps({ gpuIds: 0 });
    ctxNoGpu.state.chosen = null;
    const facadeNoGpu = createEngineFacade(ctxNoGpu.deps);
    expect(facadeNoGpu.gpuTokensPlanned).toBe(false);
    expect(facadeNoGpu.gpuForm).toBeUndefined();
    expect(facadeNoGpu.gpuAttention).toBeUndefined();
  });

  it("forwardManyLogits computes sequential logits into fresh or caller-supplied buffers", () => {
    const ctx = makeDeps({ vocab: 3 });
    const facade = createEngineFacade(ctx.deps);

    const out = facade.forwardManyLogits([2, 5], 10);
    expect(out.length).toBe(6);
    expect(ctx.spies.activeForward).toHaveBeenNthCalledWith(1, 2, 10, true);
    expect(ctx.spies.activeForward).toHaveBeenNthCalledWith(2, 5, 11, true);
    expect(out[0]).toBeCloseTo(30.0, 5);
    expect(out[1]).toBeCloseTo(30.1, 5);
    expect(out[3]).toBeCloseTo(61.0, 5);

    const reused = new Float32Array(6);
    const pyLike = {
      [Symbol.iterator]: function* () {
        yield 1;
        yield 3;
      },
      toJs: () => [1, 3],
    };
    const same = facade.forwardManyLogits(pyLike, 0, reused);
    expect(same).toBe(reused);
    expect(reused[0]).toBeCloseTo(10.0, 5);
    expect(reused[3]).toBeCloseTo(31.0, 5);
  });

  it("forwardHidden batches tokens by BATCH and fills contiguous hidden slices", () => {
    const dim = 4;
    const ctx = makeDeps({ dim });
    const facade = createEngineFacade(ctx.deps);
    const totalTokens = BATCH + 3;
    const tokens = Array.from({ length: totalTokens }, (_, i) => i + 1);

    const out = facade.forwardHidden(tokens, 2);
    expect(out.length).toBe(totalTokens * dim);
    expect(ctx.spies.run).toHaveBeenCalledTimes(2);
    expect(ctx.spies.run.mock.calls[0]?.[0]).toEqual(tokens.slice(0, BATCH));
    expect(ctx.spies.run.mock.calls[0]?.[1]).toBe(2);
    expect(ctx.spies.run.mock.calls[0]?.[2]).toBe(false);
    expect(ctx.spies.run.mock.calls[1]?.[0]).toEqual(tokens.slice(BATCH));
    expect(ctx.spies.run.mock.calls[1]?.[1]).toBe(2 + BATCH);

    // Spot check first and last token encodings
    expect(out[0]).toBe(1 * 100 + 2 * 10 + 0);
    const lastOffset = (totalTokens - 1) * dim;
    expect(out[lastOffset + 3]).toBe(totalTokens * 100 + (2 + totalTokens - 1) * 10 + 3);

    // Caller-provided buffer is reused
    const provided = new Float32Array(2 * dim);
    const ret = facade.forwardHidden([7, 8], 0, provided);
    expect(ret).toBe(provided);
    expect(provided[0]).toBe(700);
  });

  it("forwardEmbeddings chunks Float32Array, handles PyProxy buffer release on error, and blocks direct mode", () => {
    const dim = 4;
    const ctxDirect = makeDeps({ dim, direct: true });
    const directFacade = createEngineFacade(ctxDirect.deps);
    expect(() => directFacade.forwardEmbeddings(new Float32Array(dim))).toThrow("GPU-only model");

    const ctx = makeDeps({ dim, direct: false });
    const facade = createEngineFacade(ctx.deps);
    const totalTokens = BATCH + 2;
    const flat = new Float32Array(totalTokens * dim);
    for (let i = 0; i < flat.length; i++) flat[i] = i;

    facade.forwardEmbeddings(flat, 5, true);
    expect(ctx.spies.through).toHaveBeenCalledTimes(2);
    expect(ctx.spies.through.mock.calls[0]?.[1]).toBe(5);
    expect(ctx.spies.through.mock.calls[0]?.[2]).toBe(false);
    expect(ctx.spies.through.mock.calls[0]?.[4]?.length).toBe(BATCH * dim);
    expect(ctx.spies.through.mock.calls[1]?.[1]).toBe(5 + BATCH);
    expect(ctx.spies.through.mock.calls[1]?.[2]).toBe(true);
    expect(ctx.spies.through.mock.calls[1]?.[4]?.length).toBe(2 * dim);

    // PyProxy getBuffer("f32") always calls release() even if through() throws
    const release = vi.fn(() => {});
    ctx.spies.through.mockImplementationOnce(() => {
      throw new Error("boom");
    });
    expect(() =>
      facade.forwardEmbeddings(
        {
          getBuffer: () => ({ data: new Float32Array(dim), release }),
        },
        0,
        false,
      ),
    ).toThrow("boom");
    expect(release).toHaveBeenCalledTimes(1);

    // toJs() fallback works when getBuffer is absent
    ctx.spies.through.mockClear();
    facade.forwardEmbeddings({ toJs: () => new Float32Array(2 * dim) }, 1, true);
    expect(ctx.spies.through).toHaveBeenCalledTimes(1);
    expect(ctx.spies.through.mock.calls[0]?.[1]).toBe(1);
    expect(ctx.spies.through.mock.calls[0]?.[2]).toBe(true);
  });
});
