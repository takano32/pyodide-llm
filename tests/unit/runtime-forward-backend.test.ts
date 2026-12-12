// tests/unit/runtime-forward-backend.test.ts (T1705):
// Unit and contract tests for src/runtime/forward/backend.ts (toIds, firstTimer, cpuBackend, gpuBackend).
import { describe, expect, it, vi } from "vitest";
import type { CachePlace } from "../../src/runtime/contracts/gpu/protocol.ts";
import {
  type Bound,
  type CacheView,
  type CpuBackendArgs,
  cpuBackend,
  firstTimer,
  type GpuSideAdapter,
  gpuBackend,
  type Ids,
  type StepTimer,
  toIds,
} from "../../src/runtime/forward/backend.ts";
import { BATCH } from "../../src/runtime/jobs.ts";

function makeBound(length: number, hooks?: {
  onCopy?: () => void;
  onRelease?: () => void;
  onDestroy?: () => void;
}): Bound {
  const arr: Bound = new Float32Array(length);
  if (hooks?.onCopy) {
    const onCopy = hooks.onCopy;
    arr.copy = () => {
      onCopy();
      return makeBound(length, {
        onRelease: hooks.onRelease,
        onDestroy: hooks.onDestroy,
      });
    };
  }
  if (hooks?.onRelease) {
    const onRelease = hooks.onRelease;
    arr.getBuffer = (_type: string) => ({
      data: arr,
      release: onRelease,
    });
  }
  if (hooks?.onDestroy) {
    arr.destroy = hooks.onDestroy;
  }
  return arr;
}

function makeCpuHarness(overrides?: Partial<CpuBackendArgs>) {
  const runs: Array<{ tokens: number[]; pos0: number; needLogits: boolean }> = [];
  const kvCalls: Array<{ from: number; count: number }> = [];
  let stopCount = 0;
  let now = 100;
  const logitsData = new Float32Array([1.5, -2.5, 3.0, 0.25]);
  const kvView: CacheView = {
    keys: new Float32Array([1, 2]),
    values: new Float32Array([3, 4]),
  };
  const samplePlaces: CachePlace[] = [];

  const args: CpuBackendArgs = {
    run(tokens, pos0, needLogits) {
      runs.push({ tokens, pos0, needLogits });
    },
    logits() {
      return logitsData;
    },
    keysAndValues(from, count) {
      kvCalls.push({ from, count });
      return kvView;
    },
    places() {
      return samplePlaces;
    },
    stopThreads() {
      stopCount += 1;
    },
    clock() {
      now += 5;
      return now;
    },
    ...overrides,
  };

  return {
    backend: cpuBackend(args),
    runs,
    kvCalls,
    logitsData,
    kvView,
    samplePlaces,
    getStopCount: () => stopCount,
  };
}

describe("toIds", () => {
  it("normalizes arrays, generic iterables, and PyProxy toJs() objects", () => {
    expect(toIds([0, 1, 42])).toEqual([0, 1, 42]);
    expect(toIds(new Set([3, 7]))).toEqual([3, 7]);
    expect(toIds([])).toEqual([]);

    const proxy: Ids = {
      *[Symbol.iterator]() {
        yield 999;
      },
      toJs() {
        return [5, 6];
      },
    };
    expect(toIds(proxy)).toEqual([5, 6]);
  });

  it("rejects negative, fractional, NaN, and infinite token IDs", () => {
    for (const bad of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => toIds([0, bad])).toThrow(Error);
    }
  });
});

describe("firstTimer", () => {
  it("picks the first accepting timer and clamps non-finite/negative durations", () => {
    const t1Ended = vi.fn();
    const t2Began = vi.fn(() => true);
    const t2Ended = vi.fn();

    const t1: StepTimer = { began: (need) => need, ended: t1Ended };
    const t2: StepTimer = { began: t2Began, ended: t2Ended };
    const combined = firstTimer(t1, t2);

    // First timer accepts when needLogits = true
    expect(combined.began(true)).toBe(true);
    expect(t2Began).not.toHaveBeenCalled();
    combined.ended(12.5);
    expect(t1Ended).toHaveBeenCalledWith(12.5);
    // Second ended() is a safe no-op
    combined.ended(99);
    expect(t1Ended).toHaveBeenCalledTimes(1);

    // Second timer accepts when needLogits = false
    expect(combined.began(false)).toBe(true);
    combined.ended(-3);
    expect(t2Ended).toHaveBeenCalledWith(0);

    expect(combined.began(false)).toBe(true);
    combined.ended(Number.NaN);
    expect(t2Ended).toHaveBeenLastCalledWith(0);
  });

  it("returns false and ignores ended() when no timer accepts", () => {
    const ended = vi.fn();
    const combined = firstTimer({ began: () => false, ended });
    expect(combined.began(true)).toBe(false);
    combined.ended(10);
    expect(ended).not.toHaveBeenCalled();
  });
});

describe("cpuBackend", () => {
  it("runs forward steps, copies logits into bound array, and skips copy when unbound or needLogits=false", () => {
    const h = makeCpuHarness();
    expect(h.backend.kind).toBe("cpu");

    // Unbound returns undefined
    expect(h.backend.forward(7, 0, true)).toBeUndefined();
    expect(h.runs).toEqual([{ tokens: [7], pos0: 0, needLogits: true }]);

    // Bind plain Float32Array
    const target = makeBound(4);
    h.backend.bind(target);
    expect(h.backend.forward(8, 1, true)).toBe(0);
    expect(Array.from(target)).toEqual([1.5, -2.5, 3.0, 0.25]);

    // needLogits=false returns undefined
    expect(h.backend.forward(9, 2, false)).toBeUndefined();
  });

  it("chunks forwardMany into BATCH slices and treats empty token lists as no-op", () => {
    const h = makeCpuHarness();
    h.backend.forwardMany([], 0);
    expect(h.runs).toHaveLength(0);

    const total = BATCH * 2 + 3;
    const ids = Array.from({ length: total }, (_, i) => i);
    h.backend.forwardMany(ids, 10);
    expect(h.runs).toHaveLength(3);
    expect(h.runs[0]).toEqual({ tokens: ids.slice(0, BATCH), pos0: 10, needLogits: false });
    expect(h.runs[1]).toEqual({ tokens: ids.slice(BATCH, BATCH * 2), pos0: 10 + BATCH, needLogits: false });
    expect(h.runs[2]).toEqual({ tokens: ids.slice(BATCH * 2), pos0: 10 + BATCH * 2, needLogits: false });
  });

  it("manages PyProxy copy/getBuffer/release/destroy lifecycle across re-bind and errors", async () => {
    let copies = 0;
    let releases = 0;
    let destroys = 0;

    const h = makeCpuHarness();
    const first = makeBound(4, {
      onCopy: () => {
        copies += 1;
      },
      onRelease: () => {
        releases += 1;
      },
      onDestroy: () => {
        destroys += 1;
      },
    });
    h.backend.bind(first);
    expect(copies).toBe(1);
    expect(destroys).toBe(0);

    h.backend.forward(1, 0, true);
    expect(releases).toBe(1);

    // Re-binding destroys previous proxy copy
    const second = makeBound(4, {
      onCopy: () => {
        copies += 1;
      },
      onRelease: () => {
        releases += 1;
      },
      onDestroy: () => {
        destroys += 1;
      },
    });
    h.backend.bind(second);
    expect(copies).toBe(2);
    expect(destroys).toBe(1);

    // Release destroys current bound and stops threads idempotently
    expect(await h.backend.release()).toBe(true);
    expect(destroys).toBe(2);
    expect(h.getStopCount()).toBe(1);

    expect(await h.backend.release()).toBe(true);
    expect(destroys).toBe(2);
    expect(h.getStopCount()).toBe(1);
  });

  it("releases buffer view in finally when logits exceed bound buffer length", () => {
    let viewReleased = 0;
    const h = makeCpuHarness();
    const tooSmall = makeBound(2, {
      onRelease: () => {
        viewReleased += 1;
      },
    });
    h.backend.bind(tooSmall);
    expect(() => h.backend.forward(0, 0, true)).toThrow(Error);
    expect(viewReleased).toBe(1);
  });

  it("still stops threads if bound.destroy() throws during release()", async () => {
    const h = makeCpuHarness();
    const faulty = makeBound(4, {
      onDestroy: () => {
        throw new Error("destroy boom");
      },
    });
    h.backend.bind(faulty);
    expect(() => h.backend.release()).toThrow("destroy boom");
    expect(h.getStopCount()).toBe(1);
  });

  it("records clamped timer elapsed time and skips ended() if run() throws", () => {
    const recorded: number[] = [];
    const timer: StepTimer = {
      began: () => true,
      ended: (ms) => {
        recorded.push(ms);
      },
    };
    const clocks = [20, 15]; // backwards clock -> clamp to 0
    let idx = 0;
    const h = makeCpuHarness({
      timer,
      clock: () => clocks[idx++] ?? 0,
    });
    h.backend.forward(1, 0, false);
    expect(recorded).toEqual([0]);

    const failing = makeCpuHarness({
      timer,
      run() {
        throw new Error("wasm trap");
      },
    });
    expect(() => failing.backend.forward(1, 0, false)).toThrow("wasm trap");
    expect(recorded).toEqual([0]);
  });

  it("enforces bounds and rejects use-after-release", async () => {
    const h = makeCpuHarness();
    expect(() => h.backend.forward(-1, 0)).toThrow(Error);
    expect(() => h.backend.forward(0, -1)).toThrow(Error);
    expect(() => h.backend.forward(Number.NaN, 0)).toThrow(Error);
    expect(() => h.backend.forwardMany([0], -2)).toThrow(Error);
    expect(() => h.backend.keysAndValues(-1, 1)).toThrow(Error);
    expect(() => h.backend.keysAndValues(0, -1)).toThrow(Error);
    expect(h.backend.keysAndValues(0, 0)).toBe(h.kvView);

    await h.backend.release();
    expect(() => h.backend.bind(makeBound(4))).toThrow("after release");
    expect(() => h.backend.forward(0, 0)).toThrow("after release");
    expect(() => h.backend.forwardMany([0], 0)).toThrow("after release");
    expect(() => h.backend.keysAndValues(0, 1)).toThrow("after release");
  });
});

describe("gpuBackend", () => {
  function makeGpuSetup(direct: boolean, gpuOverrides?: Partial<GpuSideAdapter>) {
    const cpuHarness = makeCpuHarness();
    const gpuPrompts: Array<{ list: number[]; pos: number }> = [];
    const gpuKv: CacheView = {
      keys: new Float32Array([9, 8]),
      values: new Float32Array([7, 6]),
    };
    let gpuReleaseCount = 0;

    const gpu: GpuSideAdapter = {
      prompt(list, pos) {
        gpuPrompts.push({ list, pos });
      },
      tokenBlock() {
        return 42;
      },
      keysAndValues() {
        return gpuKv;
      },
      async release() {
        gpuReleaseCount += 1;
        return true;
      },
      ...gpuOverrides,
    };

    return {
      backend: gpuBackend({ cpu: cpuHarness.backend, gpu, direct }),
      cpuHarness,
      gpuPrompts,
      gpuKv,
      getGpuReleaseCount: () => gpuReleaseCount,
    };
  }

  it("delegates forward, forwardMany, places, and routes keysAndValues by direct flag", () => {
    const directSetup = makeGpuSetup(true);
    expect(directSetup.backend.kind).toBe("gpu");
    expect(directSetup.backend.places()).toBe(directSetup.cpuHarness.samplePlaces);

    // Unbound forward returns undefined
    expect(directSetup.backend.forward(1, 0, true)).toBeUndefined();

    // Bound forward returns gpu.tokenBlock()
    directSetup.backend.bind(makeBound(4));
    expect(directSetup.backend.forward(1, 0, true)).toBe(42);
    expect(directSetup.backend.forward(1, 1, false)).toBeUndefined();

    // forwardMany skips empty lists and forwards non-empty
    directSetup.backend.forwardMany([], 0);
    expect(directSetup.gpuPrompts).toHaveLength(0);
    directSetup.backend.forwardMany([3, 4], 5);
    expect(directSetup.gpuPrompts).toEqual([{ list: [3, 4], pos: 5 }]);

    // direct=true uses gpu.keysAndValues
    expect(directSetup.backend.keysAndValues(0, 2)).toBe(directSetup.gpuKv);

    // direct=false uses cpu.keysAndValues
    const indirectSetup = makeGpuSetup(false);
    expect(indirectSetup.backend.keysAndValues(0, 2)).toBe(indirectSetup.cpuHarness.kvView);
  });

  it("guarantees gpu.release() runs even if cpu.release() fails, and rejects use-after-release", async () => {
    const failingCpu = makeCpuHarness();
    const faultyBound = makeBound(4, {
      onDestroy: () => {
        throw new Error("cpu destroy failed");
      },
    });
    failingCpu.backend.bind(faultyBound);

    let gpuReleased = 0;
    const gpu: GpuSideAdapter = {
      prompt() {},
      tokenBlock: () => 1,
      keysAndValues: () => ({ keys: new Float32Array(0), values: new Float32Array(0) }),
      async release() {
        gpuReleased += 1;
        return true;
      },
    };
    const backend = gpuBackend({ cpu: failingCpu.backend, gpu, direct: true });

    await expect(backend.release()).rejects.toThrow("cpu destroy failed");
    expect(gpuReleased).toBe(1);
    expect(failingCpu.getStopCount()).toBe(1);

    // Subsequent release is idempotent and use-after-release throws
    expect(await backend.release()).toBe(true);
    expect(gpuReleased).toBe(1);
    expect(() => backend.forward(0, 0)).toThrow("after release");
    expect(() => backend.forwardMany([1], 0)).toThrow("after release");
    expect(() => backend.keysAndValues(0, 1)).toThrow("after release");
    expect(() => backend.bind(makeBound(4))).toThrow("after release");
  });
});
