import { describe, expect, it, vi } from "vitest";
import {
  createGpuRecovery,
  GPU_RECOVERY_MAX_RETRIES,
  GPU_RECOVERY_MAX_RETRIES_LIMIT,
} from "../../src/runtime/forward/gpu-recovery.ts";

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void; reject: (err: Error) => void } {
  let resolveFn: (value: T) => void = () => undefined;
  let rejectFn: (err: Error) => void = () => undefined;
  const promise = new Promise<T>((resolve, reject) => {
    resolveFn = resolve;
    rejectFn = reject;
  });
  return { promise, resolve: resolveFn, reject: rejectFn };
}

describe("runtime/forward/gpu-recovery (T1718)", () => {
  it("recovers on first attempt, tracks attempts/isRecovering, and allows subsequent recovery within budget", async () => {
    const onFallback = vi.fn();
    const seen: Array<[number, string]> = [];
    const controller = createGpuRecovery({
      rebuild: async (attempt, reason) => {
        seen.push([attempt, reason]);
        return true;
      },
      onFallback,
    });

    expect(controller.attempts()).toBe(0);
    expect(controller.isRecovering()).toBe(false);

    const first = await controller.handleDeviceLost("adapter reset");
    expect(first).toEqual({ recovered: true, attempt: 1 });
    expect(controller.attempts()).toBe(1);
    expect(controller.isRecovering()).toBe(false);

    const second = await controller.handleDeviceLost("second reset");
    expect(second).toEqual({ recovered: true, attempt: 2 });
    expect(controller.attempts()).toBe(2);
    expect(onFallback).not.toHaveBeenCalled();

    // Budget exhausted: third loss immediately falls back to CPU.
    const third = await controller.handleDeviceLost("third reset");
    expect(third).toEqual({
      recovered: false,
      attempts: GPU_RECOVERY_MAX_RETRIES,
      reason: "third reset",
      fallback: "cpu",
    });
    expect(onFallback).toHaveBeenCalledTimes(1);
    expect(onFallback).toHaveBeenCalledWith("third reset", GPU_RECOVERY_MAX_RETRIES);
    expect(seen).toEqual([
      [1, "adapter reset"],
      [2, "second reset"],
    ]);
  });

  it("coalesces concurrent device.lost events into a single in-flight recovery", async () => {
    const gate = deferred<boolean>();
    let rebuildCalls = 0;
    const onFallback = vi.fn();
    const controller = createGpuRecovery({
      maxRetries: 2,
      rebuild: async () => {
        rebuildCalls += 1;
        return gate.promise;
      },
      onFallback,
    });

    const p1 = controller.handleDeviceLost("loss-1");
    expect(controller.isRecovering()).toBe(true);
    const p2 = controller.handleDeviceLost("loss-2");
    expect(p1).toBe(p2);

    gate.resolve(true);
    const [r1, r2] = await Promise.all([p1, p2]);
    expect(r1).toEqual({ recovered: true, attempt: 1 });
    expect(r2).toEqual(r1);
    expect(rebuildCalls).toBe(1);
    expect(controller.isRecovering()).toBe(false);
    expect(onFallback).not.toHaveBeenCalled();
  });

  it("retries after thrown errors and false returns, then falls back once", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const onFallback = vi.fn();
    let calls = 0;
    const controller = createGpuRecovery({
      maxRetries: 3,
      rebuild: async (attempt) => {
        calls += 1;
        if (attempt === 1) throw new Error("transient adapter error");
        return false;
      },
      onFallback,
    });

    const outcome = await controller.handleDeviceLost("oom");
    expect(outcome).toEqual({ recovered: false, attempts: 3, reason: "oom", fallback: "cpu" });
    expect(calls).toBe(3);
    expect(onFallback).toHaveBeenCalledTimes(1);
    expect(warnSpy).toHaveBeenCalledTimes(1);

    // Further calls stay in CPU fallback without calling rebuild or onFallback again.
    const repeat = await controller.handleDeviceLost("oom-again");
    expect(repeat).toEqual({ recovered: false, attempts: 3, reason: "oom-again", fallback: "cpu" });
    expect(calls).toBe(3);
    expect(onFallback).toHaveBeenCalledTimes(1);
    warnSpy.mockRestore();
  });

  it("handles maxRetries=0 by falling back immediately without invoking rebuild", async () => {
    const rebuild = vi.fn(async () => true);
    const onFallback = vi.fn();
    const controller = createGpuRecovery({
      maxRetries: 0,
      rebuild,
      onFallback,
    });

    const outcome = await controller.handleDeviceLost("zero-retry policy");
    expect(outcome).toEqual({
      recovered: false,
      attempts: 0,
      reason: "zero-retry policy",
      fallback: "cpu",
    });
    expect(rebuild).not.toHaveBeenCalled();
    expect(onFallback).toHaveBeenCalledTimes(1);
    expect(onFallback).toHaveBeenCalledWith("zero-retry policy", 0);
  });

  it("normalizes empty or whitespace-only reasons to 'unknown'", async () => {
    const onFallback = vi.fn();
    const controller = createGpuRecovery({
      maxRetries: 0,
      rebuild: async () => false,
      onFallback,
    });

    const outcome = await controller.handleDeviceLost("   \t\n ");
    expect(outcome).toEqual({
      recovered: false,
      attempts: 0,
      reason: "unknown",
      fallback: "cpu",
    });
    expect(onFallback).toHaveBeenCalledWith("unknown", 0);
  });

  it("isolates throwing onFallback handlers and still clears recovering state", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    let fallbackCalls = 0;
    const controller = createGpuRecovery({
      maxRetries: 1,
      rebuild: async () => false,
      onFallback: () => {
        fallbackCalls += 1;
        throw new Error("ui notification failed");
      },
    });

    const outcome = await controller.handleDeviceLost("driver crash");
    expect(outcome).toEqual({
      recovered: false,
      attempts: 1,
      reason: "driver crash",
      fallback: "cpu",
    });
    expect(controller.isRecovering()).toBe(false);
    expect(fallbackCalls).toBe(1);
    expect(warnSpy).toHaveBeenCalled();

    // Idempotent even after a throwing onFallback.
    await controller.handleDeviceLost("driver crash 2");
    expect(fallbackCalls).toBe(1);
    warnSpy.mockRestore();
  });

  it("isolates stale in-flight recovery when reset() is called mid-flight", async () => {
    const firstGate = deferred<boolean>();
    const secondGate = deferred<boolean>();
    let callIndex = 0;
    const onFallback = vi.fn();
    const controller = createGpuRecovery({
      maxRetries: 1,
      rebuild: async () => {
        callIndex += 1;
        return callIndex === 1 ? firstGate.promise : secondGate.promise;
      },
      onFallback,
    });

    // Start first recovery, then reset mid-flight (e.g., fresh model load).
    const stalePromise = controller.handleDeviceLost("stale-loss");
    expect(controller.isRecovering()).toBe(true);

    controller.reset();
    expect(controller.attempts()).toBe(0);
    expect(controller.isRecovering()).toBe(false);

    // Start a fresh recovery in the new generation.
    const freshPromise = controller.handleDeviceLost("fresh-loss");
    expect(controller.isRecovering()).toBe(true);

    // Resolving the stale attempt as failed must NOT fire onFallback or clear fresh inFlight.
    firstGate.resolve(false);
    const staleResult = await stalePromise;
    expect(staleResult).toEqual({
      recovered: false,
      attempts: 0,
      reason: "stale-loss",
      fallback: "cpu",
    });
    expect(onFallback).not.toHaveBeenCalled();
    expect(controller.isRecovering()).toBe(true);
    expect(controller.attempts()).toBe(1);

    // Fresh recovery completes cleanly.
    secondGate.resolve(true);
    const freshResult = await freshPromise;
    expect(freshResult).toEqual({ recovered: true, attempt: 1 });
    expect(controller.isRecovering()).toBe(false);
    expect(onFallback).not.toHaveBeenCalled();
  });

  it("validates maxRetries bounds on creation", () => {
    const okRebuild = async (): Promise<boolean> => true;
    const okFallback = (): void => undefined;

    // Exact upper limit succeeds.
    const maxController = createGpuRecovery({
      maxRetries: GPU_RECOVERY_MAX_RETRIES_LIMIT,
      rebuild: okRebuild,
      onFallback: okFallback,
    });
    expect(maxController.attempts()).toBe(0);

    for (const bad of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, GPU_RECOVERY_MAX_RETRIES_LIMIT + 1]) {
      expect(() =>
        createGpuRecovery({
          maxRetries: bad,
          rebuild: okRebuild,
          onFallback: okFallback,
        }),
      ).toThrow("Invalid GPU recovery maxRetries");
    }
  });
});
