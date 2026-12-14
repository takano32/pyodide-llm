// T1898: Unit tests for safe cancellation of delayed callbacks and pending mapAsync
// promises after WebGPU device.destroy() in src/runtime/gpu.ts.

import { afterEach, describe, expect, it, vi } from "vitest";
import type { GpuHandlers } from "../../src/runtime/gpu/dispatcher.ts";

async function loadGpuModule() {
  vi.stubGlobal("onmessage", null);
  vi.resetModules();
  return import("../../src/runtime/gpu/dispatcher.ts");
}

function deferred<T>() {
  let resolve: (value: T) => void = () => {};
  let reject: (reason?: unknown) => void = () => {};
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("createDestroyCancellationGuard callback suppression (T1898)", () => {
  it("runs guarded callbacks before destroy and suppresses delayed callbacks after markDestroyed()", async () => {
    const { createDestroyCancellationGuard } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const seen: number[] = [];

    const cb = guard.guardCallback((value: number) => {
      seen.push(value);
      return value * 2;
    });

    expect(guard.isDestroyed()).toBe(false);
    expect(cb(3)).toBe(6);

    guard.markDestroyed("teardown");
    expect(guard.isDestroyed()).toBe(true);
    expect(cb(99)).toBeUndefined();
    expect(seen).toEqual([3]);

    // Idempotent second markDestroyed call
    guard.markDestroyed("second");
    expect(guard.isDestroyed()).toBe(true);
    expect(cb(100)).toBeUndefined();
  });

  it("rejects non-function arguments to guardCallback with Error", async () => {
    const { createDestroyCancellationGuard } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const invalid: unknown = null;
    expect(() => {
      if (typeof invalid !== "function") {
        // Call via Reflect.apply to exercise runtime guard without casts
        Reflect.apply(guard.guardCallback, guard, [invalid]);
      }
    }).toThrow(/expected a callback function/);
  });
});

describe("createDestroyCancellationGuard mapAsync cancellation (T1898)", () => {
  it("resolves normally when mapAsync completes before destroy", async () => {
    const { createDestroyCancellationGuard } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const d = deferred<string>();
    const cancelledReasons: string[] = [];

    const guarded = guard.guardMapAsync(d.promise, (r) => cancelledReasons.push(r));
    expect(guard.pendingCount()).toBe(1);

    d.resolve("mapped-range");
    const result = await guarded;
    expect(result).toEqual({ cancelled: false, value: "mapped-range" });
    expect(guard.pendingCount()).toBe(0);
    expect(cancelledReasons).toEqual([]);
  });

  it("propagates genuine mapAsync rejections while the device is still alive", async () => {
    const { createDestroyCancellationGuard } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const d = deferred<void>();

    const guarded = guard.guardMapAsync(d.promise);
    d.reject(new Error("buffer already mapped"));
    await expect(guarded).rejects.toThrow("buffer already mapped");
    expect(guard.pendingCount()).toBe(0);
  });

  it("cancels pending mapAsync promises on destroy and swallows late AbortError rejections", async () => {
    const { createDestroyCancellationGuard } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const d1 = deferred<void>();
    const d2 = deferred<void>();
    const cancelled: string[] = [];

    const p1 = guard.guardMapAsync(d1.promise, (reason) => {
      cancelled.push(`p1:${reason}`);
      throw new Error("onCancel failure must not break p2");
    });
    const p2 = guard.guardMapAsync(d2.promise, (reason) => {
      cancelled.push(`p2:${reason}`);
    });
    expect(guard.pendingCount()).toBe(2);

    guard.markDestroyed("device destroyed");
    expect(guard.pendingCount()).toBe(0);

    // Simulate WebGPU rejecting d1 with AbortError and resolving d2 late after destroy()
    d1.reject(new Error("AbortError: Device destroyed"));
    d2.resolve(undefined);

    const [r1, r2] = await Promise.all([p1, p2]);
    expect(r1).toEqual({ cancelled: true, reason: "device destroyed" });
    expect(r2).toEqual({ cancelled: true, reason: "device destroyed" });
    expect(cancelled).toEqual(["p1:device destroyed", "p2:device destroyed"]);
  });

  it("immediately cancels mapAsync started after destroy and prevents unhandled rejections", async () => {
    const { createDestroyCancellationGuard } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    guard.markDestroyed("already gone");

    const lateReject = Promise.reject(new Error("OperationError: device lost"));
    const reasons: string[] = [];
    const result = await guard.guardMapAsync(lateReject, (r) => reasons.push(r));

    expect(result).toEqual({ cancelled: true, reason: "already gone" });
    expect(reasons).toEqual(["already gone"]);
    // Flush microtasks to verify no unhandled rejection occurs
    await Promise.resolve();
  });
});

describe("destroyDeviceSafely and createGpuDispatcher stop integration (T1898)", () => {
  it("marks guard destroyed before calling device.destroy() so synchronous mapAsync aborts cancel cleanly", async () => {
    const { createDestroyCancellationGuard, destroyDeviceSafely } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const d = deferred<void>();
    const events: string[] = [];

    const guarded = guard.guardMapAsync(d.promise, (reason) => events.push(`cancel:${reason}`));
    const delayedCb = guard.guardCallback(() => events.push("delayed-cb"));

    const fakeDevice = {
      destroy() {
        events.push(`destroy:isDestroyed=${guard.isDestroyed()}`);
        d.reject(new Error("AbortError: destroyed"));
        delayedCb();
      },
    };

    destroyDeviceSafely(fakeDevice, guard, "user stop");
    const result = await guarded;
    expect(result).toEqual({ cancelled: true, reason: "user stop" });
    expect(events).toEqual(["cancel:user stop", "destroy:isDestroyed=true"]);

    // Tolerates throwing or null devices idempotently
    expect(() =>
      destroyDeviceSafely(
        {
          destroy() {
            throw new Error("already destroyed");
          },
        },
        guard,
      ),
    ).not.toThrow();
    expect(() => destroyDeviceSafely(null, guard)).not.toThrow();
  });

  it("suppresses delayed post-stop async rejections in createGpuDispatcher and trips optional guard", async () => {
    const { createDestroyCancellationGuard, createGpuDispatcher } = await loadGpuModule();
    const guard = createDestroyCancellationGuard();
    const pendingPrompt = deferred<void>();
    const errors: string[] = [];

    const handlers: GpuHandlers = {
      open() {},
      take() {},
      start() {},
      prompt() {
        return pendingPrompt.promise;
      },
      generate() {},
      keysOf() {},
      stop() {},
    };

    const dispatch = createGpuDispatcher(handlers, (reason) => errors.push(reason), guard);
    expect(dispatch({ type: "prompt", serial: 1, count: 4, pos: 0 })).toBe(true);
    expect(dispatch({ type: "stop" })).toBe(true);
    expect(guard.isDestroyed()).toBe(true);

    // Late rejection from pre-stop prompt after device.destroy() must not emit a spurious failure
    pendingPrompt.reject(new Error("AbortError: mapAsync cancelled by device.destroy()"));
    await Promise.resolve();
    await Promise.resolve();

    expect(errors).toEqual([]);
  });
});
