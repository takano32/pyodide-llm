// tests/unit/opfs-lock-timeout.test.ts (T1799):
// Unit tests for OPFS write-lock wait timeout, AbortSignal cancellation, timer disposal, and retry UI controller.
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_OPFS_LOCK_TIMEOUT_MS,
  OpfsLockWaitController,
  waitForOpfsLockWithTimeout,
} from "../../src/page/opfs-repair.ts";

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("waitForOpfsLockWithTimeout", () => {
  it("acquires immediately and disposes the timeout timer cleanly", async () => {
    vi.useFakeTimers();
    const onTimeout = vi.fn();
    let receivedSignal: AbortSignal | undefined;

    const result = await waitForOpfsLockWithTimeout(
      async (signal) => {
        receivedSignal = signal;
        return "lock-handle";
      },
      { timeoutMs: 2_000, onTimeout },
    );

    expect(result.status).toBe("acquired");
    if (result.status === "acquired") {
      expect(result.value).toBe("lock-handle");
      expect(result.retryable).toBe(false);
    }
    expect(receivedSignal?.aborted).toBe(false);
    expect(vi.getTimerCount()).toBe(0);

    await vi.advanceTimersByTimeAsync(10_000);
    expect(onTimeout).not.toHaveBeenCalled();
  });

  it("triggers timeout with retryable state, invokes onTimeout, and aborts inner signal", async () => {
    vi.useFakeTimers();
    const onTimeout = vi.fn();
    let innerSignal: AbortSignal | undefined;

    const pending = waitForOpfsLockWithTimeout(
      (signal) => {
        innerSignal = signal;
        return new Promise<string>(() => {
          // Simulates a stalled OPFS write lock held by another tab
        });
      },
      { timeoutMs: 1_500, onTimeout },
    );

    expect(vi.getTimerCount()).toBe(1);
    await vi.advanceTimersByTimeAsync(1_500);

    const result = await pending;
    expect(result.status).toBe("timeout");
    expect(result.retryable).toBe(true);
    if (result.status === "timeout") {
      expect(result.reason).toContain("1500ms");
    }
    expect(innerSignal?.aborted).toBe(true);
    expect(onTimeout).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cancels immediately when AbortSignal is already aborted before waiting", async () => {
    vi.useFakeTimers();
    const ac = new AbortController();
    ac.abort();
    const acquire = vi.fn(async () => "never");

    const result = await waitForOpfsLockWithTimeout(acquire, {
      timeoutMs: DEFAULT_OPFS_LOCK_TIMEOUT_MS,
      signal: ac.signal,
    });

    expect(result.status).toBe("cancelled");
    expect(result.retryable).toBe(true);
    expect(acquire).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cancels mid-wait via AbortSignal and clears pending timers with no dangling handles", async () => {
    vi.useFakeTimers();
    const ac = new AbortController();
    const onTimeout = vi.fn();
    let innerSignal: AbortSignal | undefined;

    const pending = waitForOpfsLockWithTimeout(
      (signal) => {
        innerSignal = signal;
        return new Promise<string>(() => {});
      },
      { timeoutMs: 5_000, signal: ac.signal, onTimeout },
    );

    expect(vi.getTimerCount()).toBe(1);
    await vi.advanceTimersByTimeAsync(200);
    ac.abort();

    const result = await pending;
    expect(result.status).toBe("cancelled");
    expect(result.retryable).toBe(true);
    expect(innerSignal?.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);

    await vi.advanceTimersByTimeAsync(10_000);
    expect(onTimeout).not.toHaveBeenCalled();
  });

  it("propagates acquisition errors and clears timers, and validates timeoutMs", async () => {
    vi.useFakeTimers();

    await expect(
      waitForOpfsLockWithTimeout(async () => {
        throw new Error("OPFS permission denied");
      }, { timeoutMs: 3_000 }),
    ).rejects.toThrow("OPFS permission denied");
    expect(vi.getTimerCount()).toBe(0);

    await expect(waitForOpfsLockWithTimeout(async () => "ok", { timeoutMs: -1 })).rejects.toThrow("Invalid timeoutMs");
    await expect(waitForOpfsLockWithTimeout(async () => "ok", { timeoutMs: Number.NaN })).rejects.toThrow(
      "Invalid timeoutMs",
    );
    await expect(waitForOpfsLockWithTimeout(async () => "ok", { timeoutMs: Number.POSITIVE_INFINITY })).rejects.toThrow(
      "Invalid timeoutMs",
    );
  });
});

describe("OpfsLockWaitController", () => {
  it("supports timeout -> retry -> acquired UI state transitions", async () => {
    vi.useFakeTimers();
    const ctrl = new OpfsLockWaitController();
    expect(ctrl.getSnapshot()).toEqual({
      phase: "idle",
      attempts: 0,
      canCancel: false,
      canRetry: false,
      lastReason: null,
    });

    // Attempt 1: stalls and times out
    const first = ctrl.run(() => new Promise<string>(() => {}), { timeoutMs: 500 });
    expect(ctrl.getSnapshot().phase).toBe("waiting");
    expect(ctrl.getSnapshot().canCancel).toBe(true);

    await vi.advanceTimersByTimeAsync(500);
    const res1 = await first;
    expect(res1.status).toBe("timeout");
    expect(ctrl.getSnapshot()).toEqual({
      phase: "timeout",
      attempts: 1,
      canCancel: false,
      canRetry: true,
      lastReason: "OPFS write-lock wait timed out after 500ms",
    });

    // Attempt 2 (retry): acquires lock cleanly
    const res2 = await ctrl.run(async () => "acquired-on-retry", { timeoutMs: 500 });
    expect(res2.status).toBe("acquired");
    expect(ctrl.getSnapshot()).toEqual({
      phase: "acquired",
      attempts: 2,
      canCancel: false,
      canRetry: false,
      lastReason: null,
    });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("supports user cancel() mid-wait and reset()", async () => {
    vi.useFakeTimers();
    const ctrl = new OpfsLockWaitController();

    const pending = ctrl.run(() => new Promise<string>(() => {}), { timeoutMs: 5_000 });
    expect(ctrl.getSnapshot().canCancel).toBe(true);

    ctrl.cancel();
    const res = await pending;
    expect(res.status).toBe("cancelled");
    expect(ctrl.getSnapshot().phase).toBe("cancelled");
    expect(ctrl.getSnapshot().canRetry).toBe(true);
    expect(vi.getTimerCount()).toBe(0);

    ctrl.reset();
    expect(ctrl.getSnapshot()).toEqual({
      phase: "idle",
      attempts: 0,
      canCancel: false,
      canRetry: false,
      lastReason: null,
    });
  });
});
