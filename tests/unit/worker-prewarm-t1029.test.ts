import { describe, expect, it, vi } from "vitest";
import {
  PREWARM_ESTIMATED_OVERHEAD_MB,
  evaluateWorkerPrewarm,
  readPrewarmEnv,
  scheduleWorkerPrewarm,
} from "../../src/page/prewarm.ts";

describe("T1029 Worker & Pyodide idle prewarm memory guard", () => {
  it("suppresses prewarm on low-RAM (<= 4 GiB) and unknown-memory devices", () => {
    expect(evaluateWorkerPrewarm({ deviceMemory: 4 })).toEqual({
      allowed: false,
      reason: "low-memory",
      estimatedOverheadMb: 0,
    });
    expect(evaluateWorkerPrewarm({ deviceMemory: 2 })).toEqual({
      allowed: false,
      reason: "low-memory",
      estimatedOverheadMb: 0,
    });
    expect(evaluateWorkerPrewarm({ deviceMemory: undefined })).toEqual({
      allowed: false,
      reason: "unknown-memory",
      estimatedOverheadMb: 0,
    });
  });

  it("suppresses prewarm on Save-Data, slow networks, hidden tabs, and explicit opt-out", () => {
    expect(evaluateWorkerPrewarm({ deviceMemory: 8, saveData: true }).reason).toBe("save-data");
    expect(evaluateWorkerPrewarm({ deviceMemory: 8, effectiveType: "3g" }).reason).toBe("slow-network");
    expect(evaluateWorkerPrewarm({ deviceMemory: 8, hidden: true }).reason).toBe("tab-hidden");
    expect(evaluateWorkerPrewarm({ deviceMemory: 8, optedOut: true }).reason).toBe("opted-out");
  });

  it("allows prewarm on high-RAM (> 4 GiB) visible fast-network devices and supports cancellation", () => {
    const decision = evaluateWorkerPrewarm({ deviceMemory: 8, effectiveType: "4g", saveData: false, hidden: false });
    expect(decision).toEqual({
      allowed: true,
      reason: "ok",
      estimatedOverheadMb: PREWARM_ESTIMATED_OVERHEAD_MB,
    });

    const fn = vi.fn();
    let idleCb: (() => void) | undefined;
    const cancelIdle = vi.fn();
    const handle = scheduleWorkerPrewarm(
      fn,
      { deviceMemory: 8, effectiveType: "4g" },
      {
        requestIdleCallback: (cb) => {
          idleCb = cb;
          return 42;
        },
        cancelIdleCallback: cancelIdle,
        setTimeout: vi.fn(),
        clearTimeout: vi.fn(),
      },
    );
    expect(handle.decision.allowed).toBe(true);
    handle.cancel();
    idleCb?.();
    expect(cancelIdle).toHaveBeenCalledWith(42);
    expect(fn).not.toHaveBeenCalled();

    const env = readPrewarmEnv({ deviceMemory: 8, connection: { saveData: false, effectiveType: "4g" } }, { hidden: false }, "?prewarm=0");
    expect(env.optedOut).toBe(true);
    expect(evaluateWorkerPrewarm(env).reason).toBe("opted-out");
  });
});
