// tests/unit/unhandled-rejection-toast.test.ts (T1346): Unit tests for unhandledrejection
// classification, cooldown deduplication, and user-facing recovery guidance toast.
import { describe, expect, it } from "vitest";
import {
  type RejectionEventTargetLike,
  type RejectionRecoveryGuidance,
  attachUnhandledRejectionRecovery,
  classifyUnhandledRejection,
} from "../../src/page/support-report.ts";

class MockWindow implements RejectionEventTargetLike {
  private listeners = new Map<string, Set<(ev: { reason?: unknown }) => void>>();
  addEventListener(type: string, listener: (ev: { reason?: unknown }) => void): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(listener);
  }
  removeEventListener(type: string, listener: (ev: { reason?: unknown }) => void): void {
    this.listeners.get(type)?.delete(listener);
  }
  emitRejection(reason: unknown): void {
    for (const fn of this.listeners.get("unhandledrejection") ?? []) fn({ reason });
  }
}

describe("Unhandled rejection recovery guidance (T1346)", () => {
  it("classifies storage, memory, network, WebGPU, and unknown rejections in ja/en", () => {
    const quota = classifyUnhandledRejection(new Error("QuotaExceededError: disk full"), "ja");
    expect(quota.category).toBe("storage");
    expect(quota.message).toContain("ストレージ");

    const oom = classifyUnhandledRejection(new RangeError("WebAssembly.Memory(): Out of memory"), "en");
    expect(oom.category).toBe("memory");
    expect(oom.reloadSuggested).toBe(true);

    const net = classifyUnhandledRejection(new TypeError("Failed to fetch"), "ja");
    expect(net.category).toBe("network");
    expect(net.reloadSuggested).toBe(false);

    const gpu = classifyUnhandledRejection(new Error("GPUDevice lost"), "en");
    expect(gpu.category).toBe("gpu");
    expect(gpu.reloadSuggested).toBe(true);

    const unknown = classifyUnhandledRejection("something odd", "ja");
    expect(unknown.category).toBe("unknown");
  });

  it("captures unhandledrejection events, throttles duplicate bursts, and detaches cleanly", () => {
    const win = new MockWindow();
    const toasts: RejectionRecoveryGuidance[] = [];
    let clock = 10_000;
    const detach = attachUnhandledRejectionRecovery(win, {
      locale: "ja",
      cooldownMs: 3000,
      now: () => clock,
      onToast: (g) => toasts.push(g),
    });

    win.emitRejection(new Error("Out of memory"));
    expect(toasts).toHaveLength(1);
    expect(toasts[0].category).toBe("memory");

    // Same category within cooldown is deduplicated
    clock += 500;
    win.emitRejection(new Error("Out of memory"));
    expect(toasts).toHaveLength(1);

    // Different category fires immediately
    win.emitRejection(new TypeError("Failed to fetch"));
    expect(toasts).toHaveLength(2);
    expect(toasts[1].category).toBe("network");

    // Same category after cooldown fires again
    clock += 3500;
    win.emitRejection(new TypeError("Failed to fetch"));
    expect(toasts).toHaveLength(3);

    detach();
    clock += 5000;
    win.emitRejection(new Error("GPUDevice lost"));
    expect(toasts).toHaveLength(3);
  });
});
