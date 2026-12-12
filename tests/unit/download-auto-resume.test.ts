// tests/unit/download-auto-resume.test.ts (T1342): Unit tests for automatic download resume
// on `online` and device-wake (`visibilitychange`) events with retry, cooldown, and saveData guards.
import { describe, expect, it } from "vitest";
import { DownloadAutoResumeController, type EventTargetLike, type VisibilityTargetLike } from "../../src/page/offline.ts";

class MockTarget implements EventTargetLike, VisibilityTargetLike {
  visibilityState = "visible";
  private listeners = new Map<string, Set<() => void>>();
  addEventListener(type: string, listener: () => void): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(listener);
  }
  removeEventListener(type: string, listener: () => void): void {
    this.listeners.get(type)?.delete(listener);
  }
  dispatch(type: string): void {
    for (const fn of this.listeners.get(type) ?? []) fn();
  }
}

describe("DownloadAutoResumeController (T1342)", () => {
  it("resumes an interrupted download when online event fires and clears pending on success", async () => {
    let online = false;
    const resumed: Array<{ id: string; attempt: number }> = [];
    const ctrl = new DownloadAutoResumeController({
      nav: { get onLine() { return online; } },
      onResume: async (id, attempt) => {
        resumed.push({ id, attempt });
        return true;
      },
    });
    const win = new MockTarget();
    const doc = new MockTarget();
    const detach = ctrl.attach(win, doc);

    ctrl.markInterrupted("qwen2.5-0.5b");
    expect(await ctrl.tryResume()).toBe("skipped");

    online = true;
    win.dispatch("online");
    await Promise.resolve();
    expect(resumed).toEqual([{ id: "qwen2.5-0.5b", attempt: 1 }]);
    expect(ctrl.getPending()).toBeNull();
    detach();
  });

  it("resumes on mobile wake (visibilitychange -> visible) and never resumes after explicit cancel", async () => {
    const resumed: string[] = [];
    const ctrl = new DownloadAutoResumeController({
      nav: { onLine: true },
      onResume: async (id) => {
        resumed.push(id);
        return true;
      },
    });
    const win = new MockTarget();
    const doc = new MockTarget();
    doc.visibilityState = "hidden";
    const detach = ctrl.attach(win, doc);

    ctrl.markInterrupted("llama-3.2-1b");
    doc.dispatch("visibilitychange"); // hidden -> ignored
    await Promise.resolve();
    expect(resumed).toEqual([]);

    doc.visibilityState = "visible";
    doc.dispatch("visibilitychange");
    await Promise.resolve();
    expect(resumed).toEqual(["llama-3.2-1b"]);

    // Cancelled downloads must never auto-resume
    ctrl.markInterrupted("gemma-2-2b");
    ctrl.markCancelledOrCompleted();
    win.dispatch("online");
    await Promise.resolve();
    expect(resumed).toEqual(["llama-3.2-1b"]);
    detach();
  });

  it("defers auto-resume when Save-Data is active and enforces cooldown + maxAttempts", async () => {
    let clock = 10_000;
    const deferred: string[] = [];
    const ctrlSaveData = new DownloadAutoResumeController({
      nav: { onLine: true, connection: { saveData: true } },
      now: () => clock,
      onResume: () => true,
      onDeferredForSaveData: (id) => deferred.push(id),
    });
    ctrlSaveData.markInterrupted("phi-3");
    expect(await ctrlSaveData.tryResume()).toBe("skipped");
    expect(deferred).toEqual(["phi-3"]);

    let attempts = 0;
    const ctrlRetry = new DownloadAutoResumeController({
      nav: { onLine: true },
      maxAttempts: 2,
      cooldownMs: 1000,
      now: () => clock,
      onResume: () => {
        attempts += 1;
        return false;
      },
    });
    ctrlRetry.markInterrupted("m1");
    expect(await ctrlRetry.tryResume()).toBe("failed");
    clock += 500; // within cooldown
    expect(await ctrlRetry.tryResume()).toBe("skipped");
    clock += 600; // past cooldown
    expect(await ctrlRetry.tryResume()).toBe("failed");
    clock += 2000; // maxAttempts (2) exhausted
    expect(await ctrlRetry.tryResume()).toBe("skipped");
    expect(attempts).toBe(2);
  });
});
