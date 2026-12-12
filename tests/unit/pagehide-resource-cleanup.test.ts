// tests/unit/pagehide-resource-cleanup.test.ts (T1349): Verify deterministic, idempotent,
// fault-isolated cleanup of Worker, GPU, OPFS SyncAccessHandles, and BroadcastChannel on pagehide.
import { describe, expect, it } from "vitest";
import {
  type PagehideEventTargetLike,
  createPagehideCleanup,
} from "../../src/page/multitab-sync.ts";
import { closeAllOpenSyncHandles, openSyncHandleCount } from "../../src/runtime/kept/opfs.ts";

class MockPagehideTarget implements PagehideEventTargetLike {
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
  firePagehide(): void {
    for (const fn of this.listeners.get("pagehide") ?? []) fn();
  }
}

describe("Pagehide resource cleanup coordinator (T1349)", () => {
  it("cleans up GPU, OPFS handles, Worker, and BroadcastChannel in order and is idempotent", () => {
    const order: string[] = [];
    const target = new MockPagehideTarget();
    const cleanup = createPagehideCleanup({
      releaseGpu: () => order.push("gpu"),
      closeOpfsHandles: () => {
        order.push("opfs");
        return closeAllOpenSyncHandles();
      },
      stopWorker: () => order.push("worker"),
      closeChannel: () => order.push("channel"),
    });

    const detach = cleanup.attach(target);
    target.firePagehide();
    target.firePagehide(); // idempotent second fire

    expect(order).toEqual(["gpu", "opfs", "worker", "channel"]);
    expect(openSyncHandleCount()).toBe(0);
    const summary = cleanup.run();
    expect(summary.ran).toBe(true);
    expect(summary.gpuReleased).toBe(true);
    expect(summary.workerStopped).toBe(true);
    expect(summary.channelClosed).toBe(true);
    expect(summary.errors).toEqual([]);
    detach();
  });

  it("isolates failures so an error in GPU release never blocks OPFS or Worker termination", () => {
    let workerStopped = false;
    let opfsClosed = false;
    const cleanup = createPagehideCleanup({
      releaseGpu: () => {
        throw new Error("GPUDevice already destroyed");
      },
      closeOpfsHandles: () => {
        opfsClosed = true;
        return 2;
      },
      stopWorker: () => {
        workerStopped = true;
      },
    });

    const summary = cleanup.run();
    expect(summary.ran).toBe(true);
    expect(summary.gpuReleased).toBe(false);
    expect(summary.opfsClosedCount).toBe(2);
    expect(summary.workerStopped).toBe(true);
    expect(opfsClosed).toBe(true);
    expect(workerStopped).toBe(true);
    expect(summary.errors).toHaveLength(1);
    expect(summary.errors[0]).toContain("GPUDevice already destroyed");
  });
});
