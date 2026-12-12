// tests/unit/weblock-crash-release.test.ts (T1310):
// Deterministic unit test for withOpfsWebLock contention and automatic lock release on tab crash/reload.
import { describe, expect, it } from "vitest";
import { type MinimalLockManager, withOpfsWebLock } from "../../src/page/multitab-sync.ts";

class MockWebLockBroker {
  private held = new Map<string, { owner: string; release: () => void }>();
  private waiters = new Map<string, Array<() => void>>();

  managerFor(owner: string): MinimalLockManager {
    return {
      request: async (name, options, callback) => {
        if (this.held.has(name)) {
          if (options.ifAvailable) {
            return callback(null);
          }
          await new Promise<void>((resolve) => {
            const list = this.waiters.get(name) ?? [];
            list.push(resolve);
            this.waiters.set(name, list);
          });
        }
        let released = false;
        const release = () => {
          if (released) return;
          released = true;
          this.held.delete(name);
          const next = this.waiters.get(name)?.shift();
          if (next) next();
        };
        this.held.set(name, { owner, release });
        try {
          return await callback({ name });
        } finally {
          release();
        }
      },
    };
  }

  /** Simulate abrupt tab crash or forced reload releasing all locks owned by that tab */
  crashTab(owner: string): void {
    for (const [, entry] of [...this.held.entries()]) {
      if (entry.owner === owner) entry.release();
    }
  }
}

describe("T1310 Web Lock auto-release on tab crash / forced reload", () => {
  it("blocks Tab B while Tab A holds OPFS lock and auto-grants upon Tab A crash", async () => {
    const broker = new MockWebLockBroker();
    const tabA = broker.managerFor("tab-a");
    const tabB = broker.managerFor("tab-b");

    // Tab A holds lock indefinitely (never resolving)
    let tabAEntered!: () => void;
    const entered = new Promise<void>((r) => {
      tabAEntered = r;
    });
    void withOpfsWebLock(
      "model-weights",
      () => {
        tabAEntered();
        return new Promise<string>(() => {});
      },
      { locks: tabA },
    );
    await entered;

    // Non-blocking check from Tab B sees lock unavailable
    const probe = await withOpfsWebLock("model-weights", () => "nope", {
      locks: tabB,
      ifAvailable: true,
    });
    expect(probe.acquired).toBe(false);

    // Tab B queues for the lock, then Tab A crashes / reloads
    const tabBAcquire = withOpfsWebLock("model-weights", () => "recovered-by-b", { locks: tabB });
    broker.crashTab("tab-a");

    const res = await tabBAcquire;
    expect(res).toEqual({ acquired: true, value: "recovered-by-b" });
  });
});
