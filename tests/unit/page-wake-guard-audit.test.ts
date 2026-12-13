// tests/unit/page-wake-guard-audit.test.ts (T2073):
// Audit & contract tests for src/page/wake-guard.ts covering Screen Wake Lock API
// fallback safety, multi-reason reference counting, in-flight release race protection,
// visibilitychange re-acquisition, cleanup/dispose, and strict TypeScript compliance.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  createChatWakeGuard,
  type WakeDocumentLike,
  type WakeLockSentinelLike,
  type WakeNavigatorLike,
} from "../../src/page/wake-guard.ts";

const WAKE_GUARD_SRC = readFileSync("src/page/wake-guard.ts", "utf-8");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function flushMicrotasks(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

class FakeWakeDocument implements WakeDocumentLike {
  visibilityState: DocumentVisibilityState = "visible";
  readonly listeners = new Set<() => void>();

  addEventListener(_type: "visibilitychange", listener: () => void): void {
    this.listeners.add(listener);
  }

  removeEventListener(_type: "visibilitychange", listener: () => void): void {
    this.listeners.delete(listener);
  }

  setVisibility(state: DocumentVisibilityState): void {
    this.visibilityState = state;
    for (const listener of [...this.listeners]) listener();
  }
}

class FakeWakeSentinel implements WakeLockSentinelLike {
  releaseCalls = 0;
  readonly releaseListeners = new Set<() => void>();
  private readonly rejectRelease: boolean;

  constructor(rejectRelease = false) {
    this.rejectRelease = rejectRelease;
  }

  async release(): Promise<void> {
    this.releaseCalls += 1;
    if (this.rejectRelease) throw new Error("sentinel release failed");
    for (const fn of [...this.releaseListeners]) fn();
  }

  addEventListener(_type: "release", listener: () => void): void {
    this.releaseListeners.add(listener);
  }

  simulateOsRelease(): void {
    for (const fn of [...this.releaseListeners]) fn();
  }
}

describe("src/page/wake-guard.ts (T2073 static audit)", () => {
  it("enforces strict TypeScript compliance and zero external/global dependencies", () => {
    const code = stripComments(WAKE_GUARD_SRC);
    expect(code).not.toMatch(/\bany\b/);
    expect(WAKE_GUARD_SRC).not.toContain("@ts-ignore");
    expect(WAKE_GUARD_SRC).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Za-z_]/);
    expect(code).not.toMatch(/^\s*import\s/m);
    expect(code).toContain("document.removeEventListener?.(\"visibilitychange\", onVisibilityChange)");
  });
});

describe("src/page/wake-guard.ts (T2073 fallback, lifecycle, visibilitychange, and cleanup)", () => {
  it("falls back safely when navigator.wakeLock is missing or request rejects (e.g. battery saver)", async () => {
    const doc = new FakeWakeDocument();

    const unsupportedNav: WakeNavigatorLike = undefined;
    const guardMissing = createChatWakeGuard({ document: doc, navigator: unsupportedNav });
    expect(guardMissing.supported()).toBe(false);
    guardMissing.acquire("load");
    await flushMicrotasks();
    expect(guardMissing.isActive()).toBe(true);
    expect(guardMissing.held()).toBe(false);
    guardMissing.dispose();
    expect(doc.listeners.size).toBe(0);

    // Rejected request must reset `asking` flag so later attempts can succeed
    let attempts = 0;
    const sentinel = new FakeWakeSentinel();
    const flakyNav: WakeNavigatorLike = {
      wakeLock: {
        async request(type) {
          expect(type).toBe("screen");
          attempts += 1;
          if (attempts === 1) throw new Error("NotAllowedError: battery saver");
          return sentinel;
        },
      },
    };
    const guardFlaky = createChatWakeGuard({ document: doc, navigator: flakyNav });
    expect(guardFlaky.supported()).toBe(true);
    guardFlaky.acquire("generate");
    await flushMicrotasks();
    expect(guardFlaky.held()).toBe(false);
    expect(attempts).toBe(1);

    // Retry via visibilitychange -> visible succeeds because `asking` was cleared in finally
    doc.setVisibility("hidden");
    doc.setVisibility("visible");
    await flushMicrotasks();
    expect(attempts).toBe(2);
    expect(guardFlaky.held()).toBe(true);
    guardFlaky.dispose();
  });

  it("reference-counts multiple reasons (load/convert/generate) and supports start/stop aliases", async () => {
    const doc = new FakeWakeDocument();
    const sentinels: FakeWakeSentinel[] = [];
    const nav: WakeNavigatorLike = {
      wakeLock: {
        async request() {
          const s = new FakeWakeSentinel();
          sentinels.push(s);
          return s;
        },
      },
    };

    const guard = createChatWakeGuard({ document: doc, navigator: nav });
    guard.start(); // alias for acquire("load")
    guard.acquire("convert");
    guard.acquire("generate");
    await flushMicrotasks();

    expect(sentinels).toHaveLength(1);
    expect(guard.held()).toBe(true);
    expect(guard.activeReasons().sort()).toEqual(["convert", "generate", "load"]);

    guard.stop(); // alias for release("load")
    expect(guard.isActive()).toBe(true);
    expect(guard.held()).toBe(true);
    expect(sentinels[0].releaseCalls).toBe(0);

    guard.release("convert");
    expect(guard.held()).toBe(true);
    expect(sentinels[0].releaseCalls).toBe(0);

    guard.release("generate");
    expect(guard.isActive()).toBe(false);
    expect(guard.held()).toBe(false);
    expect(sentinels[0].releaseCalls).toBe(1);
    guard.dispose();
  });

  it("re-acquires lock on visibilitychange visible, skips hidden tabs, and tracks OS release events", async () => {
    const doc = new FakeWakeDocument();
    doc.visibilityState = "hidden";
    const sentinels: FakeWakeSentinel[] = [];
    const nav: WakeNavigatorLike = {
      wakeLock: {
        async request() {
          const s = new FakeWakeSentinel();
          sentinels.push(s);
          return s;
        },
      },
    };

    const guard = createChatWakeGuard({ document: doc, navigator: nav });
    guard.acquire("generate");
    await flushMicrotasks();
    // Hidden tab must not request lock yet
    expect(sentinels).toHaveLength(0);
    expect(guard.held()).toBe(false);

    // Becoming visible acquires lock
    doc.setVisibility("visible");
    await flushMicrotasks();
    expect(sentinels).toHaveLength(1);
    expect(guard.held()).toBe(true);

    // OS-initiated release updates held() without dropping active reasons
    sentinels[0].simulateOsRelease();
    expect(guard.held()).toBe(false);
    expect(guard.isActive()).toBe(true);

    // Next visibility cycle re-acquires cleanly
    doc.setVisibility("hidden");
    doc.setVisibility("visible");
    await flushMicrotasks();
    expect(sentinels).toHaveLength(2);
    expect(guard.held()).toBe(true);

    guard.dispose();
  });

  it("releases sentinel immediately if released or disposed while wakeLock.request is in flight", async () => {
    const doc = new FakeWakeDocument();
    let resolveReq: ((s: WakeLockSentinelLike) => void) | null = null;
    const nav: WakeNavigatorLike = {
      wakeLock: {
        request() {
          return new Promise<WakeLockSentinelLike>((resolve) => {
            resolveReq = resolve;
          });
        },
      },
    };

    const guard = createChatWakeGuard({ document: doc, navigator: nav });
    guard.acquire("convert");
    // Release while request is still pending
    guard.releaseAll();

    const lateSentinel = new FakeWakeSentinel(true); // also verifies rejected release() is swallowed
    if (resolveReq) resolveReq(lateSentinel);
    await flushMicrotasks();

    expect(lateSentinel.releaseCalls).toBe(1);
    expect(guard.held()).toBe(false);

    // Dispose removes visibilitychange listener and blocks further acquires
    guard.dispose();
    expect(doc.listeners.size).toBe(0);
    guard.acquire("load");
    expect(guard.isActive()).toBe(false);
    expect(guard.held()).toBe(false);
  });
});
