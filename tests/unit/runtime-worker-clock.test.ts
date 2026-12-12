// tests/unit/runtime-worker-clock.test.ts (T1739):
// Unit and contract tests for src/runtime/worker/clock.ts.
import { afterEach, describe, expect, it, vi } from "vitest";
import { breathe, loadStarted, secondsSoFar, since, took } from "../../src/runtime/worker/clock.ts";

interface MockPort1 {
  onmessage: ((ev: unknown) => void) | null;
  onmessageerror: ((ev: unknown) => void) | null;
  close(): void;
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  loadStarted();
  took("pyodide", 0);
});

describe("since", () => {
  it("computes finite elapsed seconds and clamps future timestamps to 0", () => {
    vi.spyOn(performance, "now").mockReturnValue(2500);
    expect(since(1000)).toBeCloseTo(1.5, 6);
    expect(since(2500)).toBe(0);
    // Clock jitter / future started timestamp clamps to 0
    expect(since(3000)).toBe(0);
  });

  it("returns 0 when performance.now() yields non-finite value", () => {
    vi.spyOn(performance, "now").mockReturnValue(Number.NaN);
    expect(since(0)).toBe(0);
  });

  it("throws Error when started timestamp is non-finite", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => since(bad)).toThrow(Error);
    }
  });
});

describe("took / loadStarted / secondsSoFar", () => {
  it("preserves pyodide across loadStarted() while clearing per-load timings (T460)", () => {
    took("pyodide", 3.25);
    took("download", 1.5);
    took("convert", 4.0);
    took("construct", 0.75);
    expect(secondsSoFar()).toEqual({
      pyodide: 3.25,
      download: 1.5,
      convert: 4.0,
      construct: 0.75,
    });

    loadStarted();
    expect(secondsSoFar()).toEqual({
      pyodide: 3.25,
      download: 0,
      construct: 0,
    });

    took("download", 0.5);
    took("construct", 0.25);
    expect(secondsSoFar()).toEqual({
      pyodide: 3.25,
      download: 0.5,
      construct: 0.25,
    });
  });

  it("returns a fresh snapshot so caller mutations do not corrupt internal state", () => {
    took("pyodide", 2);
    const snap = secondsSoFar();
    snap.pyodide = 999;
    snap.download = 888;
    expect(secondsSoFar().pyodide).toBe(2);
    expect(secondsSoFar().download).toBe(0);
  });

  it("accepts zero seconds and rejects negative or non-finite durations without mutating state", () => {
    took("download", 1.25);
    took("construct", 0);
    expect(secondsSoFar().construct).toBe(0);

    for (const bad of [-0.001, -10, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => took("download", bad)).toThrow(Error);
    }
    expect(secondsSoFar().download).toBe(1.25);
  });
});

describe("breathe", () => {
  it("yields via MessageChannel and closes both ports and clears handlers", async () => {
    let port1Closed = 0;
    let port2Closed = 0;
    let port1OnMessageAfter: unknown = "unset";
    let port1OnErrorAfter: unknown = "unset";

    class SpyMessageChannel {
      port1: MockPort1 = {
        onmessage: null,
        onmessageerror: null,
        close() {
          port1Closed += 1;
          port1OnMessageAfter = this.onmessage;
          port1OnErrorAfter = this.onmessageerror;
        },
      };
      port2 = {
        postMessage: (val: unknown) => {
          queueMicrotask(() => {
            this.port1.onmessage?.(val);
          });
        },
        close() {
          port2Closed += 1;
        },
      };
    }

    vi.stubGlobal("MessageChannel", SpyMessageChannel);
    await breathe();
    expect(port1Closed).toBe(1);
    expect(port2Closed).toBe(1);
    expect(port1OnMessageAfter).toBeNull();
    expect(port1OnErrorAfter).toBeNull();
  });

  it("resolves on real MessageChannel without hanging", async () => {
    await expect(breathe()).resolves.toBeUndefined();
  });

  it("falls back to setTimeout when MessageChannel is undefined or constructor throws", async () => {
    vi.stubGlobal("MessageChannel", undefined);
    await expect(breathe()).resolves.toBeUndefined();

    class ThrowingChannel {
      constructor() {
        throw new Error("MessageChannel unavailable");
      }
    }
    vi.stubGlobal("MessageChannel", ThrowingChannel);
    await expect(breathe()).resolves.toBeUndefined();
  });

  it("closes ports and resolves cleanly when postMessage throws or onmessageerror fires", async () => {
    let closed1 = 0;
    let closed2 = 0;

    class PostThrowsChannel {
      port1: MockPort1 = {
        onmessage: null,
        onmessageerror: null,
        close() {
          closed1 += 1;
        },
      };
      port2 = {
        postMessage() {
          throw new Error("postMessage failed");
        },
        close() {
          closed2 += 1;
        },
      };
    }
    vi.stubGlobal("MessageChannel", PostThrowsChannel);
    await expect(breathe()).resolves.toBeUndefined();
    expect(closed1).toBe(1);
    expect(closed2).toBe(1);

    let errClosed1 = 0;
    let errClosed2 = 0;
    class ErrorEventChannel {
      port1: MockPort1 = {
        onmessage: null,
        onmessageerror: null,
        close() {
          errClosed1 += 1;
        },
      };
      port2 = {
        postMessage: () => {
          queueMicrotask(() => {
            this.port1.onmessageerror?.(new Error("deserialize"));
          });
        },
        close() {
          errClosed2 += 1;
        },
      };
    }
    vi.stubGlobal("MessageChannel", ErrorEventChannel);
    await expect(breathe()).resolves.toBeUndefined();
    expect(errClosed1).toBe(1);
    expect(errClosed2).toBe(1);
  });
});
