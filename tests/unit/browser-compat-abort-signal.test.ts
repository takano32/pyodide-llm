// tests/unit/browser-compat-abort-signal.test.ts (T2789):
// Cross-browser compatibility tests for AbortController / AbortSignal.timeout() cancellation.

import { beforeAll, describe, expect, it } from "vitest";
import { filesOf } from "../../src/page/repository.ts";

let innerAbort: (signal: AbortSignal) => AbortController & { done(): void };

beforeAll(async () => {
  if (typeof (globalThis as Record<string, unknown>).self === "undefined") {
    Object.defineProperty(globalThis, "self", { configurable: true, value: globalThis });
  }
  const mod = await import("../../src/runtime/worker/ranges.ts");
  innerAbort = mod.innerAbort;
});

describe("Cross-browser AbortController & AbortSignal.timeout() (T2789)", () => {
  it("innerAbort propagates parent abort reason, handles pre-aborted signals, and detaches on done()", () => {
    const parent = new AbortController();
    const child = innerAbort(parent.signal);
    expect(child.signal.aborted).toBe(false);
    parent.abort("user-cancelled");
    expect(child.signal.aborted).toBe(true);
    expect(child.signal.reason).toBe("user-cancelled");

    // Pre-aborted parent aborts child immediately
    const preChild = innerAbort(parent.signal);
    expect(preChild.signal.aborted).toBe(true);
    expect(preChild.signal.reason).toBe("user-cancelled");

    // done() removes listener so later parent abort does not affect detached child
    const parent2 = new AbortController();
    const child2 = innerAbort(parent2.signal);
    child2.done();
    parent2.abort("late");
    expect(child2.signal.aborted).toBe(false);
  });

  it("AbortSignal.timeout() aborts with TimeoutError and filesOf() degrades to undefined on abort", async () => {
    const timed = AbortSignal.timeout(15);
    await new Promise<void>((resolve) => {
      timed.addEventListener("abort", () => resolve(), { once: true });
    });
    expect(timed.aborted).toBe(true);
    expect((timed.reason as DOMException).name).toBe("TimeoutError");

    const result = await filesOf("owner/repo", "main", async (_url, init) => {
      expect(init?.signal).toBeInstanceOf(AbortSignal);
      throw new DOMException("The operation was aborted.", "AbortError");
    });
    expect(result).toBeUndefined();
  });
});
