// tests/unit/browser-compat-web-locks.test.ts (T2775):
// Cross-browser compatibility tests for Web Locks API exclusivity, timeout, and fallback.

import { describe, expect, it } from "vitest";
import {
  FallbackLockCoordinator,
  LockTimeoutError,
  type MinimalLockManager,
  opfsWriteLockName,
  withExclusiveLock,
} from "../../src/page/multitab-locks.ts";

describe("Cross-browser Web Locks API exclusivity & timeout (T2775)", () => {
  it("serializes concurrent exclusive locks via FallbackLockCoordinator when navigator.locks is unavailable", async () => {
    const coord = new FallbackLockCoordinator();
    const order: string[] = [];
    const reasons: string[] = [];

    const p1 = withExclusiveLock(
      opfsWriteLockName("org/model-a"),
      async () => {
        order.push("start-1");
        await new Promise((r) => setTimeout(r, 25));
        order.push("end-1");
        return 1;
      },
      {
        locksApi: null,
        fallbackCoordinator: coord,
        timeoutMs: 500,
        onFallback: (reason) => reasons.push(reason),
      },
    );

    const p2 = withExclusiveLock(
      opfsWriteLockName("org/model-a"),
      async () => {
        order.push("start-2");
        order.push("end-2");
        return 2;
      },
      {
        locksApi: null,
        fallbackCoordinator: coord,
        timeoutMs: 500,
        onFallback: (reason) => reasons.push(reason),
      },
    );

    expect(await Promise.all([p1, p2])).toEqual([1, 2]);
    expect(order).toEqual(["start-1", "end-1", "start-2", "end-2"]);
    expect(reasons).toEqual(["locks-unavailable", "locks-unavailable"]);
  });

  it("rejects with LockTimeoutError when lock cannot be acquired within timeoutMs", async () => {
    const coord = new FallbackLockCoordinator();
    const release = await coord.acquire("pyodide-llm:test-timeout", 500);
    try {
      await expect(
        withExclusiveLock("pyodide-llm:test-timeout", () => "never", {
          locksApi: null,
          fallbackCoordinator: coord,
          timeoutMs: 25,
        }),
      ).rejects.toBeInstanceOf(LockTimeoutError);
    } finally {
      release();
    }
  });

  it("falls back safely when navigator.locks throws SecurityError (Safari/Firefox private mode)", async () => {
    const coord = new FallbackLockCoordinator();
    const restricted: MinimalLockManager = {
      request: () => Promise.reject(new DOMException("SecurityError", "SecurityError")),
    };
    const reasons: string[] = [];
    const result = await withExclusiveLock("pyodide-llm:restricted", () => "ok", {
      locksApi: restricted,
      fallbackCoordinator: coord,
      timeoutMs: 200,
      onFallback: (reason) => reasons.push(reason),
    });
    expect(result).toBe("ok");
    expect(reasons).toEqual(["locks-restricted"]);
  });
});
