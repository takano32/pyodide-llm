import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  ACTIVE_INFERENCE_LOCK,
  FallbackLockCoordinator,
  isLocksRestrictionError,
  LOCK_PREFIX,
  type LockFallbackReason,
  LockTimeoutError,
  type MinimalLockManager,
  OPFS_GC_LOCK,
  OPFS_WRITE_PREFIX,
  opfsWriteLockName,
  withActiveInferenceLock,
  withExclusiveLock,
  withOpfsGcLock,
  withOpfsWriteLock,
} from "../../src/page/multitab-locks.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SOURCE = readFileSync(resolve(REPO_ROOT, "src/page/multitab-locks.ts"), "utf8");

describe("src/page/multitab-locks.ts audit & contract tests (T2045)", () => {
  describe("canonical lock naming & sanitization", () => {
    it("exports canonical lock prefixes matching multitab.py and sanitizes modelId", () => {
      expect(LOCK_PREFIX).toBe("pyodide-llm:");
      expect(OPFS_WRITE_PREFIX).toBe("pyodide-llm:opfs-write:");
      expect(OPFS_GC_LOCK).toBe("pyodide-llm:opfs-gc");
      expect(ACTIVE_INFERENCE_LOCK).toBe("pyodide-llm:active-inference");

      expect(opfsWriteLockName("  Qwen/Qwen2.5-0.5B  ")).toBe("pyodide-llm:opfs-write:Qwen/Qwen2.5-0.5B");
      expect(opfsWriteLockName("bad model?name#1")).toBe("pyodide-llm:opfs-write:bad_model_name_1");
      expect(() => opfsWriteLockName("   ")).toThrow("modelId must be non-empty");
    });
  });

  describe("FallbackLockCoordinator FIFO exclusivity & timeout safety", () => {
    it("serializes concurrent waiters in FIFO order and releases on completion or error", async () => {
      const coord = new FallbackLockCoordinator();
      const order: string[] = [];

      const r1 = await coord.acquire("k", 500);
      expect(coord.isHeld("k")).toBe(true);

      const p2 = coord.acquire("k", 500).then((rel) => {
        order.push("second");
        rel();
      });
      const p3 = coord.acquire("k", 500).then((rel) => {
        order.push("third");
        rel();
      });

      order.push("first");
      r1();
      await Promise.all([p2, p3]);
      expect(order).toEqual(["first", "second", "third"]);
      expect(coord.isHeld("k")).toBe(false);
    });

    it("rejects timed-out waiters with LockTimeoutError and leaves lock clean after holder releases", async () => {
      const coord = new FallbackLockCoordinator();
      const release = await coord.acquire("busy", 500);

      await expect(coord.acquire("busy", 15)).rejects.toBeInstanceOf(LockTimeoutError);
      expect(coord.isHeld("busy")).toBe(true);

      release();
      expect(coord.isHeld("busy")).toBe(false);
    });
  });

  describe("Web Locks API delegation, timeout, restriction fallback, and error isolation", () => {
    it("uses Web Locks API when available and converts abort into LockTimeoutError", async () => {
      const seenNames: string[] = [];
      const okApi: MinimalLockManager = {
        async request(name, options, callback) {
          seenNames.push(name);
          expect(options.mode).toBe("exclusive");
          return await callback({ name });
        },
      };

      const res1 = await withOpfsWriteLock("llama-1b", () => "written", { locksApi: okApi });
      const res2 = await withOpfsGcLock(() => "gc-ok", { locksApi: okApi });
      const res3 = await withActiveInferenceLock(() => "infer-ok", { locksApi: okApi });
      expect([res1, res2, res3]).toEqual(["written", "gc-ok", "infer-ok"]);
      expect(seenNames).toEqual([
        "pyodide-llm:opfs-write:llama-1b",
        "pyodide-llm:opfs-gc",
        "pyodide-llm:active-inference",
      ]);

      const hangingApi: MinimalLockManager = {
        request(_name, options) {
          return new Promise((_resolve, reject) => {
            options.signal?.addEventListener("abort", () => {
              reject(new Error("aborted"));
            });
          });
        },
      };
      await expect(
        withExclusiveLock("slow-lock", () => "never", { locksApi: hangingApi, timeoutMs: 15 }),
      ).rejects.toBeInstanceOf(LockTimeoutError);
    });

    it("falls back cleanly on locks-unavailable and locks-restricted (Safari Private / opaque origin)", async () => {
      const reasons: LockFallbackReason[] = [];
      const coord = new FallbackLockCoordinator();

      const r1 = await withExclusiveLock("u-lock", () => 101, {
        locksApi: null,
        fallbackCoordinator: coord,
        onFallback: (reason) => reasons.push(reason),
      });
      expect(r1).toBe(101);
      expect(reasons).toEqual(["locks-unavailable"]);

      const restrictedApi: MinimalLockManager = {
        async request() {
          const err = new Error("Web Locks disabled in private mode");
          err.name = "SecurityError";
          throw err;
        },
      };
      const r2 = await withExclusiveLock("r-lock", () => 202, {
        locksApi: restrictedApi,
        fallbackCoordinator: coord,
        onFallback: (reason) => reasons.push(reason),
      });
      expect(r2).toBe(202);
      expect(reasons).toEqual(["locks-unavailable", "locks-restricted"]);
      expect(coord.isHeld("r-lock")).toBe(false);
    });

    it("does NOT silently retry task-thrown SecurityError on fallback and releases fallback lock on task error", async () => {
      let fallbackCalls = 0;
      const okApi: MinimalLockManager = {
        async request(name, _options, callback) {
          return await callback({ name });
        },
      };

      await expect(
        withExclusiveLock(
          "task-err",
          () => {
            const err = new Error("task security failure");
            err.name = "SecurityError";
            throw err;
          },
          {
            locksApi: okApi,
            onFallback: () => {
              fallbackCalls += 1;
            },
          },
        ),
      ).rejects.toThrow("task security failure");
      expect(fallbackCalls).toBe(0);

      const coord = new FallbackLockCoordinator();
      await expect(
        withExclusiveLock(
          "fallback-err",
          () => {
            throw new Error("boom");
          },
          { locksApi: null, fallbackCoordinator: coord },
        ),
      ).rejects.toThrow("boom");
      expect(coord.isHeld("fallback-err")).toBe(false);
    });

    it("identifies SecurityError, NotSupportedError, and InvalidStateError as restriction errors", () => {
      for (const name of ["SecurityError", "NotSupportedError", "InvalidStateError"]) {
        expect(isLocksRestrictionError({ name })).toBe(true);
      }
      expect(isLocksRestrictionError({ name: "AbortError" })).toBe(false);
      expect(isLocksRestrictionError(new Error("plain"))).toBe(false);
      expect(isLocksRestrictionError(null)).toBe(false);
    });
  });

  describe("lazy-load boundary, DOM independence, and strict TypeScript compliance", () => {
    it("has zero eager imports, zero DOM access, and zero TypeScript escape hatches", () => {
      expect(SOURCE).not.toMatch(/^\s*import\s+/m);
      expect(SOURCE).not.toMatch(/\bdocument\b|\bwindow\b|\blocalStorage\b/);
      expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(SOURCE).not.toContain("@ts-ignore");
      expect(SOURCE).not.toContain("@ts-expect-error");
      expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
    });
  });
});
