// tests/unit/browser-compat-indexeddb.test.ts (T2794):
// Cross-browser compatibility tests for IndexedDB version upgrade, onblocked & transaction abort resilience.

import { afterEach, describe, expect, it, vi } from "vitest";
import { createBrowserHistoryBackend, HISTORY_SCHEMA_VERSION } from "../../src/page/history.ts";

let cleanup: (() => void)[] = [];
afterEach(() => {
  for (const fn of cleanup.reverse()) fn();
  cleanup = [];
});

function stubGlobals(idb: unknown, lsMap = new Map<string, string>()) {
  const origIdb = Object.getOwnPropertyDescriptor(globalThis, "indexedDB");
  const origLs = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "indexedDB", { configurable: true, value: idb });
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => lsMap.get(k) ?? null,
      setItem: (k: string, v: string) => {
        lsMap.set(k, v);
      },
    },
  });
  cleanup.push(() => {
    if (origIdb) Object.defineProperty(globalThis, "indexedDB", origIdb);
    else Reflect.deleteProperty(globalThis, "indexedDB");
    if (origLs) Object.defineProperty(globalThis, "localStorage", origLs);
    else Reflect.deleteProperty(globalThis, "localStorage");
  });
  return lsMap;
}

describe("Cross-browser IndexedDB upgrade & transaction abort resilience (T2794)", () => {
  it("runs onupgradeneeded to create missing store and settles cleanly when transaction aborts (Safari/Firefox)", async () => {
    const closeSpy = vi.fn();
    const createStoreSpy = vi.fn();

    const fakeIdb = {
      open: () => {
        const req: Record<string, unknown> = {};
        queueMicrotask(() => {
          const fakeDb = {
            objectStoreNames: { contains: () => false },
            createObjectStore: createStoreSpy,
            close: closeSpy,
            transaction: () => {
              const tx: Record<string, unknown> = {
                error: new DOMException("QuotaExceededError", "QuotaExceededError"),
                objectStore: () => ({
                  put: () => {
                    queueMicrotask(() => (tx.onabort as (() => void) | undefined)?.());
                  },
                  get: () => {
                    const getReq: Record<string, unknown> = {};
                    queueMicrotask(() => (tx.onabort as (() => void) | undefined)?.());
                    return getReq;
                  },
                }),
              };
              return tx;
            },
          };
          req.result = fakeDb;
          (req.onupgradeneeded as (() => void) | undefined)?.();
          (req.onsuccess as (() => void) | undefined)?.();
        });
        return req;
      },
    };

    const ls = stubGlobals(fakeIdb);
    const backend = createBrowserHistoryBackend();

    // Write must not hang on tx.onabort and must persist fallback in localStorage
    await backend.write({
      schema_version: HISTORY_SCHEMA_VERSION,
      exported_at: "2026-12-12T00:00:00.000Z",
      active_thread_id: "t1",
      threads: [
        {
          id: "t1",
          title: "Test",
          created_at: "2026-12-12T00:00:00.000Z",
          updated_at: "2026-12-12T00:00:00.000Z",
          messages: [{ role: "user", content: "hi", timestamp: "2026-12-12T00:00:00.000Z" }],
        },
      ],
    });
    expect(createStoreSpy).toHaveBeenCalledTimes(1);
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(ls.size).toBe(1);

    // Read must not hang on tx.onabort and must fall back to localStorage copy
    const loaded = await backend.read();
    expect(loaded?.active_thread_id).toBe("t1");
    expect(closeSpy).toHaveBeenCalledTimes(2);
  });

  it("handles onblocked during multi-tab version upgrade without hanging", async () => {
    const fakeIdb = {
      open: () => {
        const req: Record<string, unknown> = {};
        queueMicrotask(() => {
          (req.onblocked as (() => void) | undefined)?.();
        });
        return req;
      },
    };
    stubGlobals(fakeIdb);
    const backend = createBrowserHistoryBackend();
    const loaded = await backend.read();
    expect(loaded).toBeNull();
  });
});
