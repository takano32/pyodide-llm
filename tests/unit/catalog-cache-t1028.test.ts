import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  CATALOG_INDEX_CACHE_HEADERS,
  computeCatalogEtag,
  fetchCatalogIndexSWR,
  readCatalogCache,
  scheduleNonBlockingCatalogRefresh,
  type CatalogStorageLike,
} from "../../src/models/catalog-cache.ts";

type SampleCatalog = {
  readonly defaultModel: string;
  readonly models: ReadonlyArray<{ readonly id: string; readonly name: string }>;
};

function isSampleCatalog(val: unknown): val is SampleCatalog {
  return (
    typeof val === "object" &&
    val !== null &&
    typeof Reflect.get(val, "defaultModel") === "string" &&
    Array.isArray(Reflect.get(val, "models"))
  );
}

function makeStorage(): CatalogStorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => {
      map.set(key, value);
    },
  };
}

describe("T1028 catalog/generated/index.json ETag/SWR cache & non-blocking render", () => {
  it("computes deterministic weak ETag for catalog/generated/index.json and exports SWR Cache-Control", () => {
    const raw = readFileSync(path.resolve("catalog/generated/index.json"), "utf8");
    const etag1 = computeCatalogEtag(raw);
    const etag2 = computeCatalogEtag(raw);
    expect(etag1).toBe(etag2);
    expect(etag1).toMatch(/^W\/"[0-9a-f]{16}-\d+"$/);
    expect(computeCatalogEtag(`${raw} `)).not.toBe(etag1);
    expect(CATALOG_INDEX_CACHE_HEADERS["Cache-Control"]).toContain("stale-while-revalidate");
  });

  it("uses If-None-Match and honors 304 Not Modified without re-parsing JSON", async () => {
    const storage = makeStorage();
    const payload: SampleCatalog = { defaultModel: "tiny-lm", models: [{ id: "tiny-lm", name: "tiny-lm" }] };
    const seenHeaders: Array<Record<string, string>> = [];
    let call = 0;

    const mockFetch: typeof fetch = async (_input, init) => {
      call += 1;
      const hdrs: Record<string, string> = {};
      if (init?.headers && typeof init.headers === "object" && !Array.isArray(init.headers) && !(init.headers instanceof Headers)) {
        for (const [k, v] of Object.entries(init.headers)) {
          if (typeof v === "string") hdrs[k] = v;
        }
      }
      seenHeaders.push(hdrs);
      if (call === 1) {
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { etag: 'W/"abc123"' },
        });
      }
      return new Response(null, { status: 304, headers: { etag: 'W/"abc123"' } });
    };

    const first = await fetchCatalogIndexSWR("/catalog/index.json", {
      fallback: { defaultModel: "fallback", models: [] },
      validate: isSampleCatalog,
      fetchImpl: mockFetch,
      storage,
      now: () => 1000,
    });
    expect(first.source).toBe("network");
    expect(first.etag).toBe('W/"abc123"');
    expect(first.data).toEqual(payload);
    expect(seenHeaders[0]?.["If-None-Match"]).toBeUndefined();

    const second = await fetchCatalogIndexSWR("/catalog/index.json", {
      fallback: { defaultModel: "fallback", models: [] },
      validate: isSampleCatalog,
      fetchImpl: mockFetch,
      storage,
      now: () => 2000,
    });
    expect(second.source).toBe("not-modified");
    expect(second.etag).toBe('W/"abc123"');
    expect(second.data).toEqual(payload);
    expect(seenHeaders[1]?.["If-None-Match"]).toBe('W/"abc123"');
    expect(readCatalogCache(storage, isSampleCatalog)?.cachedAt).toBe(2000);
  });

  it("falls back to cached snapshot or bundled index when offline", async () => {
    const storage = makeStorage();
    const fallback: SampleCatalog = { defaultModel: "bundled", models: [] };
    const failingFetch: typeof fetch = async () => {
      throw new Error("offline");
    };

    const cold = await fetchCatalogIndexSWR("/catalog/index.json", {
      fallback,
      validate: isSampleCatalog,
      fetchImpl: failingFetch,
      storage,
    });
    expect(cold.source).toBe("bundled-fallback");
    expect(cold.data).toEqual(fallback);

    const warmFetch: typeof fetch = async () =>
      new Response(JSON.stringify({ defaultModel: "cached", models: [] }), { status: 200 });
    await fetchCatalogIndexSWR("/catalog/index.json", {
      fallback,
      validate: isSampleCatalog,
      fetchImpl: warmFetch,
      storage,
    });

    const offlineWarm = await fetchCatalogIndexSWR("/catalog/index.json", {
      fallback,
      validate: isSampleCatalog,
      fetchImpl: failingFetch,
      storage,
    });
    expect(offlineWarm.source).toBe("cache-fallback");
    expect(offlineWarm.data).toEqual({ defaultModel: "cached", models: [] });
  });

  it("defers refresh via requestIdleCallback or macrotask and keeps ModelPicker dynamically imported", () => {
    const task = vi.fn();
    let idleCb: (() => void) | undefined;
    scheduleNonBlockingCatalogRefresh(task, {
      requestIdleCallback: (cb) => {
        idleCb = cb;
        return 1;
      },
      setTimeout: vi.fn(),
    });
    expect(task).not.toHaveBeenCalled();
    idleCb?.();
    expect(task).toHaveBeenCalledTimes(1);

    const task2 = vi.fn();
    let timerCb: (() => void) | undefined;
    scheduleNonBlockingCatalogRefresh(task2, {
      setTimeout: (cb) => {
        timerCb = cb;
        return 1;
      },
    });
    expect(task2).not.toHaveBeenCalled();
    timerCb?.();
    expect(task2).toHaveBeenCalledTimes(1);

    const mainTs = readFileSync(path.resolve("src/page/main.ts"), "utf8");
    expect(mainTs).toContain('import("./components/ModelPicker.tsx")');
  });
});
