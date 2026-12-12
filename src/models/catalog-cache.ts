// src/models/catalog-cache.ts (T1028): ETag / Cache-Control / stale-while-revalidate helper
// for catalog/generated/index.json with non-blocking idle refresh and bundled fallback.

export const CATALOG_INDEX_STORAGE_KEY = "pyodide-llm:catalog-index-cache:v1";

export const CATALOG_INDEX_CACHE_HEADERS = {
  "Cache-Control": "public, max-age=300, stale-while-revalidate=86400",
} as const;

export type CatalogCacheSnapshot<T = unknown> = {
  readonly data: T;
  readonly etag: string | null;
  readonly cachedAt: number;
};

export type CatalogStorageLike = {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
};

export type CatalogFetchResult<T> = {
  readonly data: T;
  readonly etag: string | null;
  readonly source: "network" | "not-modified" | "cache-fallback" | "bundled-fallback";
};

/** Deterministic weak ETag computed from serialized JSON payload (FNV-1a 64-bit). */
export function computeCatalogEtag(jsonText: string): string {
  let hash = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < jsonText.length; i += 1) {
    hash ^= BigInt(jsonText.charCodeAt(i));
    hash = (hash * prime) & mask;
  }
  return `W/"${hash.toString(16).padStart(16, "0")}-${jsonText.length}"`;
}

export function readCatalogCache<T>(
  storage: CatalogStorageLike | null | undefined,
  validate: (value: unknown) => value is T,
  key = CATALOG_INDEX_STORAGE_KEY,
): CatalogCacheSnapshot<T> | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(key);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null) return null;
    if (!("data" in parsed) || !("cachedAt" in parsed)) return null;
    const cachedAt = Reflect.get(parsed, "cachedAt");
    const etag = Reflect.get(parsed, "etag");
    const data = Reflect.get(parsed, "data");
    if (typeof cachedAt !== "number" || !Number.isFinite(cachedAt)) return null;
    if (!validate(data)) return null;
    return {
      data,
      etag: typeof etag === "string" ? etag : null,
      cachedAt,
    };
  } catch (error) {
    console.warn(`catalog-cache: read failed (${error instanceof Error ? error.message : String(error)}): ignoring cached catalog`);
    return null;
  }
}

export function writeCatalogCache<T>(
  storage: CatalogStorageLike | null | undefined,
  snapshot: CatalogCacheSnapshot<T>,
  key = CATALOG_INDEX_STORAGE_KEY,
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(key, JSON.stringify(snapshot));
    return true;
  } catch (error) {
    console.warn(`catalog-cache: write failed (${error instanceof Error ? error.message : String(error)}): skipping cache persist`);
    return false;
  }
}

export type FetchCatalogOptions<T> = {
  readonly fallback: T;
  readonly validate: (value: unknown) => value is T;
  readonly fetchImpl?: typeof fetch;
  readonly storage?: CatalogStorageLike | null;
  readonly now?: () => number;
  readonly storageKey?: string;
};

/** Fetch catalog/generated/index.json using conditional If-None-Match / ETag with SWR fallback. */
export async function fetchCatalogIndexSWR<T>(
  url: string,
  options: FetchCatalogOptions<T>,
): Promise<CatalogFetchResult<T>> {
  const storageKey = options.storageKey ?? CATALOG_INDEX_STORAGE_KEY;
  const now = options.now ?? (() => Date.now());
  const cached = readCatalogCache(options.storage, options.validate, storageKey);
  const fetcher = options.fetchImpl ?? (typeof fetch === "function" ? fetch : undefined);

  if (!fetcher) {
    return cached
      ? { data: cached.data, etag: cached.etag, source: "cache-fallback" }
      : { data: options.fallback, etag: null, source: "bundled-fallback" };
  }

  const headers: Record<string, string> = {
    Accept: "application/json",
    "Cache-Control": "no-cache",
  };
  if (cached?.etag) {
    headers["If-None-Match"] = cached.etag;
  }

  try {
    const response = await fetcher(url, { headers });
    if (response.status === 304 && cached) {
      const updatedEtag = response.headers.get("etag") ?? cached.etag;
      writeCatalogCache(options.storage, { data: cached.data, etag: updatedEtag, cachedAt: now() }, storageKey);
      return { data: cached.data, etag: updatedEtag, source: "not-modified" };
    }
    if (!response.ok) {
      return cached
        ? { data: cached.data, etag: cached.etag, source: "cache-fallback" }
        : { data: options.fallback, etag: null, source: "bundled-fallback" };
    }
    const text = await response.text();
    const parsed: unknown = JSON.parse(text);
    if (!options.validate(parsed)) {
      return cached
        ? { data: cached.data, etag: cached.etag, source: "cache-fallback" }
        : { data: options.fallback, etag: null, source: "bundled-fallback" };
    }
    const etag = response.headers.get("etag") ?? computeCatalogEtag(text);
    writeCatalogCache(options.storage, { data: parsed, etag, cachedAt: now() }, storageKey);
    return { data: parsed, etag, source: "network" };
  } catch (error) {
    console.warn(`catalog-cache: fetch failed (${error instanceof Error ? error.message : String(error)}): using fallback catalog`);
    return cached
      ? { data: cached.data, etag: cached.etag, source: "cache-fallback" }
      : { data: options.fallback, etag: null, source: "bundled-fallback" };
  }
}

export type IdleScheduler = {
  requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
  setTimeout: (cb: () => void, ms: number) => unknown;
};

/** Schedule catalog revalidation after first paint so initial rendering is never blocked. */
export function scheduleNonBlockingCatalogRefresh(
  task: () => void,
  scheduler: IdleScheduler = {
    requestIdleCallback: typeof globalThis.requestIdleCallback === "function"
      ? (cb, opts) => globalThis.requestIdleCallback(cb, opts)
      : undefined,
    setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms),
  },
  timeoutMs = 1500,
): void {
  if (typeof scheduler.requestIdleCallback === "function") {
    scheduler.requestIdleCallback(task, { timeout: timeoutMs });
    return;
  }
  scheduler.setTimeout(task, 0);
}
