import { afterEach, describe, expect, it, vi } from "vitest";
import { cache } from "../../src/runtime/kept/cache.ts";
import { type Manifest, PART_BYTES } from "../../src/runtime/kept/place.ts";

type FakeCacheOptions = {
  failOpen?: boolean;
  failPutAt?: number;
  failPutError?: Error;
};

function createFakeCaches(options: FakeCacheOptions = {}) {
  const store = new Map<string, Response>();
  let putCount = 0;

  const normalizeKey = (request: RequestInfo | URL): string => {
    if (typeof request === "string") return request;
    if (request instanceof URL) return request.href;
    return request.url;
  };

  const fakeCache: Cache = {
    async add() {
      throw new Error("not implemented");
    },
    async addAll() {
      throw new Error("not implemented");
    },
    async delete(request: RequestInfo | URL) {
      return store.delete(normalizeKey(request));
    },
    async keys() {
      return Array.from(store.keys(), (url) => new Request(url));
    },
    async match(request: RequestInfo | URL) {
      const hit = store.get(normalizeKey(request));
      return hit ? hit.clone() : undefined;
    },
    async matchAll() {
      return Array.from(store.values(), (res) => res.clone());
    },
    async put(request: RequestInfo | URL, response: Response) {
      putCount += 1;
      if (options.failPutAt !== undefined && putCount === options.failPutAt) {
        throw options.failPutError ?? new Error("QuotaExceededError");
      }
      store.set(normalizeKey(request), response.clone());
    },
  };

  const fakeCaches: CacheStorage = {
    async delete() {
      store.clear();
      return true;
    },
    async has() {
      return true;
    },
    async keys() {
      return ["converted-v1"];
    },
    async match(request: RequestInfo | URL) {
      return fakeCache.match(request);
    },
    async open() {
      if (options.failOpen) throw new Error("storage disabled");
      return fakeCache;
    },
  };

  return { store, fakeCache, fakeCaches };
}

function makeManifest(overrides: Partial<Manifest> = {}): Manifest {
  return {
    id: "tiny-lm",
    name: "Tiny LM",
    repo: "example/tiny-lm",
    revision: "abc123",
    bytes: 64,
    options: {},
    saved: 1700000000000,
    ...overrides,
  };
}

function makeBytes(length: number, seed = 1): Uint8Array<ArrayBuffer> {
  const buf = new ArrayBuffer(length);
  const out = new Uint8Array(buf);
  for (let i = 0; i < length; i++) {
    out[i] = (i + seed) & 0xff;
  }
  return out;
}

describe("kept/cache", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("keeps, lists, opens, reads multi-part payload/tokenizer/head idempotently, and forgets selectively", async () => {
    const { store, fakeCaches } = createFakeCaches();
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", fakeCaches);

    const keepFn = await cache.keeping();
    expect(keepFn).toBeTypeOf("function");

    const totalBytes = PART_BYTES + 16;
    const payload = makeBytes(totalBytes, 7);
    const tokenizer = makeBytes(12, 3);
    const head = makeBytes(8, 9);
    const manifest = makeManifest({
      bytes: totalBytes,
      head: { file: "head.bin", bytes: head.byteLength },
    });

    const err = await keepFn?.(
      "model-a",
      manifest,
      (begin, end) => payload.slice(begin, end),
      tokenizer,
      undefined,
      head,
    );
    expect(err).toBeUndefined();

    // Also keep a sibling with a shared prefix to verify forget() isolation
    const siblingErr = await keepFn?.(
      "model-a-2",
      makeManifest({ id: "sibling", bytes: 4 }),
      (begin, end) => makeBytes(4, 2).slice(begin, end),
      makeBytes(4, 5),
    );
    expect(siblingErr).toBeUndefined();

    const listed = await cache.list();
    expect(listed.map((e) => e.name).sort()).toEqual(["model-a", "model-a-2"]);
    expect(listed.find((e) => e.name === "model-a")?.manifest.parts).toBe(2);

    const opened = await cache.open("model-a");
    expect(opened).toBeDefined();
    expect(opened?.where).toBe("cache");
    expect(opened?.name).toBe("model-a");

    const chunks: Uint8Array[] = [];
    if (opened) {
      for await (const part of opened.parts()) {
        chunks.push(part);
      }
      expect(chunks).toHaveLength(2);
      expect(chunks[0]?.byteLength).toBe(PART_BYTES);
      expect(chunks[1]?.byteLength).toBe(16);
      expect(chunks[1]).toEqual(payload.slice(PART_BYTES));
      expect(await opened.tokenizer()).toEqual(tokenizer);
      // Reading head() twice should be idempotent and not fail with body-already-read
      expect(await opened.head?.()).toEqual(head);
      expect(await opened.head?.()).toEqual(head);
    }

    await cache.forget("model-a");
    expect(await cache.open("model-a")).toBeUndefined();
    expect(await cache.open("model-a-2")).toBeDefined();
    expect(Array.from(store.keys()).every((url) => url.includes("/converted/model-a-2/"))).toBe(true);
  });

  it("handles zero-byte checkpoints cleanly", async () => {
    const { fakeCaches } = createFakeCaches();
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", fakeCaches);

    const keepFn = await cache.keeping();
    const tokenizer = makeBytes(6, 4);
    const err = await keepFn?.(
      "empty-model",
      makeManifest({ bytes: 0 }),
      () => makeBytes(0),
      tokenizer,
    );
    expect(err).toBeUndefined();

    const opened = await cache.open("empty-model");
    expect(opened?.manifest.parts).toBe(0);
    const chunks: Uint8Array[] = [];
    if (opened) {
      for await (const part of opened.parts()) chunks.push(part);
      expect(chunks).toHaveLength(0);
      expect(await opened.tokenizer()).toEqual(tokenizer);
      expect(await opened.head?.()).toBeUndefined();
    }
  });

  it("degrades gracefully when Cache API is absent or refuses to open", async () => {
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", undefined);
    expect(await cache.list()).toEqual([]);
    expect(await cache.open("anything")).toBeUndefined();
    expect(await cache.keeping()).toBeUndefined();
    await expect(cache.forget("anything")).resolves.toBeUndefined();

    const { fakeCaches } = createFakeCaches({ failOpen: true });
    vi.stubGlobal("caches", fakeCaches);
    expect(await cache.list()).toEqual([]);
    expect(await cache.open("anything")).toBeUndefined();
    expect(await cache.keeping()).toBeUndefined();
    await expect(cache.forget("anything")).resolves.toBeUndefined();
  });

  it("skips corrupt or schema-invalid manifests and returns undefined when required head.bin is missing", async () => {
    const { store, fakeCaches } = createFakeCaches();
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", fakeCaches);
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    store.set("https://example.test/converted/bad-json/manifest.json", new Response("{not-json"));
    store.set("https://example.test/converted/bad-schema/manifest.json", new Response(JSON.stringify({ id: 123 })));
    store.set(
      "https://example.test/converted/missing-head/manifest.json",
      new Response(JSON.stringify(makeManifest({ head: { file: "head.bin", bytes: 4 }, parts: 0 }))),
    );

    const listed = await cache.list();
    expect(listed.map((entry) => entry.name)).toEqual(["missing-head"]);
    expect(warnSpy).toHaveBeenCalledTimes(1);

    expect(await cache.open("bad-json")).toBeUndefined();
    expect(warnSpy).toHaveBeenCalledTimes(2);
    expect(await cache.open("bad-schema")).toBeUndefined();
    expect(await cache.open("missing-head")).toBeUndefined();
  });

  it("throws when a cached part was evicted before reading", async () => {
    const { store, fakeCaches } = createFakeCaches();
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", fakeCaches);

    const keepFn = await cache.keeping();
    const payload = makeBytes(32, 1);
    await keepFn?.("evicted-model", makeManifest({ bytes: 32 }), (b, e) => payload.slice(b, e), makeBytes(4));
    store.delete("https://example.test/converted/evicted-model/part-000");

    const opened = await cache.open("evicted-model");
    expect(opened).toBeDefined();
    await expect(async () => {
      if (opened) {
        for await (const _part of opened.parts()) {
          // consume
        }
      }
    }).rejects.toThrow("the browser has evicted a part of the kept model");
  });

  it("cleans up partial writes on put failure and rethrows on AbortSignal", async () => {
    const { store, fakeCaches } = createFakeCaches({
      failPutAt: 2,
      failPutError: new Error("storage full"),
    });
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", fakeCaches);

    const keepFn = await cache.keeping();
    const msg = await keepFn?.(
      "quota-fail",
      makeManifest({ bytes: 16 }),
      (b, e) => makeBytes(16).slice(b, e),
      makeBytes(4),
    );
    expect(msg).toBe("storage full");
    expect(store.size).toBe(0);

    // Pre-aborted signal fails before slicing or writing
    const preAborted = createFakeCaches();
    vi.stubGlobal("caches", preAborted.fakeCaches);
    const keepAbort = await cache.keeping();
    const controller = new AbortController();
    controller.abort(new Error("cancelled early"));
    const sliceSpy = vi.fn((b: number, e: number) => makeBytes(16).slice(b, e));
    await expect(
      keepAbort?.("aborted-early", makeManifest({ bytes: 16 }), sliceSpy, makeBytes(4), controller.signal),
    ).rejects.toThrow("cancelled early");
    expect(sliceSpy).not.toHaveBeenCalled();
    expect(preAborted.store.size).toBe(0);

    // Mid-write abort cleans up written parts and rethrows
    const midController = new AbortController();
    await expect(
      keepAbort?.(
        "aborted-mid",
        makeManifest({ bytes: PART_BYTES + 8 }),
        (b, e) => {
          if (b === 0) midController.abort(new Error("cancelled mid-write"));
          return makeBytes(e - b);
        },
        makeBytes(4),
        midController.signal,
      ),
    ).rejects.toThrow("cancelled mid-write");
    expect(preAborted.store.size).toBe(0);
  });

  it("rejects invalid model names and invalid manifest byte sizes without mutating existing cache entries", async () => {
    const { store, fakeCaches } = createFakeCaches();
    vi.stubGlobal("self", { location: { origin: "https://example.test" } });
    vi.stubGlobal("caches", fakeCaches);

    const keepFn = await cache.keeping();
    await keepFn?.("valid-model", makeManifest({ bytes: 8 }), (b, e) => makeBytes(8).slice(b, e), makeBytes(4));
    const initialKeys = Array.from(store.keys()).sort();

    for (const badName of ["", ".", "..", "a/b", "a\\b", "foo?bar", "foo#bar"]) {
      expect(await cache.open(badName)).toBeUndefined();
      await cache.forget(badName);
      const err = await keepFn?.(badName, makeManifest({ bytes: 8 }), (b, e) => makeBytes(8).slice(b, e), makeBytes(4));
      expect(err).toContain("invalid kept model name");
    }

    for (const badBytes of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
      const err = await keepFn?.(
        "bad-bytes",
        makeManifest({ bytes: badBytes }),
        (b, e) => makeBytes(Math.max(0, e - b)),
        makeBytes(4),
      );
      expect(err).toContain("invalid manifest byte size");
    }

    expect(Array.from(store.keys()).sort()).toEqual(initialKeys);
  });
});
