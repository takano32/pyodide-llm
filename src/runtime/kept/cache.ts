// kept/cache.ts (T99, T641.7): the Cache API as a place a converted model is kept in (kept/place.ts), as before T99
// (converted-v1): parts of 8 MiB, the tokenizer and the manifest, under one URL prefix per model, the manifest put last.
// New conversions come here only where there is no OPFS (kept.ts's PLACES); what a visitor kept here before is read
// and deleted as it always was, never moved.

import type { Found, Keep, Kept, Manifest, Place, Slice } from "./place.ts";
import { PART_BYTES } from "./place.ts";
// Local helper (T850): avoid importing ../failure.ts from this lazy chunk so Vite/Rolldown never links kept.*.js back to worker.*.js (WebKit re-evaluates the worker entry).
const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : typeof error === "object" && error !== null && "message" in error && typeof error.message === "string" ? error.message : String(error));
import { KeptManifestSchema, parseValue } from "../schemas.ts";

const CACHE_NAME = "converted-v1";

const isValidName = (name: string): boolean =>
  typeof name === "string" &&
  name.length > 0 &&
  !name.includes("/") &&
  !name.includes("\\") &&
  name !== "." &&
  name !== ".." &&
  !/[?#]/.test(name);

const cacheOrigin = (): string =>
  (typeof self !== "undefined" ? self.location?.origin : undefined) ??
  globalThis.location?.origin ??
  "https://local.invalid";

const cacheKey = (name: string, file: string) => `${cacheOrigin()}/converted/${name}/${file}`;
const partKey = (name: string, part: number) => cacheKey(name, `part-${String(part).padStart(3, "0")}`);
const openCache = () => globalThis.caches?.open(CACHE_NAME).catch(() => undefined) ?? Promise.resolve(undefined);

async function list() {
  const found: Kept[] = [];
  const cache = await openCache();
  if (!cache) return found;
  for (const request of (await cache.keys()) ?? []) {
    const match = request.url.match(/\/converted\/([^/]+)\/manifest\.json$/);
    if (!match) continue;
    const raw: unknown = await (await cache.match(request))?.json().catch((error) => {
      console.warn(`kept-cache: corrupt manifest skipped (${String(error)}): entry omitted from kept list`);
      return undefined;
    });
    const manifest = parseValue(KeptManifestSchema, raw);
    if (manifest) found.push({ name: match[1], where: "cache", manifest });
  }
  return found;
}

async function open(name: string): Promise<Found | undefined> {
  if (!isValidName(name)) return undefined;
  const cache = await openCache();
  if (!cache) return undefined;
  const raw: unknown = await (await cache.match(cacheKey(name, "manifest.json")))?.json().catch((error) => {
    console.warn(`kept-cache: corrupt manifest unreadable (${String(error)}): model will be fetched again`);
    return undefined;
  });
  const manifest = parseValue(KeptManifestSchema, raw);
  if (!manifest) return undefined;
  const headStored = manifest.head ? await cache.match(cacheKey(name, "head.bin")) : undefined;
  if (manifest.head && !headStored) return undefined;
  let headBytes: Uint8Array<ArrayBuffer> | undefined;
  return {
    manifest,
    where: "cache",
    name,
    // (a stretch to skip is read all the same: the parts are the Cache API's, and each is read whole)
    async *parts() {
      const totalParts = manifest.parts ?? 0;
      if (!Number.isInteger(totalParts) || totalParts < 0) {
        throw new Error(`invalid kept manifest parts count: ${totalParts}`);
      }
      for (let part = 0; part < totalParts; part++) {
        const stored = await cache.match(partKey(name, part));
        if (!stored) throw new Error("the browser has evicted a part of the kept model");
        yield new Uint8Array(await stored.arrayBuffer());
      }
    },
    tokenizer: async () => new Uint8Array((await (await cache.match(cacheKey(name, "tokenizer.bin")))?.arrayBuffer()) ?? new ArrayBuffer(0)),
    head: async () => {
      if (!headStored) return undefined;
      if (!headBytes) headBytes = new Uint8Array(await headStored.arrayBuffer());
      return headBytes;
    },
  };
}

async function keeping(): Promise<Keep | undefined> {
  const cache = await openCache();
  return cache ? (name, manifest, slice, tokenizer, signal, head) => keep(cache, name, manifest, slice, tokenizer, signal, head) : undefined;
}
async function keep(cache: Cache, name: string, manifest: Manifest, slice: Slice, tokenizer: Uint8Array<ArrayBuffer>, signal?: AbortSignal, head?: Uint8Array<ArrayBuffer>) {
  try {
    if (!isValidName(name)) {
      throw new Error(`invalid kept model name: ${String(name)}`);
    }
    if (!Number.isFinite(manifest.bytes) || manifest.bytes < 0) {
      throw new Error(`invalid manifest byte size: ${manifest.bytes}`);
    }
    signal?.throwIfAborted();
    const parts = Math.ceil(manifest.bytes / PART_BYTES);
    for (let part = 0; part < parts; part++) {
      const copy = slice(part * PART_BYTES, Math.min((part + 1) * PART_BYTES, manifest.bytes));
      await cache.put(partKey(name, part), new Response(copy));
      signal?.throwIfAborted();
    }
    await cache.put(cacheKey(name, "tokenizer.bin"), new Response(tokenizer));
    if (head) await cache.put(cacheKey(name, "head.bin"), new Response(head));
    signal?.throwIfAborted();
    await cache.put(cacheKey(name, "manifest.json"), new Response(JSON.stringify({ ...manifest, parts }), { headers: { "Content-Type": "application/json" } }));
    return undefined;
  } catch (error) {
    await forget(name);
    if (signal?.aborted) throw error;
    return errorMessage(error);
  }
}

async function forget(name: string) {
  if (!isValidName(name)) return;
  const cache = await openCache();
  if (!cache) return;
  for (const request of (await cache.keys()) ?? []) {
    if (request.url.startsWith(cacheKey(name, ""))) await cache.delete(request);
  }
}

export const cache: Place = { where: "cache", list, open, keeping, forget };
