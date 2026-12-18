// kept/opfs.ts (T99, T641.7): the origin private file system as a place a converted model is kept in (kept/place.ts):
// a folder per model with model.bin (the whole checkpoint in one file), tokenizer.bin and manifest.json, the manifest
// written last. The worker writes and reads with a sync access handle, and writes every file one way (written()).
// Here alone: keeper(), a conversion kept as it comes, and openRows(), a kept checkpoint read at once (T156, T329.2.2).

import type { Conversion, Found, Keep, Kept, Manifest, PartialProgress, Place, Reader, Slice } from "./place.ts";
import { PART_BYTES } from "./place.ts";
// Local helpers (T850): avoid importing ../failure.ts from this lazy chunk so Vite/Rolldown never links kept.*.js back to worker.*.js (WebKit re-evaluates the worker entry).
const errorMessage = (error: unknown): string => (error instanceof Error ? error.message : typeof error === "object" && error !== null && "message" in error && typeof error.message === "string" ? error.message : String(error));
const errorName = (error: unknown, fallback = ""): string => (error instanceof Error ? error.name : typeof error === "object" && error !== null && "name" in error && typeof error.name === "string" ? error.name : fallback);
import { KeptManifestSchema, PartialProgressSchema, parseJson } from "../schemas.ts";

// a file of the origin private file system as a worker has it, and its synchronous access (the page's types know neither)
type Access = { write(bytes: Uint8Array, options: { at: number }): number; truncate(size: number): void; flush(): void; close(): void;
  read(bytes: Uint8Array, options: { at: number }): number; getSize(): number };
type WorkerFile = FileSystemFileHandle & { createSyncAccessHandle(): Promise<Access> };

const isWorkerFile = (handle: FileSystemFileHandle): handle is WorkerFile =>
  "createSyncAccessHandle" in handle && typeof handle.createSyncAccessHandle === "function";
const isDirectory = (handle: FileSystemHandle): handle is FileSystemDirectoryHandle =>
  handle.kind === "directory" || "getFileHandle" in handle;

const FOLDER = "converted-v1";

async function folders(create = false) {
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(FOLDER, { create });
  } catch {
    return undefined;  // no OPFS here (or not yet created)
  }
}
// OPFS with the synchronous access a worker needs to write a file of gigabytes piece by piece
const opfsWritable = () => typeof FileSystemFileHandle !== "undefined" && "createSyncAccessHandle" in FileSystemFileHandle.prototype;
/** T525: the page's guess of whether the worker can keep a conversion here (opfsWritable() and folders() above):
 * the page has no sync access handle to ask of (a worker's alone), so it asks whether the origin private file system
 * opens at all (none, or a private window's refusal: false). It says yes where the worker may still keep nothing: a
 * browser whose OPFS has no sync access handle (an older Safari's), room that runs out while it writes (weights.ts's
 * tableInMemoryFromNow()) */
export async function opfsOpens() {
  if (!globalThis.navigator?.storage?.getDirectory) return false;
  return navigator.storage.getDirectory().then(() => true, () => false);
}

// T1295: Track every open OPFS sync access handle so worker shutdown can deterministically close them
// (Safari and Firefox refuse future opens until every prior SyncAccessHandle is explicitly closed).
const openSyncHandles = new Set<Access>();

export function isSyncAccessLockContentionError(error: unknown): boolean {
  const name = errorName(error, "");
  return name === "NoModificationAllowedError" || name === "InvalidStateError";
}

function trackHandle(raw: Access): Access {
  let closed = false;
  const wrapped: Access = {
    write: (bytes, options) => raw.write(bytes, options),
    truncate: (size) => raw.truncate(size),
    flush: () => raw.flush(),
    read: (bytes, options) => raw.read(bytes, options),
    getSize: () => raw.getSize(),
    close: () => {
      if (closed) return;
      closed = true;
      openSyncHandles.delete(wrapped);
      raw.close();
    },
  };
  openSyncHandles.add(wrapped);
  return wrapped;
}

export function openSyncHandleCount(): number {
  return openSyncHandles.size;
}

export function closeAllOpenSyncHandles(): number {
  const active = [...openSyncHandles];
  let closed = 0;
  for (const handle of active) {
    try {
      handle.close();
      closed += 1;
    } catch (err) {
      openSyncHandles.delete(handle);
      console.warn(`opfs: closeAllOpenSyncHandles failed (${errorMessage(err)})`);
    }
  }
  return closed;
}

const access = async (folder: FileSystemDirectoryHandle, file: string) => {
  const handle = await folder.getFileHandle(file, { create: true });
  if (!isWorkerFile(handle)) throw new Error("sync access handle unavailable");
  return trackHandle(await handle.createSyncAccessHandle());
};
// a write may come back short instead of throwing when the room runs out: that is a failure too
function put(handle: Access, bytes: Uint8Array, at: number) {
  if (handle.write(bytes, { at }) !== bytes.length) throw new Error("the origin private file system took only part of a write");
}
// a file written whole and let go of: emptied, written, flushed, closed
async function written(folder: FileSystemDirectoryHandle, file: string, write: (handle: Access) => void) {
  const handle = await access(folder, file);
  try {
    handle.truncate(0);
    write(handle);
    handle.flush();
  } finally {
    handle.close();
  }
}
const manifestBytes = (manifest: Manifest) => new TextEncoder().encode(JSON.stringify(manifest));

/** T1313: Lightweight in-memory manifest cache to avoid repeated O(N) OPFS directory scans. */
export class OpfsManifestCache {
  private items: Kept[] | null = null;
  private updatedAt = 0;
  private storageRef: unknown = null;
  private readonly ttlMs: number;

  constructor(ttlMs = 5000) {
    this.ttlMs = Math.max(0, ttlMs);
  }

  get(now = Date.now(), storageRef: unknown = null): Kept[] | null {
    if (this.items === null) return null;
    if (storageRef !== this.storageRef) return null;
    if (now - this.updatedAt > this.ttlMs) {
      this.items = null;
      return null;
    }
    return this.items.map((item) => ({ ...item, manifest: { ...item.manifest } }));
  }

  set(items: readonly Kept[], now = Date.now(), storageRef: unknown = null): void {
    this.items = items.map((item) => ({ ...item, manifest: { ...item.manifest } }));
    this.updatedAt = now;
    this.storageRef = storageRef;
  }

  upsert(entry: Kept, now = Date.now()): void {
    if (this.items === null) return;
    const idx = this.items.findIndex((item) => item.name === entry.name);
    const copy: Kept = { ...entry, manifest: { ...entry.manifest } };
    if (idx >= 0) this.items[idx] = copy;
    else this.items.push(copy);
    this.updatedAt = now;
  }

  remove(name: string): void {
    if (this.items === null) return;
    this.items = this.items.filter((item) => item.name !== name);
  }

  invalidate(): void {
    this.items = null;
    this.updatedAt = 0;
    this.storageRef = null;
  }
}

const manifestCache = new OpfsManifestCache(5000);

/** T1313: Explicitly invalidate the lightweight OPFS manifest cache. */
export function invalidateOpfsManifestCache(): void {
  manifestCache.invalidate();
}

async function list() {
  const storageRef = globalThis.navigator?.storage ?? null;
  const cached = manifestCache.get(Date.now(), storageRef);
  if (cached !== null) return cached;

  const found: Kept[] = [];
  const directory = await folders();
  if (!directory) return found;
  for await (const [name, handle] of directory.entries()) {
    if (!isDirectory(handle)) continue;
    try {
      const file = await (await handle.getFileHandle("manifest.json")).getFile();
      const manifest = parseJson(KeptManifestSchema, await file.text());
      if (manifest) found.push({ name, where: "opfs", manifest });
    } catch {
      // no manifest: not finished
    }
  }
  manifestCache.set(found, Date.now(), storageRef);
  return found;
}

async function open(name: string): Promise<Found | undefined> {
  const directory = await folders();
  const folder = await directory?.getDirectoryHandle(name).catch(() => undefined);
  if (!folder) return undefined;
  try {
    const manifest = parseJson(KeptManifestSchema, await (await (await folder.getFileHandle("manifest.json")).getFile()).text());
    if (!manifest) return undefined;
    const file = await (await folder.getFileHandle("model.bin")).getFile();
    if (file.size !== manifest.bytes) return undefined;
    if (typeof file.slice === "function") {
      const check = await verifyCheckpointHeaderAndSize(file, manifest.bytes);
      if (!check.ok) return undefined;
    }
    let headFile: File | undefined;
    if (manifest.head) {
      headFile = await (await folder.getFileHandle("head.bin")).getFile();
      if (headFile.size !== manifest.head.bytes) return undefined;
    }
    return {
      manifest,
      where: "opfs",
      name,
      async *parts(skip = {}) {
        for (let offset = 0; offset < file.size; offset += PART_BYTES) {
          const end = Math.min(offset + PART_BYTES, file.size), range = skip.range;
          yield range && range[0] <= offset && end <= range[1] ? new Uint8Array(end - offset) : new Uint8Array(await file.slice(offset, end).arrayBuffer());
        }
      },
      tokenizer: async () => new Uint8Array(await (await (await folder.getFileHandle("tokenizer.bin")).getFile()).arrayBuffer()),
      head: async () => (headFile ? new Uint8Array(await headFile.arrayBuffer()) : undefined),
    };
  } catch {
    return undefined;  // half there: look in the Cache API, then convert again
  }
}

async function keeping(): Promise<Keep | undefined> {
  if (!opfsWritable()) return undefined;
  const directory = await folders(true);
  return directory ? (name, manifest, slice, tokenizer, signal, head) => keep(directory, name, manifest, slice, tokenizer, signal, head) : undefined;
}
async function keep(directory: FileSystemDirectoryHandle, name: string, manifest: Manifest, slice: Slice, tokenizer: Uint8Array<ArrayBuffer>, signal?: AbortSignal, head?: Uint8Array<ArrayBuffer>) {
  try {
    const folder = await directory.getDirectoryHandle(name, { create: true });
    const entries: [string, (handle: Access) => void][] = [["model.bin", (handle) => {
      for (let offset = 0; offset < manifest.bytes; offset += PART_BYTES) {
        put(handle, slice(offset, Math.min(offset + PART_BYTES, manifest.bytes)), offset);
      }
    }], ["tokenizer.bin", (handle) => put(handle, tokenizer, 0)]];
    if (head) entries.push(["head.bin", (handle) => put(handle, head, 0)]);
    entries.push(["manifest.json", (handle) => put(handle, manifestBytes(manifest), 0)]);
    for (const [file, write] of entries) {
      await written(folder, file, write);
      signal?.throwIfAborted();
    }
    // read back what the browser says it holds now: a write that did not stay is not a kept model
    const held = await (await folder.getFileHandle("model.bin")).getFile();
    const manifestWritten = await (await folder.getFileHandle("manifest.json")).getFile();
    if (held.size !== manifest.bytes || !manifestWritten.size) {
      throw new Error(`the origin private file system holds ${held.size} of ${manifest.bytes} bytes after writing`);
    }
    if (manifest.head) {
      const headHeld = await (await folder.getFileHandle("head.bin")).getFile();
      if (headHeld.size !== manifest.head.bytes) {
        throw new Error(`the origin private file system holds ${headHeld.size} of ${manifest.head.bytes} head bytes after writing`);
      }
    }
    manifestCache.upsert({ name, where: "opfs", manifest });
    return undefined;
  } catch (error) {
    await directory.removeEntry(name, { recursive: true }).catch(() => {});
    if (signal?.aborted) throw error;
    let suggestions: EvictionCandidate[] | undefined;
    if (isQuotaExceededError(error)) {
      const kept = await list().catch((err) => {
        console.warn(`opfs: list kept for LRU suggestion failed (${errorMessage(err)})`);
        const empty: Kept[] = []; return empty;
      });
      suggestions = kept
        .filter((k) => k.name !== name)
        .map((k) => ({ name: k.name, bytes: k.manifest.bytes, saved: k.manifest.saved }));
    }
    return storageRefusedMessage(error, manifest.bytes, suggestions);
  }
}

async function forget(name: string) {
  manifestCache.remove(name);
  await (await folders())?.removeEntry(name, { recursive: true }).catch(() => {});
}

export const opfs: Place = { where: "opfs", list, open, keeping, forget };

/** T156: a conversion kept as it comes, for a model whose weights go to the GPU alone (nothing holds them whole to
 * copy from afterwards, as keep() does): write(offset, bytes) as they come, in any order; finish(kept, tokenizer) writes
 * the tokenizer and the manifest last (a folder without one is rubbish, as keep()'s) and returns why nothing was kept,
 * or undefined; drop() lets go of it. On OPFS alone (a sync access handle): undefined where there is none. Whatever
 * was kept under the name before is removed first (openKept did not find it serving, or there would be no conversion) */
/** T329.2.2: holding(stretch), before the first write: a stretch of the checkpoint the engine reads from the file
 * ([start, end): a table of every layer's inputs, not in the memory). model.bin then stays open past finish(), for
 * read(); close() lets go of it. A conversion that could not be kept may still be read where the stretch was all
 * written before a write failed (whole()): the file is removed once it is let go of. dtype: what it is kept as (its
 * name says it); converter: the version its manifest says (kept.ts's CONVERTER) */
export async function keeper(name: string, dtype: string, converter: number, resume = false) {
  if (!opfsWritable()) return undefined;
  const directory = await folders(true);
  if (!directory) return undefined;
  if (!resume) await directory.removeEntry(name, { recursive: true }).catch(() => {});
  const folder = await directory.getDirectoryHandle(name, { create: true });
  let handle: Access | null = await access(folder, "model.bin");
  let failed: string | null = null, held = 0, rubbish = false, hold: [number, number] | undefined;
  const close = () => {
    const current = handle;
    handle = null;
    current?.close();
  };
  // (T329.2.2: the bytes of the stretch held that were written)
  const within = (offset: number, length: number) => (hold ? Math.max(0, Math.min(offset + length, hold[1]) - Math.max(offset, hold[0])) : 0);
  const whole = () => hold !== undefined && held === hold[1] - hold[0];
  let dropped = false;
  const drop = async () => {
    if (dropped) return;
    dropped = true;
    const current = handle;
    handle = null;
    if (current) {
      try {
        current.truncate(0);
      } catch (err) {
        console.warn(`opfs: drop truncate(${name}) failed (${errorMessage(err)})`);
      }
      try {
        current.close();
      } catch (err) {
        console.warn(`opfs: drop close(${name}) failed (${errorMessage(err)})`);
      }
    }
    await directory.removeEntry(name, { recursive: true }).catch((rmErr) => {
      if (!String(rmErr).includes("NotFoundError")) {
        console.warn(`opfs: drop removeEntry(${name}) failed (${errorMessage(rmErr)})`);
      }
    });
  };
  return {
    dtype,
    holding(stretch: [number, number]) {
      // (T521: told again where the conversion opens again, another tokenizer's try: what the try before wrote is
      // written again, and counted from nothing)
      hold = stretch;
      held = 0;
    },
    write(offset: number, bytes: Uint8Array) {
      if (failed || !handle) return;
      try {
        put(handle, bytes, offset);
        held += within(offset, bytes.length);
      } catch (error) {
        failed = errorMessage(error);  // (the model goes on; it is not kept)
        if (isQuotaExceededError(error) && (!hold || !whole())) {
          try {
            handle.truncate(0);
          } catch (truncErr) {
            console.warn(`opfs: quota rollback truncate(${name}) failed (${errorMessage(truncErr)})`);
          }
          close();
          void directory.removeEntry(name, { recursive: true }).catch((rmErr) => {
            console.warn(`opfs: quota rollback removeEntry(${name}) failed (${errorMessage(rmErr)})`);
          });
        }
      }
    },
    async finish(kept: Conversion, tokenizer: Uint8Array, head?: Uint8Array) {
      const manifest = { ...kept, converter };
      try {
        if (failed) throw new Error(failed);
        if (!handle) throw new Error("the kept checkpoint is closed");
        handle.flush();
        // (T329.2.2: open still where the engine reads the stretch held from it)
        if (!hold) close();
        await written(folder, "tokenizer.bin", (target) => put(target, tokenizer, 0));
        if (head) await written(folder, "head.bin", (target) => put(target, head, 0));
        const size = handle ? handle.getSize() : (await (await folder.getFileHandle("model.bin")).getFile()).size;
        if (size !== manifest.bytes) throw new Error(`the origin private file system holds ${size} of ${manifest.bytes} bytes after writing`);
        await written(folder, "manifest.json", (target) => put(target, manifestBytes(manifest), 0));
        await folder.removeEntry("progress.json").catch((error) => { if (!String(error).includes("NotFoundError")) console.warn(`opfs: progress.json cleanup (${String(error)})`); });
        return undefined;
      } catch (error) {
        // (T329.2.2: a stretch held that was all written is read on: its file goes once it is let go of)
        if (hold && handle && whole()) {
          rubbish = true;
          await folder.removeEntry("manifest.json").catch(() => {});
          await directory.removeEntry(name, { recursive: true }).catch(() => {});
        } else {
          await drop();
        }
        if (isQuotaExceededError(error)) {
          const kept = await list().catch((err) => {
            console.warn(`opfs: list kept for LRU suggestion failed (${errorMessage(err)})`);
            const empty: Kept[] = []; return empty;
          });
          const suggestions = kept
            .filter((k) => k.name !== name)
            .map((k) => ({ name: k.name, bytes: k.manifest.bytes, saved: k.manifest.saved }));
          return storageRefusedMessage(error, manifest.bytes, suggestions);
        }
        return errorMessage(error);
      }
    },
    drop,
    flush() { if (!failed && handle) handle.flush(); },
    pause() { close(); },
    size() { return handle ? handle.getSize() : 0; },
    /** T329.2.2: bytes of the file at at, at once (the handle it is written by, open past finish() where a stretch is
     * held); how many were read */
    read(bytes: Uint8Array, at: number) {
      if (!handle) throw new Error("the kept checkpoint is closed");
      return handle.read(bytes, { at });
    },
    /** T329.2.2: whether every byte of the stretch held was written */
    whole,
    /** T329.2.2: lets go of the file, and of what is left of it where it was not kept */
    async close() {
      close();
      if (rubbish) await directory.removeEntry(name, { recursive: true }).catch(() => {});
    },
  };
}
/** T329.2.2: what reads a kept checkpoint (openKept()'s, of the origin private file system) at once: a sync access
 * handle of its model.bin, the only one its file can have while it is open (close() lets go of it); undefined where
 * it cannot be had (another tab of this site holds it, or the browser has no such handles) */
export async function openRows(name: string): Promise<Reader | undefined> {
  if (!opfsWritable()) return undefined;
  try {
    const directory = await folders();
    if (!directory) return undefined;
    const folder = await directory.getDirectoryHandle(name);
    const file = await folder.getFileHandle("model.bin");
    if (!isWorkerFile(file)) return undefined;
    const handle = trackHandle(await file.createSyncAccessHandle());
    return { read: (bytes, at) => handle.read(bytes, { at }), close: () => handle.close() };
  } catch {
    return undefined;
  }
}

// T1291: unified QuotaExceededError / short-write / disk-full classifier
export function isQuotaExceededError(error: unknown): boolean {
  const raw = errorMessage(error);
  const name = errorName(error, "");
  return name === "QuotaExceededError" || /quota|space|only part of a write|disk full/i.test(raw);
}

// T1291: format oldest cached models to evict so the user can reclaim space after QuotaExceededError
export function formatQuotaEvictionSuggestion(
  candidates: readonly EvictionCandidate[],
  neededBytes: number,
  protect: readonly string[] = [],
): string | null {
  const plan = selectLruEvictions(candidates, Math.max(1, neededBytes), { protect });
  if (plan.evict.length === 0) return null;
  const labels = plan.evict.slice(0, 3).map((c) => `${c.name} (${formatBytesHuman(c.bytes)})`);
  const extra = plan.evict.length > 3 ? ` +${plan.evict.length - 3} more` : "";
  return `free space by removing older cached models: ${labels.join(", ")}${extra}`;
}

// T280, T1291: clear user-facing explanation when the browser refuses storage (with optional LRU eviction hint)
export function storageRefusedMessage(
  error: unknown,
  bytes: number,
  candidates?: readonly EvictionCandidate[],
): string {
  const raw = errorMessage(error);
  if (!isQuotaExceededError(error)) return raw;
  const gb = (bytes / 1e9).toFixed(1);
  const hint = candidates && candidates.length > 0 ? formatQuotaEvictionSuggestion(candidates, bytes) : null;
  const suffix = hint ? `; ${hint}` : "";
  return `not enough browser storage to keep this ${gb} GB model (${raw}); it runs now, and will be fetched again next visit${suffix}`;
}

// T137: partial conversion resume journal in OPFS (progress.json beside model.bin; auto-expired after 30 days)
export const RESUME_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;
const PINNED_COMMIT = /^[0-9a-f]{40}$/i;

export const isPinnedRevision = (revision: string): boolean => typeof revision === "string" && PINNED_COMMIT.test(revision);

/** T1296: Verify partial resume progress metadata and model.bin size (64-bit safe above 4 GiB). */
export function validatePartialProgress(progress: PartialProgress, modelFileSize: number): boolean {
  if (!Number.isSafeInteger(modelFileSize) || modelFileSize <= 0) return false;
  if (!Number.isSafeInteger(progress.begin) || progress.begin < 0) return false;
  if (!Number.isSafeInteger(progress.done) || progress.done < 0) return false;
  if (!Number.isSafeInteger(progress.total) || progress.total <= 0) return false;
  if (progress.done > progress.total) return false;
  if (!Number.isSafeInteger(progress.bytes) || progress.bytes < 0) return false;
  if (progress.bytes > 0 && modelFileSize > progress.bytes) return false;
  return true;
}

export async function findPartial(
  name: string,
  expected: { converter: number; repo: string; revision: string; max_seq_len: number; now?: number },
): Promise<{ progress: PartialProgress; readModel(write: (offset: number, chunk: Uint8Array<ArrayBuffer>) => void): Promise<void> } | undefined> {
  if (!isPinnedRevision(expected.revision)) return undefined;
  const directory = await folders();
  if (!directory) return undefined;
  const folder = await directory.getDirectoryHandle(name).catch((error) => {
    console.warn(`opfs: findPartial(${name}) directory lookup (${String(error)})`);
    return undefined;
  });
  if (!folder) return undefined;
  // If manifest.json exists, it is already complete (not partial)
  if (await folder.getFileHandle("manifest.json").then(() => true, (error) => { if (!String(error).includes("NotFoundError")) console.warn(`opfs: manifest check (${String(error)})`); return false; })) return undefined;
  const cleanupIfUnused = async () => {
    try {
      const h = await access(folder, "model.bin");
      h.close();
      await directory.removeEntry(name, { recursive: true }).catch((error) => {
        console.warn(`opfs: cleanup partial ${name} failed (${String(error)})`);
      });
    } catch (error) {
      console.warn(`opfs: partial ${name} is in use (${String(error)}): leaving it alone`);
    }
  };
  let progress: PartialProgress;
  try {
    const raw = await (await (await folder.getFileHandle("progress.json")).getFile()).text();
    const parsed = parseJson(PartialProgressSchema, raw);
    if (!parsed) throw new Error("invalid progress.json");
    progress = parsed;
  } catch (error) {
    console.warn(`opfs: unreadable progress.json for ${name} (${String(error)}): cleaning up`);
    await cleanupIfUnused();
    return undefined;
  }
  const now = expected.now ?? Date.now();
  const valid =
    progress.converter === expected.converter &&
    progress.repo === expected.repo &&
    progress.revision === expected.revision &&
    progress.max_seq_len === expected.max_seq_len &&
    now - progress.saved <= RESUME_MAX_AGE_MS;
  if (!valid) {
    await cleanupIfUnused();
    return undefined;
  }
  const modelFile = await folder.getFileHandle("model.bin").then((h) => h.getFile(), (error) => { console.warn(`opfs: partial model.bin unreadable (${String(error)})`); return undefined; });
  if (!modelFile || !validatePartialProgress(progress, modelFile.size)) {
    await cleanupIfUnused();
    return undefined;
  }
  return {
    progress,
    async readModel(write) {
      for (let offset = 0; offset < modelFile.size; offset += PART_BYTES) {
        const end = Math.min(offset + PART_BYTES, modelFile.size);
        write(offset, new Uint8Array(await modelFile.slice(offset, end).arrayBuffer()));
      }
    },
  };
}

export async function writePartialProgress(name: string, progress: PartialProgress): Promise<void> {
  if (!opfsWritable()) return;
  const directory = await folders(true);
  if (!directory) return;
  const folder = await directory.getDirectoryHandle(name, { create: true });
  const encoded = new TextEncoder().encode(JSON.stringify(progress));
  try {
    await written(folder, "progress.json", (handle) => put(handle, encoded, 0));
  } catch (error) {
    if (isQuotaExceededError(error)) {
      console.warn(`opfs: writePartialProgress(${name}) quota exceeded; removing partial progress.json (${errorMessage(error)})`);
      await folder.removeEntry("progress.json").catch((rmErr) => {
        console.warn(`opfs: remove partial progress.json(${name}) failed (${errorMessage(rmErr)})`);
      });
      return;
    }
    throw error;
  }
}

export async function pruneExpiredPartials(now = Date.now()): Promise<number> {
  const directory = await folders();
  if (!directory) return 0;
  let removed = 0;
  for await (const [name, handle] of directory.entries()) {
    if (!isDirectory(handle)) continue;
    if (await handle.getFileHandle("manifest.json").then(() => true, (error) => { if (!String(error).includes("NotFoundError")) console.warn(`opfs: manifest check (${String(error)})`); return false; })) continue;
    try {
      const text = await (await (await handle.getFileHandle("progress.json")).getFile()).text();
      const parsed = parseJson(PartialProgressSchema, text);
      if (parsed && now - parsed.saved <= RESUME_MAX_AGE_MS) continue;
    } catch (error) {
      console.warn(`opfs: unreadable partial ${name} (${String(error)}): trying cleanup`);
    }
    try {
      const h = await access(handle, "model.bin");
      h.close();
      await directory.removeEntry(name, { recursive: true }).catch((error) => {
        console.warn(`opfs: prune removeEntry(${name}) failed (${String(error)})`);
      });
      removed += 1;
    } catch (error) {
      console.warn(`opfs: prune ${name} skipped (${String(error)}): locked`);
    }
  }
  return removed;
}

export async function listPartials(now = Date.now()): Promise<{ name: string; where: "opfs"; progress: PartialProgress }[]> {
  const found: { name: string; where: "opfs"; progress: PartialProgress }[] = [];
  const directory = await folders();
  if (!directory) return found;
  for await (const [name, handle] of directory.entries()) {
    if (!isDirectory(handle)) continue;
    if (await handle.getFileHandle("manifest.json").then(() => true, (error) => { if (!String(error).includes("NotFoundError")) console.warn(`opfs: manifest check (${String(error)})`); return false; })) continue;
    try {
      const raw = await (await (await handle.getFileHandle("progress.json")).getFile()).text();
      const progress = parseJson(PartialProgressSchema, raw);
      if (progress && now - progress.saved <= RESUME_MAX_AGE_MS && progress.total > 0) {
        found.push({ name, where: "opfs", progress });
      }
    } catch (error) {
      console.warn(`opfs: listPartials(${name}) skipped (${String(error)})`);
    }
  }
  return found;
}

// ---- T885.3.1: OPFS free-space preflight estimate & LRU auto-eviction for cached models ----

export type OpfsQuotaEstimate = {
  available: number;
  quota: number;
  usage: number;
  sufficient: boolean;
  deficit: number;
  message: string | null;
};

export type EvictionCandidate = {
  name: string;
  bytes: number;
  saved: number;
};

export type EvictionPlan = {
  evict: EvictionCandidate[];
  reclaimedBytes: number;
  remainingDeficit: number;
  sufficientAfterEviction: boolean;
};

const DEFAULT_OPFS_HEADROOM_BYTES = 64 * 1024 * 1024;

function formatBytesHuman(bytes: number): string {
  const gib = 1024 * 1024 * 1024;
  const mib = 1024 * 1024;
  if (bytes >= gib) return `${(bytes / gib).toFixed(2)} GiB`;
  return `${Math.ceil(bytes / mib)} MiB`;
}

/** T885.3.1: Estimate OPFS free space via navigator.storage.estimate() and compute deficit/message. */
export async function estimateOpfsSpace(
  neededBytes: number,
  opts: {
    headroomBytes?: number;
    estimate?: () => Promise<{ quota?: number; usage?: number }>;
  } = {},
): Promise<OpfsQuotaEstimate> {
  const estFn = opts.estimate ?? (typeof navigator !== "undefined" && navigator.storage?.estimate ? () => navigator.storage.estimate() : null);
  if (!estFn) {
    return { available: Infinity, quota: Infinity, usage: 0, sufficient: true, deficit: 0, message: null };
  }
  const raw = await estFn().catch((error) => {
    console.warn(`estimateOpfsSpace failed (${errorMessage(error)})`);
    return { quota: undefined, usage: undefined };
  });
  const quota = typeof raw.quota === "number" && Number.isFinite(raw.quota) ? raw.quota : Infinity;
  const usage = typeof raw.usage === "number" && Number.isFinite(raw.usage) ? raw.usage : 0;
  if (!Number.isFinite(quota)) {
    return { available: Infinity, quota: Infinity, usage, sufficient: true, deficit: 0, message: null };
  }
  const headroom = opts.headroomBytes !== undefined && Number.isFinite(opts.headroomBytes) && opts.headroomBytes >= 0 ? opts.headroomBytes : DEFAULT_OPFS_HEADROOM_BYTES;
  const available = Math.max(0, quota - usage);
  const safeNeeded = Number.isFinite(neededBytes) && neededBytes > 0 ? neededBytes : 0;
  const required = safeNeeded + headroom;
  const deficit = Math.max(0, required - available);
  const sufficient = deficit === 0;
  const message = sufficient
    ? null
    : `OPFS storage short by ${formatBytesHuman(deficit)} (need ${formatBytesHuman(required)}, available ${formatBytesHuman(available)}).`;
  return { available, quota, usage, sufficient, deficit, message };
}

/** T885.3.1: Pick least-recently-saved cached models to evict until deficitBytes is covered. */
export function selectLruEvictions(
  candidates: readonly EvictionCandidate[],
  deficitBytes: number,
  opts: { protect?: readonly string[] } = {},
): EvictionPlan {
  if (!Number.isFinite(deficitBytes) || deficitBytes <= 0) {
    return { evict: [], reclaimedBytes: 0, remainingDeficit: 0, sufficientAfterEviction: true };
  }
  const protectedSet = new Set<string>(opts.protect ?? []);
  const safeSaved = (saved: number) => (Number.isFinite(saved) ? saved : Number.MAX_SAFE_INTEGER);
  const eligible = candidates
    .filter((c) => !protectedSet.has(c.name) && Number.isFinite(c.bytes) && c.bytes > 0)
    .sort((a, b) => safeSaved(a.saved) - safeSaved(b.saved) || b.bytes - a.bytes);
  const evict: EvictionCandidate[] = [];
  let reclaimedBytes = 0;
  for (const item of eligible) {
    if (reclaimedBytes >= deficitBytes) break;
    evict.push(item);
    reclaimedBytes += item.bytes;
  }
  const remainingDeficit = Math.max(0, deficitBytes - reclaimedBytes);
  return {
    evict,
    reclaimedBytes,
    remainingDeficit,
    sufficientAfterEviction: remainingDeficit === 0,
  };
}

/** T885.3.1: Preflight OPFS quota, evict oldest cached models on shortage, and re-check free space. */
export async function ensureOpfsSpace(
  neededBytes: number,
  opts: {
    protect?: readonly string[];
    headroomBytes?: number;
    estimate?: () => Promise<{ quota?: number; usage?: number }>;
    listKept?: () => Promise<readonly EvictionCandidate[]>;
    removeEntry?: (name: string) => Promise<void>;
  } = {},
): Promise<{ ok: boolean; evicted: string[]; reclaimedBytes: number; estimate: OpfsQuotaEstimate }> {
  const initial = await estimateOpfsSpace(neededBytes, opts);
  if (initial.sufficient) {
    return { ok: true, evicted: [], reclaimedBytes: 0, estimate: initial };
  }
  let candidates: readonly EvictionCandidate[] = [];
  try {
    candidates = opts.listKept
      ? await opts.listKept()
      : (await list()).map((k) => ({ name: k.name, bytes: k.manifest.bytes, saved: k.manifest.saved }));
  } catch (listErr) {
    console.warn(`opfs: ensureOpfsSpace listKept failed (${errorMessage(listErr)})`);
  }
  const plan = selectLruEvictions(candidates, initial.deficit, { protect: opts.protect });
  const remove = opts.removeEntry ?? forget;
  const evicted: string[] = [];
  let reclaimedBytes = 0;
  for (const item of plan.evict) {
    try {
      await remove(item.name);
      evicted.push(item.name);
      reclaimedBytes += item.bytes;
    } catch (rmErr) {
      console.warn(`opfs: ensureOpfsSpace removeEntry(${item.name}) failed (${errorMessage(rmErr)})`);
    }
  }
  const after = await estimateOpfsSpace(neededBytes, opts);
  return { ok: after.sufficient, evicted, reclaimedBytes, estimate: after };
}

/** T1291: Cleanly roll back a partial OPFS entry after QuotaExceededError and return LRU eviction suggestions. */
export async function rollbackOnQuotaExceeded(
  name: string,
  neededBytes: number,
  error: unknown,
  opts: {
    removePartial?: (entryName: string) => Promise<void>;
    listKept?: () => Promise<readonly EvictionCandidate[]>;
    protect?: readonly string[];
  } = {},
): Promise<{
  isQuota: boolean;
  rolledBack: boolean;
  suggestedEvictions: EvictionCandidate[];
  message: string;
}> {
  const isQuota = isQuotaExceededError(error);
  const removePartial = opts.removePartial ?? forget;
  let rolledBack = false;
  try {
    await removePartial(name);
    rolledBack = true;
  } catch (rmErr) {
    console.warn(`opfs: rollbackOnQuotaExceeded(${name}) cleanup failed (${errorMessage(rmErr)})`);
  }
  let candidates: readonly EvictionCandidate[] = [];
  try {
    candidates = opts.listKept
      ? await opts.listKept()
      : (await list()).map((k) => ({ name: k.name, bytes: k.manifest.bytes, saved: k.manifest.saved }));
  } catch (listErr) {
    console.warn(`opfs: rollbackOnQuotaExceeded(${name}) listKept failed (${errorMessage(listErr)})`);
  }
  const protect = [...(opts.protect ?? []), name];
  const plan = isQuota ? selectLruEvictions(candidates, Math.max(1, neededBytes), { protect }) : { evict: [] };
  const message = storageRefusedMessage(error, neededBytes, isQuota ? candidates.filter((c) => !protect.includes(c.name)) : undefined);
  return {
    isQuota,
    rolledBack,
    suggestedEvictions: plan.evict,
    message,
  };
}

export interface SliceableCheckpointFile {
  readonly size: number;
  slice(start?: number, end?: number): { arrayBuffer(): Promise<ArrayBuffer> };
}

export interface FastHeaderCheckResult {
  ok: boolean;
  reason?: string;
  format: "llama2c" | "gguf" | "safetensors" | "raw";
  bytesInspected: number;
}

/** T1309: O(1) startup checkpoint verification checking exact size, header magic/structure,
 *  and tail readability without hashing multi-gigabyte model weights. */
export async function verifyCheckpointHeaderAndSize(
  file: SliceableCheckpointFile,
  expectedBytes: number,
): Promise<FastHeaderCheckResult> {
  if (!Number.isFinite(expectedBytes) || expectedBytes <= 0) {
    return { ok: false, reason: "invalid_expected_size", format: "raw", bytesInspected: 0 };
  }
  if (file.size !== expectedBytes) {
    return {
      ok: false,
      reason: `size_mismatch:${file.size}!=${expectedBytes}`,
      format: "raw",
      bytesInspected: 0,
    };
  }

  const headLen = Math.min(64, file.size);
  let head: Uint8Array;
  try {
    head = new Uint8Array(await file.slice(0, headLen).arrayBuffer());
  } catch (err) {
    console.warn(`opfs: checkpoint header read failed (${errorMessage(err)})`);
    return { ok: false, reason: "header_read_failed", format: "raw", bytesInspected: 0 };
  }
  if (head.byteLength !== headLen) {
    return { ok: false, reason: "header_truncated", format: "raw", bytesInspected: head.byteLength };
  }

  // Reject all-zero sparse/uninitialized allocations for non-trivial checkpoints
  if (headLen >= 16) {
    let anyNonZero = false;
    for (let i = 0; i < head.byteLength; i += 1) {
      if (head[i] !== 0) {
        anyNonZero = true;
        break;
      }
    }
    if (!anyNonZero) {
      return { ok: false, reason: "zero_filled_header", format: "raw", bytesInspected: head.byteLength };
    }
  }

  const u32le = (b: Uint8Array, o: number) =>
    (((b[o] ?? 0) | ((b[o + 1] ?? 0) << 8) | ((b[o + 2] ?? 0) << 16) | ((b[o + 3] ?? 0) << 24)) >>> 0);

  let format: "llama2c" | "gguf" | "safetensors" | "raw" = "raw";
  if (head.byteLength >= 4) {
    const magicLe = u32le(head, 0);
    const magicAscii = String.fromCharCode(head[0] ?? 0, head[1] ?? 0, head[2] ?? 0, head[3] ?? 0);
    if (magicAscii === "GGUF") {
      format = "gguf";
      if (head.byteLength >= 8) {
        const version = u32le(head, 4);
        if (version < 1 || version > 10) {
          return { ok: false, reason: `invalid_gguf_version:${version}`, format, bytesInspected: head.byteLength };
        }
      }
    } else if (magicLe === 0x616b3432 || magicAscii === "ak42") {
      format = "llama2c";
    } else if (head.byteLength >= 10 && head[8] === 0x7b) {
      // Safetensors: 8-byte little-endian uint64 JSON header length followed by '{'
      format = "safetensors";
      const low = u32le(head, 0);
      const high = u32le(head, 4);
      const headerJsonLen = high * 0x100000000 + low;
      if (headerJsonLen < 2 || headerJsonLen > file.size - 8) {
        return {
          ok: false,
          reason: `header_length_exceeds_file:${headerJsonLen}`,
          format,
          bytesInspected: head.byteLength,
        };
      }
    }
  }

  // Verify the final 16 bytes are readable to catch truncated backing files in O(1)
  let tailBytes = 0;
  if (file.size > headLen) {
    const tailLen = Math.min(16, file.size - headLen);
    try {
      const tail = new Uint8Array(await file.slice(file.size - tailLen, file.size).arrayBuffer());
      tailBytes = tail.byteLength;
      if (tailBytes !== tailLen) {
        return { ok: false, reason: "tail_truncated", format, bytesInspected: head.byteLength + tailBytes };
      }
    } catch (err) {
      console.warn(`opfs: checkpoint tail read failed (${errorMessage(err)})`);
      return { ok: false, reason: "tail_read_failed", format, bytesInspected: head.byteLength };
    }
  }

  return { ok: true, format, bytesInspected: head.byteLength + tailBytes };
}
