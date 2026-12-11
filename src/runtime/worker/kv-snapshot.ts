// worker/kv-snapshot.ts (T910.2.2, T910.2.3): OPFS persistence and automatic version/hash
// invalidation for serialized PKVS prefix KV cache snapshots (system prompts & templates).

export const KV_SNAPSHOT_FOLDER = "kv-snapshots-v1";
export const KV_SNAPSHOT_MAGIC = "PKVS";
export const KV_SNAPSHOT_VERSION = 1;
const SNAPSHOT_EXT = ".pkvs";
const PREFIX_BYTES = 12;

export type KvSnapshotHeader = {
  format_version: number;
  model_version: string;
  tokenizer_hash: string;
  prefix_hash: string;
  n_tokens: number;
  mode: string;
};

export type KvSnapshotMeta = {
  formatVersion: number;
  modelId: string;
  modelVersion: string;
  tokenizerHash: string;
  prefixHash: string;
  nTokens: number;
  mode: string;
  bytes: number;
  fileName: string;
};

export type KvSnapshotExpected = {
  modelVersion: string;
  tokenizerHash: string;
};

type SyncAccessLike = {
  write(bytes: Uint8Array, options: { at: number }): number;
  read(bytes: Uint8Array, options: { at: number }): number;
  truncate(size: number): void;
  flush(): void;
  close(): void;
  getSize(): number;
};

type WritableLike = {
  write(data: Uint8Array<ArrayBuffer>): Promise<void>;
  close(): Promise<void>;
};

export type OpfsFileLike = {
  readonly kind?: string;
  readonly name?: string;
  getFile(): Promise<{ arrayBuffer(): Promise<ArrayBuffer>; size?: number }>;
  createWritable?(): Promise<WritableLike>;
  createSyncAccessHandle?(): Promise<SyncAccessLike>;
};

export type OpfsDirectoryLike = {
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirectoryLike>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileLike>;
  removeEntry(name: string, options?: { recursive?: boolean }): Promise<void>;
  entries?(): AsyncIterableIterator<[string, OpfsFileLike | OpfsDirectoryLike]>;
  keys?(): AsyncIterableIterator<string>;
};

const isSnapshotRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const sanitizeSegment = (raw: string): string =>
  raw.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 96) || "model";

export function snapshotFileName(modelId: string, prefixHash: string): string {
  return `${sanitizeSegment(modelId)}__${sanitizeSegment(prefixHash)}${SNAPSHOT_EXT}`;
}

/** Parse and validate the 12-byte PKVS binary envelope + UTF-8 JSON header. Returns null if malformed. */
export function parseKvSnapshotHeader(bytes: Uint8Array): KvSnapshotHeader | null {
  if (bytes.byteLength < PREFIX_BYTES) return null;
  if (
    bytes[0] !== 0x50 || // P
    bytes[1] !== 0x4b || // K
    bytes[2] !== 0x56 || // V
    bytes[3] !== 0x53 // S
  ) {
    return null;
  }
  const readU32 = (off: number) =>
    (((bytes[off] ?? 0) | ((bytes[off + 1] ?? 0) << 8) | ((bytes[off + 2] ?? 0) << 16) | ((bytes[off + 3] ?? 0) << 24)) >>> 0);
  const version = readU32(4);
  const headerLen = readU32(8);
  if (version !== KV_SNAPSHOT_VERSION || headerLen === 0 || PREFIX_BYTES + headerLen > bytes.byteLength) {
    return null;
  }
  let parsed: unknown;
  try {
    const jsonText = new globalThis.TextDecoder("utf-8", { fatal: true }).decode(
      bytes.subarray(PREFIX_BYTES, PREFIX_BYTES + headerLen),
    );
    parsed = JSON.parse(jsonText);
  } catch {
    return null;
  }
  if (!isSnapshotRecord(parsed)) return null;
  if (
    typeof parsed.format_version !== "number" ||
    typeof parsed.model_version !== "string" ||
    typeof parsed.tokenizer_hash !== "string" ||
    typeof parsed.prefix_hash !== "string" ||
    typeof parsed.n_tokens !== "number" ||
    typeof parsed.mode !== "string"
  ) {
    return null;
  }
  return {
    format_version: parsed.format_version,
    model_version: parsed.model_version,
    tokenizer_hash: parsed.tokenizer_hash,
    prefix_hash: parsed.prefix_hash,
    n_tokens: parsed.n_tokens,
    mode: parsed.mode,
  };
}

async function defaultRoot(): Promise<OpfsDirectoryLike | undefined> {
  if (!globalThis.navigator?.storage?.getDirectory) return undefined;
  try {
    const root: OpfsDirectoryLike = await navigator.storage.getDirectory();
    return root;
  } catch {
    return undefined;
  }
}

async function writeFileBytes(handle: OpfsFileLike, bytes: Uint8Array): Promise<void> {
  if (typeof handle.createSyncAccessHandle === "function") {
    const access = await handle.createSyncAccessHandle();
    try {
      access.truncate(0);
      const written = access.write(bytes, { at: 0 });
      if (written !== bytes.byteLength) {
        throw new Error(`OPFS KV snapshot short write: ${written}/${bytes.byteLength} bytes`);
      }
      access.flush();
    } finally {
      access.close();
    }
    return;
  }
  if (typeof handle.createWritable === "function") {
    const stream = await handle.createWritable();
    try {
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await stream.write(copy);
    } finally {
      await stream.close();
    }
    return;
  }
  throw new Error("OPFS file handle supports neither createSyncAccessHandle nor createWritable");
}

async function readFileBytes(handle: OpfsFileLike): Promise<Uint8Array> {
  if (typeof handle.createSyncAccessHandle === "function") {
    const access = await handle.createSyncAccessHandle();
    try {
      const size = access.getSize();
      const out = new Uint8Array(size);
      if (size > 0) access.read(out, { at: 0 });
      return out;
    } finally {
      access.close();
    }
  }
  const file = await handle.getFile();
  return new Uint8Array(await file.arrayBuffer());
}

async function listFileNames(dir: OpfsDirectoryLike): Promise<string[]> {
  const names: string[] = [];
  if (typeof dir.keys === "function") {
    for await (const name of dir.keys()) names.push(name);
    return names;
  }
  if (typeof dir.entries === "function") {
    for await (const [name] of dir.entries()) names.push(name);
    return names;
  }
  return names;
}

export class KvSnapshotStore {
  private readonly rootProvider: () => Promise<OpfsDirectoryLike | undefined>;

  constructor(rootProvider: () => Promise<OpfsDirectoryLike | undefined> = defaultRoot) {
    this.rootProvider = rootProvider;
  }

  private async folder(create: boolean): Promise<OpfsDirectoryLike | undefined> {
    const root = await this.rootProvider();
    if (!root) return undefined;
    try {
      return await root.getDirectoryHandle(KV_SNAPSHOT_FOLDER, { create });
    } catch {
      return undefined;
    }
  }

  /** T910.2.2: persist a serialized PKVS snapshot for `modelId` into OPFS. */
  async save(modelId: string, bytes: Uint8Array): Promise<KvSnapshotMeta> {
    const header = parseKvSnapshotHeader(bytes);
    if (!header) {
      throw new Error("Invalid PKVS KV snapshot header");
    }
    const dir = await this.folder(true);
    if (!dir) {
      throw new Error("OPFS storage is unavailable for KV snapshots");
    }
    const fileName = snapshotFileName(modelId, header.prefix_hash);
    const file = await dir.getFileHandle(fileName, { create: true });
    await writeFileBytes(file, bytes);
    return {
      formatVersion: header.format_version,
      modelId,
      modelVersion: header.model_version,
      tokenizerHash: header.tokenizer_hash,
      prefixHash: header.prefix_hash,
      nTokens: header.n_tokens,
      mode: header.mode,
      bytes: bytes.byteLength,
      fileName,
    };
  }

  /** T910.2.2 & T910.2.3: load a snapshot if valid; auto-delete and return null if stale or corrupt. */
  async load(modelId: string, prefixHash: string, expected: KvSnapshotExpected): Promise<Uint8Array | null> {
    const dir = await this.folder(false);
    if (!dir) return null;
    const fileName = snapshotFileName(modelId, prefixHash);
    let handle: OpfsFileLike;
    try {
      handle = await dir.getFileHandle(fileName, { create: false });
    } catch {
      return null;
    }
    let bytes: Uint8Array;
    try {
      bytes = await readFileBytes(handle);
    } catch (error) {
      console.warn(`kv-snapshot: corrupt snapshot read failed (${String(error)}): discarding snapshot`);
      await dir.removeEntry(fileName).catch(() => undefined);
      return null;
    }
    const header = parseKvSnapshotHeader(bytes);
    const matches =
      header !== null &&
      header.model_version === expected.modelVersion &&
      header.tokenizer_hash === expected.tokenizerHash &&
      header.prefix_hash === prefixHash;
    if (!matches) {
      await dir.removeEntry(fileName).catch(() => undefined);
      return null;
    }
    return bytes;
  }

  /** T910.2.3: delete all snapshots for `modelId` whose model_version or tokenizer_hash is stale. */
  async invalidateStale(modelId: string, active: KvSnapshotExpected): Promise<string[]> {
    const dir = await this.folder(false);
    if (!dir) return [];
    const prefix = `${sanitizeSegment(modelId)}__`;
    const names = await listFileNames(dir);
    const removed: string[] = [];
    for (const fileName of names) {
      if (!fileName.startsWith(prefix) || !fileName.endsWith(SNAPSHOT_EXT)) continue;
      let stale = true;
      try {
        const handle = await dir.getFileHandle(fileName, { create: false });
        const bytes = await readFileBytes(handle);
        const header = parseKvSnapshotHeader(bytes);
        stale =
          header === null ||
          header.model_version !== active.modelVersion ||
          header.tokenizer_hash !== active.tokenizerHash;
      } catch (error) {
        console.warn(`kv-snapshot: unreadable snapshot header (${String(error)}): marking snapshot stale`);
        stale = true;
      }
      if (stale) {
        await dir.removeEntry(fileName).catch(() => undefined);
        removed.push(fileName);
      }
    }
    return removed;
  }

  /** List stored KV snapshot metadata (optionally filtered to `modelId`). */
  async list(modelId?: string): Promise<KvSnapshotMeta[]> {
    const dir = await this.folder(false);
    if (!dir) return [];
    const prefix = modelId === undefined ? undefined : `${sanitizeSegment(modelId)}__`;
    const names = await listFileNames(dir);
    const out: KvSnapshotMeta[] = [];
    for (const fileName of names) {
      if (!fileName.endsWith(SNAPSHOT_EXT)) continue;
      if (prefix !== undefined && !fileName.startsWith(prefix)) continue;
      try {
        const handle = await dir.getFileHandle(fileName, { create: false });
        const bytes = await readFileBytes(handle);
        const header = parseKvSnapshotHeader(bytes);
        if (!header) continue;
        const sep = fileName.indexOf("__");
        const parsedModel = sep > 0 ? fileName.slice(0, sep) : "";
        out.push({
          formatVersion: header.format_version,
          modelId: modelId ?? parsedModel,
          modelVersion: header.model_version,
          tokenizerHash: header.tokenizer_hash,
          prefixHash: header.prefix_hash,
          nTokens: header.n_tokens,
          mode: header.mode,
          bytes: bytes.byteLength,
          fileName,
        });
      } catch (error) {
        console.warn(`kv-snapshot: skipped unreadable snapshot entry (${String(error)}): continuing list`);
      }
    }
    return out;
  }

  async remove(modelId: string, prefixHash: string): Promise<boolean> {
    const dir = await this.folder(false);
    if (!dir) return false;
    const fileName = snapshotFileName(modelId, prefixHash);
    try {
      await dir.removeEntry(fileName);
      return true;
    } catch {
      return false;
    }
  }

  async clear(modelId?: string): Promise<number> {
    const dir = await this.folder(false);
    if (!dir) return 0;
    const prefix = modelId === undefined ? undefined : `${sanitizeSegment(modelId)}__`;
    const names = await listFileNames(dir);
    let count = 0;
    for (const fileName of names) {
      if (!fileName.endsWith(SNAPSHOT_EXT)) continue;
      if (prefix !== undefined && !fileName.startsWith(prefix)) continue;
      try {
        await dir.removeEntry(fileName);
        count += 1;
      } catch {
        // Ignore missing entries
      }
    }
    return count;
  }
}

export const kvSnapshotStore = new KvSnapshotStore();
