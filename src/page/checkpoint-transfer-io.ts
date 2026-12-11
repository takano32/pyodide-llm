/**
 * Streaming export, verified import, and memory/OPFS storage adapters
 * for converted model checkpoints (T932.1 / T1294).
 */

import {
  ARCHIVE_VERSION,
  type ArchiveFileEntry,
  type CheckpointArchiveManifest,
  type CheckpointStorageAdapter,
  CheckpointTransferError,
  type ExportOptions,
  type ExportedArchive,
  type ImportOptions,
  type ImportResult,
  MAGIC_BYTES,
  MAX_MANIFEST_BYTES,
  checkAborted,
  isSafeFileName,
  isTransferRecord,
  parseManifest,
  sha256Hex,
} from "./checkpoint-transfer-format.ts";

export async function exportCheckpointArchive(
  storage: CheckpointStorageAdapter,
  modelId: string,
  options: ExportOptions = {},
): Promise<ExportedArchive> {
  checkAborted(options.signal);
  if (!isSafeFileName(modelId)) {
    throw new CheckpointTransferError("UNSAFE_FILENAME", `Invalid model ID: ${modelId}`);
  }
  const names = (await storage.listFiles(modelId)).slice().sort();
  if (names.length === 0) {
    throw new CheckpointTransferError("EMPTY_MODEL", `No checkpoint files found for ${modelId}`);
  }

  const payloads: { name: string; data: Uint8Array }[] = [];
  let totalBytes = 0;
  for (const name of names) {
    checkAborted(options.signal);
    if (!isSafeFileName(name)) {
      throw new CheckpointTransferError("UNSAFE_FILENAME", `Unsafe file name: ${name}`);
    }
    const data = await storage.readFile(modelId, name);
    payloads.push({ name, data });
    totalBytes += data.byteLength;
  }

  const files: ArchiveFileEntry[] = [];
  let completedBytes = 0;
  for (const item of payloads) {
    checkAborted(options.signal);
    options.onProgress?.({
      phase: "hashing",
      completedBytes,
      totalBytes,
      currentFile: item.name,
    });
    const hash = await sha256Hex(item.data);
    files.push({ name: item.name, size: item.data.byteLength, sha256: hash });
    completedBytes += item.data.byteLength;
  }

  const manifest: CheckpointArchiveManifest = {
    version: ARCHIVE_VERSION,
    modelId,
    converterVersion: options.converterVersion ?? 1,
    createdAt: new Date().toISOString(),
    files,
  };

  const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest));
  if (manifestBytes.byteLength > MAX_MANIFEST_BYTES) {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Manifest exceeds size ceiling");
  }

  const headerSize = MAGIC_BYTES.byteLength + 4 + manifestBytes.byteLength;
  const output = new Uint8Array(headerSize + totalBytes);
  output.set(MAGIC_BYTES, 0);
  const view = new DataView(output.buffer, output.byteOffset, output.byteLength);
  view.setUint32(MAGIC_BYTES.byteLength, manifestBytes.byteLength, true);
  output.set(manifestBytes, MAGIC_BYTES.byteLength + 4);

  let offset = headerSize;
  let packedBytes = 0;
  for (const item of payloads) {
    checkAborted(options.signal);
    options.onProgress?.({
      phase: "packing",
      completedBytes: packedBytes,
      totalBytes,
      currentFile: item.name,
    });
    output.set(item.data, offset);
    offset += item.data.byteLength;
    packedBytes += item.data.byteLength;
  }

  options.onProgress?.({
    phase: "done",
    completedBytes: totalBytes,
    totalBytes,
  });

  return { manifest, bytes: output };
}

export async function importCheckpointArchive(
  archiveBytes: Uint8Array,
  target: CheckpointStorageAdapter,
  options: ImportOptions = {},
): Promise<ImportResult> {
  checkAborted(options.signal);
  if (archiveBytes.byteLength < MAGIC_BYTES.byteLength + 4) {
    throw new CheckpointTransferError("INVALID_MAGIC", "Archive is truncated before header");
  }
  for (let i = 0; i < MAGIC_BYTES.byteLength; i += 1) {
    if (archiveBytes[i] !== MAGIC_BYTES[i]) {
      throw new CheckpointTransferError("INVALID_MAGIC", "Archive magic header mismatch");
    }
  }

  const view = new DataView(archiveBytes.buffer, archiveBytes.byteOffset, archiveBytes.byteLength);
  const manifestLen = view.getUint32(MAGIC_BYTES.byteLength, true);
  if (manifestLen === 0 || manifestLen > MAX_MANIFEST_BYTES) {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Manifest length out of bounds");
  }
  const dataStart = MAGIC_BYTES.byteLength + 4 + manifestLen;
  if (dataStart > archiveBytes.byteLength) {
    throw new CheckpointTransferError("SIZE_MISMATCH", "Archive is truncated inside manifest");
  }

  let parsedRaw: unknown;
  try {
    const manifestJson = new TextDecoder("utf-8", { fatal: true }).decode(
      archiveBytes.subarray(MAGIC_BYTES.byteLength + 4, dataStart),
    );
    parsedRaw = JSON.parse(manifestJson);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new CheckpointTransferError("INVALID_MANIFEST", `Manifest JSON could not be decoded: ${detail}`);
  }

  const manifest = parseManifest(parsedRaw);
  if (
    options.expectedConverterVersion !== undefined &&
    manifest.converterVersion !== options.expectedConverterVersion
  ) {
    throw new CheckpointTransferError(
      "VERSION_MISMATCH",
      `Converter version mismatch: archive=${manifest.converterVersion}, expected=${options.expectedConverterVersion}`,
    );
  }

  let expectedPayloadBytes = 0;
  for (const entry of manifest.files) {
    expectedPayloadBytes += entry.size;
  }
  const actualPayloadBytes = archiveBytes.byteLength - dataStart;
  if (actualPayloadBytes !== expectedPayloadBytes) {
    throw new CheckpointTransferError(
      "SIZE_MISMATCH",
      `Payload byte length mismatch: expected ${expectedPayloadBytes}, got ${actualPayloadBytes}`,
    );
  }

  // Phase 1: Verify every file hash BEFORE writing a single byte to target storage.
  const verified: { name: string; data: Uint8Array }[] = [];
  let cursor = dataStart;
  let verifiedBytes = 0;
  for (const entry of manifest.files) {
    checkAborted(options.signal);
    options.onProgress?.({
      phase: "verifying",
      completedBytes: verifiedBytes,
      totalBytes: expectedPayloadBytes,
      currentFile: entry.name,
    });
    const slice = archiveBytes.subarray(cursor, cursor + entry.size);
    const actualHash = await sha256Hex(slice);
    if (actualHash !== entry.sha256) {
      throw new CheckpointTransferError(
        "HASH_MISMATCH",
        `SHA-256 mismatch for ${entry.name}: expected ${entry.sha256}, got ${actualHash}`,
      );
    }
    const copy = new Uint8Array(entry.size);
    copy.set(slice);
    verified.push({ name: entry.name, data: copy });
    cursor += entry.size;
    verifiedBytes += entry.size;
  }

  // Phase 2: Commit verified files to target storage.
  let writtenBytes = 0;
  const writtenFiles: string[] = [];
  for (const item of verified) {
    checkAborted(options.signal);
    options.onProgress?.({
      phase: "writing",
      completedBytes: writtenBytes,
      totalBytes: expectedPayloadBytes,
      currentFile: item.name,
    });
    await target.writeFile(manifest.modelId, item.name, item.data);
    writtenFiles.push(item.name);
    writtenBytes += item.data.byteLength;
  }

  options.onProgress?.({
    phase: "done",
    completedBytes: expectedPayloadBytes,
    totalBytes: expectedPayloadBytes,
  });

  return {
    manifest,
    writtenFiles,
    totalBytes: expectedPayloadBytes,
  };
}

export function createMemoryAdapter(): CheckpointStorageAdapter {
  const store = new Map<string, Map<string, Uint8Array>>();

  return {
    async listFiles(modelId: string): Promise<string[]> {
      const dir = store.get(modelId);
      return dir ? Array.from(dir.keys()).sort() : [];
    },
    async readFile(modelId: string, fileName: string): Promise<Uint8Array> {
      const dir = store.get(modelId);
      const data = dir?.get(fileName);
      if (!data) {
        throw new Error(`File not found: ${modelId}/${fileName}`);
      }
      const copy = new Uint8Array(data.byteLength);
      copy.set(data);
      return copy;
    },
    async writeFile(modelId: string, fileName: string, data: Uint8Array): Promise<void> {
      let dir = store.get(modelId);
      if (!dir) {
        dir = new Map<string, Uint8Array>();
        store.set(modelId, dir);
      }
      const copy = new Uint8Array(data.byteLength);
      copy.set(data);
      dir.set(fileName, copy);
    },
    async deleteModel(modelId: string): Promise<void> {
      store.delete(modelId);
    },
  };
}

async function getOpfsRoot(): Promise<FileSystemDirectoryHandle> {
  if (typeof navigator === "undefined" || !navigator.storage || typeof navigator.storage.getDirectory !== "function") {
    throw new Error("OPFS is not available in this browser");
  }
  return navigator.storage.getDirectory();
}

export function createOpfsAdapter(): CheckpointStorageAdapter {
  return {
    async listFiles(modelId: string): Promise<string[]> {
      const root = await getOpfsRoot();
      const dir = await root.getDirectoryHandle(modelId, { create: false });
      const names: string[] = [];
      const entriesFn = Reflect.get(dir, "entries");
      if (typeof entriesFn === "function") {
        const iter: unknown = Reflect.apply(entriesFn, dir, []);
        if (iter && typeof iter === "object") {
          const nextFn = Reflect.get(iter, "next");
          if (typeof nextFn === "function") {
            for (;;) {
              const step: unknown = await Reflect.apply(nextFn, iter, []);
              if (!isTransferRecord(step) || step.done === true) break;
              const pair = step.value;
              if (Array.isArray(pair) && typeof pair[0] === "string") {
                const handle = pair[1];
                if (handle && typeof handle === "object" && Reflect.get(handle, "kind") === "file") {
                  names.push(pair[0]);
                }
              }
            }
          }
        }
      }
      return names.sort();
    },
    async readFile(modelId: string, fileName: string): Promise<Uint8Array> {
      const root = await getOpfsRoot();
      const dir = await root.getDirectoryHandle(modelId, { create: false });
      const handle = await dir.getFileHandle(fileName, { create: false });
      const file = await handle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    },
    async writeFile(modelId: string, fileName: string, data: Uint8Array): Promise<void> {
      const root = await getOpfsRoot();
      const dir = await root.getDirectoryHandle(modelId, { create: true });
      const handle = await dir.getFileHandle(fileName, { create: true });
      const writable = await handle.createWritable();
      try {
        const copy = new Uint8Array(data.byteLength);
        copy.set(data);
        await writable.write(copy);
      } finally {
        await writable.close();
      }
    },
    async deleteModel(modelId: string): Promise<void> {
      const root = await getOpfsRoot();
      await root.removeEntry(modelId, { recursive: true });
    },
  };
}
