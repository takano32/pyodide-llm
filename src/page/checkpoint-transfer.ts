/**
 * Streaming export & verified import of converted OPFS model checkpoints (T932.1).
 *
 * Binary envelope format ("PLLMX001"):
 *   - Bytes 0..7   : ASCII magic "PLLMX001"
 *   - Bytes 8..11  : uint32 little-endian manifest byte length
 *   - Bytes 12..12+L-1 : UTF-8 JSON manifest
 *   - Remaining    : Raw file payloads concatenated in manifest.files order
 */

export const ARCHIVE_MAGIC = "PLLMX001";
export const ARCHIVE_VERSION = 1;
const MAGIC_BYTES = new TextEncoder().encode(ARCHIVE_MAGIC);
const MAX_MANIFEST_BYTES = 4 * 1024 * 1024; // 4 MiB safety ceiling

export interface ArchiveFileEntry {
  name: string;
  size: number;
  sha256: string;
}

export interface CheckpointArchiveManifest {
  version: number;
  modelId: string;
  converterVersion: number;
  createdAt: string;
  files: ArchiveFileEntry[];
}

export interface TransferProgress {
  phase: "hashing" | "packing" | "verifying" | "writing" | "done";
  completedBytes: number;
  totalBytes: number;
  currentFile?: string;
}

export interface CheckpointStorageAdapter {
  listFiles(modelId: string): Promise<string[]>;
  readFile(modelId: string, fileName: string): Promise<Uint8Array>;
  writeFile(modelId: string, fileName: string, data: Uint8Array): Promise<void>;
  deleteModel(modelId: string): Promise<void>;
}

export interface ExportOptions {
  converterVersion?: number;
  signal?: AbortSignal;
  onProgress?: (progress: TransferProgress) => void;
}

export interface ImportOptions {
  expectedConverterVersion?: number;
  signal?: AbortSignal;
  onProgress?: (progress: TransferProgress) => void;
}

export interface ExportedArchive {
  manifest: CheckpointArchiveManifest;
  bytes: Uint8Array;
}

export interface ImportResult {
  manifest: CheckpointArchiveManifest;
  writtenFiles: string[];
  totalBytes: number;
}

export class CheckpointTransferError extends Error {
  readonly code:
    | "ABORTED"
    | "INVALID_MAGIC"
    | "INVALID_MANIFEST"
    | "VERSION_MISMATCH"
    | "UNSAFE_FILENAME"
    | "SIZE_MISMATCH"
    | "HASH_MISMATCH"
    | "EMPTY_MODEL";

  constructor(
    code:
      | "ABORTED"
      | "INVALID_MAGIC"
      | "INVALID_MANIFEST"
      | "VERSION_MISMATCH"
      | "UNSAFE_FILENAME"
      | "SIZE_MISMATCH"
      | "HASH_MISMATCH"
      | "EMPTY_MODEL",
    message: string,
  ) {
    super(message);
    this.name = "CheckpointTransferError";
    this.code = code;
  }
}

function checkAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new CheckpointTransferError("ABORTED", "Transfer aborted by user");
  }
}

export function isSafeFileName(name: string): boolean {
  if (!name || name.length > 255) return false;
  if (name === "." || name === "..") return false;
  if (name.includes("/") || name.includes("\\") || name.includes("\0")) return false;
  if (name.includes("..")) return false;
  return true;
}

export async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i += 1) {
    const byte = bytes[i];
    if (byte !== undefined) {
      hex += byte.toString(16).padStart(2, "0");
    }
  }
  return hex;
}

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

function isTransferRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseManifest(raw: unknown): CheckpointArchiveManifest {
  if (!isTransferRecord(raw)) {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Manifest must be a JSON object");
  }
  const version = raw.version;
  const modelId = raw.modelId;
  const converterVersion = raw.converterVersion;
  const createdAt = raw.createdAt;
  const filesRaw = raw.files;

  if (typeof version !== "number" || !Number.isInteger(version) || version !== ARCHIVE_VERSION) {
    throw new CheckpointTransferError("VERSION_MISMATCH", `Unsupported archive version: ${String(version)}`);
  }
  if (typeof modelId !== "string" || !isSafeFileName(modelId)) {
    throw new CheckpointTransferError("UNSAFE_FILENAME", `Invalid modelId in manifest: ${String(modelId)}`);
  }
  if (typeof converterVersion !== "number" || !Number.isInteger(converterVersion) || converterVersion < 1) {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Invalid converterVersion in manifest");
  }
  if (typeof createdAt !== "string" || !createdAt) {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Missing createdAt in manifest");
  }
  if (!Array.isArray(filesRaw) || filesRaw.length === 0) {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Manifest files list must be a non-empty array");
  }

  const seen = new Set<string>();
  const files: ArchiveFileEntry[] = [];
  for (const item of filesRaw) {
    if (!isTransferRecord(item)) {
      throw new CheckpointTransferError("INVALID_MANIFEST", "File entry must be an object");
    }
    const name = item.name;
    const size = item.size;
    const sha256 = item.sha256;
    if (typeof name !== "string" || !isSafeFileName(name)) {
      throw new CheckpointTransferError("UNSAFE_FILENAME", `Unsafe file name in manifest: ${String(name)}`);
    }
    if (seen.has(name)) {
      throw new CheckpointTransferError("INVALID_MANIFEST", `Duplicate file entry: ${name}`);
    }
    seen.add(name);
    if (typeof size !== "number" || !Number.isInteger(size) || size < 0) {
      throw new CheckpointTransferError("INVALID_MANIFEST", `Invalid size for ${name}`);
    }
    if (typeof sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sha256)) {
      throw new CheckpointTransferError("INVALID_MANIFEST", `Invalid sha256 for ${name}`);
    }
    files.push({ name, size, sha256 });
  }

  return { version, modelId, converterVersion, createdAt, files };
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
  } catch {
    throw new CheckpointTransferError("INVALID_MANIFEST", "Manifest JSON could not be decoded");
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

export function mountCheckpointTransferUI(): void {
  const exportBtn = document.getElementById("opfs-export-btn");
  const importInput = document.getElementById("opfs-import-file");
  const progressEl = document.getElementById("opfs-transfer-progress");
  const cancelBtn = document.getElementById("opfs-transfer-cancel");
  const statusEl = document.getElementById("opfs-transfer-status");
  const modelSelect = document.getElementById("model");

  if (
    !(exportBtn instanceof HTMLButtonElement) ||
    !(importInput instanceof HTMLInputElement) ||
    !(progressEl instanceof HTMLProgressElement) ||
    !(cancelBtn instanceof HTMLButtonElement) ||
    !statusEl
  ) {
    return;
  }

  let activeController: AbortController | null = null;
  const adapter = createOpfsAdapter();

  const updateProgress = (p: TransferProgress): void => {
    progressEl.hidden = false;
    progressEl.max = Math.max(1, p.totalBytes);
    progressEl.value = p.completedBytes;
    const pct = p.totalBytes > 0 ? Math.round((p.completedBytes / p.totalBytes) * 100) : 100;
    const fileLabel = p.currentFile ? ` (${p.currentFile})` : "";
    statusEl.textContent = `${p.phase}: ${pct}%${fileLabel}`;
  };

  cancelBtn.addEventListener("click", () => {
    if (activeController) {
      activeController.abort();
      statusEl.textContent = "Transfer cancelled.";
    }
  });

  exportBtn.addEventListener("click", () => {
    const modelId = modelSelect instanceof HTMLSelectElement ? modelSelect.value : "";
    if (!modelId) {
      statusEl.textContent = "Select a model to export.";
      return;
    }
    const controller = new AbortController();
    activeController = controller;
    cancelBtn.hidden = false;
    statusEl.textContent = `Exporting ${modelId}...`;

    void exportCheckpointArchive(adapter, modelId, {
      signal: controller.signal,
      onProgress: updateProgress,
    })
      .then(({ bytes }) => {
        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        const blob = new Blob([copy.buffer], { type: "application/octet-stream" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${modelId}.pllmx`;
        a.click();
        URL.revokeObjectURL(url);
        statusEl.textContent = `Exported ${modelId}.pllmx (${bytes.byteLength} B).`;
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = `Export failed: ${msg}`;
      })
      .finally(() => {
        activeController = null;
        cancelBtn.hidden = true;
      });
  });

  importInput.addEventListener("change", () => {
    const file = importInput.files?.[0];
    if (!file) return;
    const controller = new AbortController();
    activeController = controller;
    cancelBtn.hidden = false;
    statusEl.textContent = `Importing ${file.name}...`;

    void file
      .arrayBuffer()
      .then((buf) =>
        importCheckpointArchive(new Uint8Array(buf), adapter, {
          signal: controller.signal,
          onProgress: updateProgress,
        }),
      )
      .then((res) => {
        statusEl.textContent = `Imported ${res.manifest.modelId} (${res.writtenFiles.length} files, ${res.totalBytes} B).`;
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = `Import rejected: ${msg}`;
      })
      .finally(() => {
        activeController = null;
        cancelBtn.hidden = true;
        importInput.value = "";
      });
  });
}
