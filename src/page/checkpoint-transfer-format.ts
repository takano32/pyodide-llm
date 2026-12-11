/**
 * Binary envelope types, filename safety, SHA-256 hashing, and manifest validation
 * for OPFS checkpoint transfer (T932.1 / T1294).
 */

export const ARCHIVE_MAGIC = "PLLMX001";
export const ARCHIVE_VERSION = 1;
export const MAGIC_BYTES = new TextEncoder().encode(ARCHIVE_MAGIC);
export const MAX_MANIFEST_BYTES = 4 * 1024 * 1024; // 4 MiB safety ceiling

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

export type CheckpointTransferErrorCode =
  | "ABORTED"
  | "INVALID_MAGIC"
  | "INVALID_MANIFEST"
  | "VERSION_MISMATCH"
  | "UNSAFE_FILENAME"
  | "SIZE_MISMATCH"
  | "HASH_MISMATCH"
  | "EMPTY_MODEL";

export class CheckpointTransferError extends Error {
  readonly code: CheckpointTransferErrorCode;

  constructor(code: CheckpointTransferErrorCode, message: string) {
    super(message);
    this.name = "CheckpointTransferError";
    this.code = code;
  }
}

export function checkAborted(signal?: AbortSignal): void {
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

export function isTransferRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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

export function parseManifest(raw: unknown): CheckpointArchiveManifest {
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
