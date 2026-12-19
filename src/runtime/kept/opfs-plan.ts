// kept/opfs-plan.ts (T3160.2.1): pure OPFS quota estimation, LRU eviction planning, quota error
// classification/messages, partial-resume metadata validation, and O(1) header checks mirrored by
// src/python/engine/memory_opfs_plan.py. Re-exported verbatim by src/runtime/kept/opfs.ts.

import type { PartialProgress } from "./place.ts";

export const errorMessage = (error: unknown): string =>
  error instanceof Error
    ? error.message
    : typeof error === "object" && error !== null && "message" in error && typeof error.message === "string"
      ? error.message
      : String(error);

export const errorName = (error: unknown, fallback = ""): string =>
  error instanceof Error
    ? error.name
    : typeof error === "object" && error !== null && "name" in error && typeof error.name === "string"
      ? error.name
      : fallback;

// T1291: unified QuotaExceededError / short-write / disk-full classifier
export function isQuotaExceededError(error: unknown): boolean {
  const raw = errorMessage(error);
  const name = errorName(error, "");
  return name === "QuotaExceededError" || /quota|space|only part of a write|disk full/i.test(raw);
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

export function formatBytesHuman(bytes: number): string {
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
