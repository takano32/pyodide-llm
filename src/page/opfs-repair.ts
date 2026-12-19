// src/page/opfs-repair.ts (T931.1.2, T931.1.3): OPFS incomplete/orphan cache GC & repair UI.
import { getDomElement } from "./dom-registry.ts";
// Uses withOpfsGcLock (T943) so garbage collection never races concurrent writes or tabs.

import { type LockOptions, withOpfsGcLock } from "./multitab-locks.ts";

export const CURRENT_MANIFEST_VERSION = 1;
const ORPHAN_SUFFIXES = [".tmp", ".part", ".incomplete", ".lock"] as const;

export interface OpfsManifest {
  version: number;
  chunks: number;
  total_bytes: number;
  prefix?: string;
  files?: string[];
  file_sizes?: Record<string, number>;
}

export interface OpfsModelEntry {
  manifest: OpfsManifest | null;
  files: Record<string, number>;
}

export interface BrokenModelReport {
  modelId: string;
  status: "incomplete" | "corrupt" | "version_mismatch";
  missingChunks: string[];
  orphanFiles: string[];
  reason: string;
}

export interface OpfsGcPlan {
  healthyModels: string[];
  brokenModels: BrokenModelReport[];
  deletePaths: string[];
  reclaimableBytes: number;
}

export interface OpfsGcStore {
  listEntries(): Promise<{
    modelDirs: Record<string, OpfsModelEntry>;
    rootFiles?: Record<string, number>;
  }>;
  deletePath(path: string): Promise<void>;
}

export interface OpfsGcDeleteFailure {
  path: string;
  error: string;
}

export interface OpfsGcOutcome {
  deletedPaths: string[];
  failedDeletes: OpfsGcDeleteFailure[];
  reclaimedBytes: number;
  healthyModels: string[];
  brokenModels: BrokenModelReport[];
}

function isOrphanName(name: string): boolean {
  return ORPHAN_SUFFIXES.some((suffix) => name.endsWith(suffix));
}

/** Plan safe OPFS GC: preserves healthy models, marks stray orphans and broken checkpoints */
export function planOpfsGcClient(
  modelDirs: Record<string, OpfsModelEntry>,
  rootFiles: Record<string, number> = {},
  expectedVersion = CURRENT_MANIFEST_VERSION,
): OpfsGcPlan {
  const healthyModels: string[] = [];
  const brokenModels: BrokenModelReport[] = [];
  const deletePaths: string[] = [];
  let reclaimableBytes = 0;

  for (const modelId of Object.keys(modelDirs).sort()) {
    const entry = modelDirs[modelId];
    const files = entry.files;
    const manifest = entry.manifest;

    if (!manifest) {
      brokenModels.push({
        modelId,
        status: "incomplete",
        missingChunks: [],
        orphanFiles: Object.keys(files).sort(),
        reason: "Missing or unreadable manifest",
      });
      for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
        deletePaths.push(`${modelId}/${fname}`);
        reclaimableBytes += Math.max(0, fsize);
      }
      continue;
    }

    if (manifest.version !== expectedVersion) {
      brokenModels.push({
        modelId,
        status: "version_mismatch",
        missingChunks: [],
        orphanFiles: Object.keys(files).sort(),
        reason: `Manifest version ${manifest.version} != expected ${expectedVersion}`,
      });
      for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
        deletePaths.push(`${modelId}/${fname}`);
        reclaimableBytes += Math.max(0, fsize);
      }
      continue;
    }

    const expectedNames =
      manifest.files && manifest.files.length > 0
        ? manifest.files
        : Array.from(
            { length: Math.max(0, manifest.chunks) },
            (_, i) => `${manifest.prefix ?? "chunk"}.${String(i).padStart(3, "0")}`,
          );

    if (expectedNames.length === 0) {
      brokenModels.push({
        modelId,
        status: "corrupt",
        missingChunks: [],
        orphanFiles: Object.keys(files).sort(),
        reason: "Manifest declares zero chunks",
      });
      for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
        deletePaths.push(`${modelId}/${fname}`);
        reclaimableBytes += Math.max(0, fsize);
      }
      continue;
    }

    const expectedSet = new Set(expectedNames);
    const missingChunks = expectedNames.filter((name) => !(name in files));
    const orphanFiles = Object.keys(files)
      .filter((name) => !expectedSet.has(name) && name !== "manifest.json")
      .sort();
    const presentBytes = expectedNames.reduce(
      (sum, name) => sum + (name in files ? Math.max(0, files[name]) : 0),
      0,
    );

    if (missingChunks.length > 0) {
      brokenModels.push({
        modelId,
        status: "incomplete",
        missingChunks,
        orphanFiles,
        reason: `Missing ${missingChunks.length} of ${expectedNames.length} chunks`,
      });
      for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
        deletePaths.push(`${modelId}/${fname}`);
        reclaimableBytes += Math.max(0, fsize);
      }
      continue;
    }

    const zeroChunks = expectedNames.filter((name) => (files[name] ?? 0) <= 0);
    if (zeroChunks.length > 0) {
      brokenModels.push({
        modelId,
        status: "corrupt",
        missingChunks: [],
        orphanFiles,
        reason: `Zero-byte chunk(s) detected: ${zeroChunks.join(", ")}`,
      });
      for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
        deletePaths.push(`${modelId}/${fname}`);
        reclaimableBytes += Math.max(0, fsize);
      }
      continue;
    }

    if (manifest.file_sizes) {
      const fileSizes = manifest.file_sizes;
      const mismatched = expectedNames.filter(
        (name) => name in fileSizes && files[name] !== fileSizes[name],
      );
      if (mismatched.length > 0) {
        brokenModels.push({
          modelId,
          status: "corrupt",
          missingChunks: [],
          orphanFiles,
          reason: `Chunk size mismatch for: ${mismatched.join(", ")}`,
        });
        for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
          deletePaths.push(`${modelId}/${fname}`);
          reclaimableBytes += Math.max(0, fsize);
        }
        continue;
      }
    }

    if (manifest.total_bytes > 0 && presentBytes !== manifest.total_bytes) {
      brokenModels.push({
        modelId,
        status: "corrupt",
        missingChunks: [],
        orphanFiles,
        reason: `Total bytes ${presentBytes} != expected ${manifest.total_bytes}`,
      });
      for (const [fname, fsize] of Object.entries(files).sort(([a], [b]) => a.localeCompare(b))) {
        deletePaths.push(`${modelId}/${fname}`);
        reclaimableBytes += Math.max(0, fsize);
      }
      continue;
    }

    healthyModels.push(modelId);
    for (const orphan of orphanFiles) {
      deletePaths.push(`${modelId}/${orphan}`);
      reclaimableBytes += Math.max(0, files[orphan] ?? 0);
    }
  }

  for (const [fname, fsize] of Object.entries(rootFiles).sort(([a], [b]) => a.localeCompare(b))) {
    if (isOrphanName(fname)) {
      deletePaths.push(fname);
      reclaimableBytes += Math.max(0, fsize);
    }
  }

  return { healthyModels, brokenModels, deletePaths, reclaimableBytes };
}

/** T931.1.2: Execute safe OPFS GC under OPFS_GC_LOCK */
function lookupPathBytes(
  path: string,
  modelDirs: Record<string, OpfsModelEntry>,
  rootFiles: Record<string, number>,
): number {
  const slash = path.indexOf("/");
  if (slash < 0) return Math.max(0, rootFiles[path] ?? 0);
  const modelId = path.slice(0, slash);
  const fname = path.slice(slash + 1);
  return Math.max(0, modelDirs[modelId]?.files[fname] ?? 0);
}

export function runSafeOpfsGc(
  store: OpfsGcStore,
  lockOptions?: LockOptions,
): Promise<OpfsGcOutcome> {
  return withOpfsGcLock(async () => {
    const { modelDirs, rootFiles } = await store.listEntries();
    const roots = rootFiles ?? {};
    const plan = planOpfsGcClient(modelDirs, roots);
    const deletedPaths: string[] = [];
    const failedDeletes: OpfsGcDeleteFailure[] = [];
    let reclaimedBytes = 0;
    for (const path of plan.deletePaths) {
      try {
        await store.deletePath(path);
        deletedPaths.push(path);
        reclaimedBytes += lookupPathBytes(path, modelDirs, roots);
      } catch (err) {
        failedDeletes.push({
          path,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
    return {
      deletedPaths,
      failedDeletes,
      reclaimedBytes,
      healthyModels: plan.healthyModels,
      brokenModels: plan.brokenModels,
    };
  }, lockOptions);
}

/** T931.1.3: Controller for broken-cache repair -> one-click refetch UI flow */
export class OpfsRepairController {
  private lastBroken: BrokenModelReport[] = [];

  getBrokenModels(): BrokenModelReport[] {
    return [...this.lastBroken];
  }

  async repair(store: OpfsGcStore, lockOptions?: LockOptions): Promise<OpfsGcOutcome> {
    const outcome = await runSafeOpfsGc(store, lockOptions);
    this.lastBroken = outcome.brokenModels;
    return outcome;
  }

  async refetchBroken(
    refetchFn: (modelId: string) => Promise<void> | void,
  ): Promise<string[]> {
    const targets = this.lastBroken.map((item) => item.modelId);
    const completed: string[] = [];
    for (const id of targets) {
      await refetchFn(id);
      completed.push(id);
      this.lastBroken = this.lastBroken.filter((item) => item.modelId !== id);
    }
    return completed;
  }
}

export function formatBytesCompact(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

/** Mount OPFS broken-cache repair -> one-click refetch buttons when present in DOM */
export function mountOpfsRepairUI(
  onRepair?: () => Promise<OpfsGcOutcome>,
  onRefetch?: (modelId: string) => Promise<void> | void,
): OpfsRepairController {
  const controller = new OpfsRepairController();
  if (typeof document === "undefined") return controller;
  const repairBtn = getDomElement("opfs-repair-btn");
  const refetchBtn = getDomElement("opfs-refetch-btn");
  const bannerText = getDomElement("storage-banner-text");

  if (repairBtn instanceof HTMLButtonElement && onRepair) {
    repairBtn.addEventListener("click", () => {
      repairBtn.disabled = true;
      void onRepair()
        .then((outcome) => {
          if (bannerText) {
            bannerText.textContent =
              outcome.deletedPaths.length > 0
                ? `Reclaimed ${formatBytesCompact(outcome.reclaimedBytes)} (${outcome.deletedPaths.length} files).`
                : "OPFS cache is healthy.";
          }
          if (refetchBtn instanceof HTMLButtonElement) {
            refetchBtn.hidden = outcome.brokenModels.length === 0;
          }
        })
        .finally(() => {
          repairBtn.disabled = false;
        });
    });
  }

  if (refetchBtn instanceof HTMLButtonElement && onRefetch) {
    refetchBtn.addEventListener("click", () => {
      refetchBtn.disabled = true;
      void controller
        .refetchBroken(onRefetch)
        .then(() => {
          refetchBtn.hidden = true;
        })
        .finally(() => {
          refetchBtn.disabled = false;
        });
    });
  }

  return controller;
}

// T1799: OPFS write-lock wait timeout, AbortSignal cancellation, and retryable UI state controller.

export const DEFAULT_OPFS_LOCK_TIMEOUT_MS = 10_000;

export interface OpfsLockWaitOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
  onTimeout?: (elapsedMs: number) => void;
}

export type OpfsLockWaitResult<T> =
  | { status: "acquired"; value: T; elapsedMs: number; retryable: false }
  | { status: "timeout"; elapsedMs: number; retryable: true; reason: string }
  | { status: "cancelled"; elapsedMs: number; retryable: true; reason: string };

export type OpfsLockUiPhase = "idle" | "waiting" | "acquired" | "timeout" | "cancelled" | "error";

export interface OpfsLockUiSnapshot {
  phase: OpfsLockUiPhase;
  attempts: number;
  canCancel: boolean;
  canRetry: boolean;
  lastReason: string | null;
}

/**
 * Wait for an OPFS write-lock acquisition with an explicit timeout and AbortSignal cancellation.
 * Guarantees timer and abort-listener disposal on every exit path (acquired, timeout, cancelled, or error).
 */
export function waitForOpfsLockWithTimeout<T>(
  acquire: (signal: AbortSignal) => Promise<T>,
  options: OpfsLockWaitOptions = {},
): Promise<OpfsLockWaitResult<T>> {
  if (typeof acquire !== "function") {
    return Promise.reject(new Error("acquire must be a function"));
  }
  const timeoutMs = options.timeoutMs ?? DEFAULT_OPFS_LOCK_TIMEOUT_MS;
  if (!Number.isFinite(timeoutMs) || timeoutMs < 0) {
    return Promise.reject(new Error(`Invalid timeoutMs: expected finite number >= 0, got ${timeoutMs}`));
  }

  const externalSignal = options.signal;
  if (externalSignal?.aborted) {
    return Promise.resolve({
      status: "cancelled",
      elapsedMs: 0,
      retryable: true,
      reason: "OPFS lock wait cancelled before start",
    });
  }

  const startedAt = Date.now();
  const inner = new AbortController();

  return new Promise<OpfsLockWaitResult<T>>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
      if (externalSignal) {
        externalSignal.removeEventListener("abort", onAbort);
      }
    };

    const elapsed = () => Math.max(0, Date.now() - startedAt);

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      inner.abort();
      resolve({
        status: "cancelled",
        elapsedMs: elapsed(),
        retryable: true,
        reason: "OPFS lock wait cancelled by user",
      });
    };

    if (externalSignal) {
      externalSignal.addEventListener("abort", onAbort, { once: true });
    }

    timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      inner.abort();
      const ms = elapsed();
      if (options.onTimeout) {
        try {
          options.onTimeout(ms);
        } catch (err) {
          console.warn(`opfs-lock: onTimeout callback threw (${err instanceof Error ? err.message : String(err)})`);
        }
      }
      resolve({
        status: "timeout",
        elapsedMs: ms,
        retryable: true,
        reason: `OPFS write-lock wait timed out after ${timeoutMs}ms`,
      });
    }, timeoutMs);

    Promise.resolve()
      .then(() => acquire(inner.signal))
      .then(
        (value) => {
          if (settled) return;
          settled = true;
          cleanup();
          resolve({
            status: "acquired",
            value,
            elapsedMs: elapsed(),
            retryable: false,
          });
        },
        (err) => {
          if (settled) return;
          settled = true;
          cleanup();
          if (externalSignal?.aborted) {
            resolve({
              status: "cancelled",
              elapsedMs: elapsed(),
              retryable: true,
              reason: "OPFS lock wait cancelled by user",
            });
            return;
          }
          reject(err);
        },
      );
  });
}

/** Stateful UI controller for cancellable OPFS write-lock waits with retry support (T1799). */
export class OpfsLockWaitController {
  private phase: OpfsLockUiPhase = "idle";
  private attempts = 0;
  private lastReason: string | null = null;
  private activeAbort: AbortController | null = null;

  getSnapshot(): OpfsLockUiSnapshot {
    return {
      phase: this.phase,
      attempts: this.attempts,
      canCancel: this.phase === "waiting",
      canRetry: this.phase === "timeout" || this.phase === "cancelled" || this.phase === "error",
      lastReason: this.lastReason,
    };
  }

  /** Cancel any in-flight lock wait (idempotent when not waiting). */
  cancel(): void {
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
  }

  /** Reset controller back to idle, cancelling any active wait first. */
  reset(): void {
    this.cancel();
    this.phase = "idle";
    this.attempts = 0;
    this.lastReason = null;
  }

  /** Run or retry an OPFS lock acquisition with timeout and UI-cancellable AbortController. */
  async run<T>(
    acquire: (signal: AbortSignal) => Promise<T>,
    options: Omit<OpfsLockWaitOptions, "signal"> & { signal?: AbortSignal } = {},
  ): Promise<OpfsLockWaitResult<T>> {
    this.cancel();
    const attemptAbort = new AbortController();
    this.activeAbort = attemptAbort;
    this.attempts += 1;
    this.phase = "waiting";
    this.lastReason = null;

    const external = options.signal;
    const forwardAbort = () => attemptAbort.abort();
    if (external) {
      if (external.aborted) {
        attemptAbort.abort();
      } else {
        external.addEventListener("abort", forwardAbort, { once: true });
      }
    }

    try {
      const result = await waitForOpfsLockWithTimeout(acquire, {
        ...options,
        signal: attemptAbort.signal,
      });
      if (this.activeAbort === attemptAbort) {
        this.activeAbort = null;
      }
      this.phase = result.status;
      this.lastReason = result.status === "acquired" ? null : result.reason;
      return result;
    } catch (err) {
      if (this.activeAbort === attemptAbort) {
        this.activeAbort = null;
      }
      this.phase = "error";
      this.lastReason = err instanceof Error ? err.message : String(err);
      throw err;
    } finally {
      if (external) {
        external.removeEventListener("abort", forwardAbort);
      }
    }
  }
}
