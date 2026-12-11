// src/page/opfs-repair.ts (T931.1.2, T931.1.3): OPFS incomplete/orphan cache GC & repair UI.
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
  const repairBtn = document.getElementById("opfs-repair-btn");
  const refetchBtn = document.getElementById("opfs-refetch-btn");
  const bannerText = document.getElementById("storage-banner-text");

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
