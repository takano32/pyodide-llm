// src/page/persistence.ts (T953.1.1): OPFS / browser storage persistence requests and quota/free-space formatting.
import { errorMessage } from "../runtime/failure.ts";

export type StorageLike = {
  persisted?(): Promise<boolean>;
  persist?(): Promise<boolean>;
  estimate?(): Promise<StorageEstimate>;
};

export type PersistenceStatus = "persisted" | "denied" | "unsupported";

export type StorageSummary = {
  status: PersistenceStatus;
  keptBytes: number;
  usedBytes?: number;
  quotaBytes?: number;
  freeBytes?: number;
  label: string;
};

function defaultStorage(): StorageLike | undefined {
  return typeof navigator !== "undefined" ? navigator.storage : undefined;
}

/** Check whether storage is already persistent without prompting the user. */
export async function checkStoragePersistence(storage: StorageLike | undefined = defaultStorage()): Promise<PersistenceStatus> {
  if (!storage) return "unsupported";
  if (typeof storage.persisted === "function") {
    try {
      const already = await storage.persisted();
      if (already) return "persisted";
      return typeof storage.persist === "function" ? "denied" : "unsupported";
    } catch (error) {
      console.warn(`storage.persisted() unavailable (${errorMessage(error)})`);
      return "unsupported";
    }
  }
  return typeof storage.persist === "function" ? "denied" : "unsupported";
}

/** Request persistent storage on first model save (prevents iOS Safari 7-day OPFS eviction). */
export async function requestStoragePersistence(storage: StorageLike | undefined = defaultStorage()): Promise<PersistenceStatus> {
  if (!storage) return "unsupported";
  if (typeof storage.persisted === "function") {
    try {
      if (await storage.persisted()) return "persisted";
    } catch (error) {
      console.warn(`storage.persisted() unavailable (${errorMessage(error)})`);
    }
  }
  if (typeof storage.persist !== "function") return "unsupported";
  try {
    return (await storage.persist()) ? "persisted" : "denied";
  } catch (error) {
    console.warn(`storage.persist() failed (${errorMessage(error)})`);
    return "unsupported";
  }
}

export function formatStorageBytesCompact(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return `${Math.round(bytes / 1e6)} MB`;
}

export function persistenceBadge(status: PersistenceStatus): string {
  switch (status) {
    case "persisted":
      return "Persistent";
    case "denied":
      return "Not persistent";
    case "unsupported":
      return "Persistence unsupported";
  }
}

/** Inspect storage persistence status, quota, and free space, and build the storage UI summary label. */
export async function inspectStorage(
  keptBytes: number,
  storage: StorageLike | undefined = defaultStorage(),
  cachedEstimate?: StorageEstimate,
): Promise<StorageSummary> {
  const status = await checkStoragePersistence(storage);
  let estimate = cachedEstimate;
  if (!estimate && typeof storage?.estimate === "function") {
    try {
      estimate = await storage.estimate();
    } catch (error) {
      console.warn(`storage.estimate() unavailable (${errorMessage(error)})`);
    }
  }
  const quotaBytes = estimate?.quota;
  const usedBytes = estimate?.usage;
  const freeBytes = quotaBytes !== undefined && quotaBytes > 0
    ? Math.max(0, quotaBytes - (usedBytes ?? 0))
    : undefined;
  const parts = [`Total: ${Math.round(keptBytes / 1e6)} MB`];
  if (freeBytes !== undefined) {
    parts.push(`Free: ${formatStorageBytesCompact(freeBytes)}`);
  } else if (quotaBytes !== undefined && quotaBytes > 0) {
    parts.push(`${formatStorageBytesCompact(quotaBytes)} available`);
  }
  parts.push(persistenceBadge(status));
  return {
    status,
    keptBytes,
    usedBytes,
    quotaBytes,
    freeBytes,
    label: parts.join(" · "),
  };
}
