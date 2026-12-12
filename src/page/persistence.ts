// src/page/persistence.ts (T953.1.1, T1315): OPFS / browser storage persistence requests,
// quota/free-space formatting, and private/non-persistent storage warning detection.
import { errorMessage } from "../runtime/failure.ts";

export type StorageLike = {
  persisted?(): Promise<boolean>;
  persist?(): Promise<boolean>;
  estimate?(): Promise<StorageEstimate>;
  getDirectory?(): Promise<unknown>;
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

export type EphemeralStorageReason =
  | "private-quota"
  | "opfs-blocked"
  | "storage-unavailable"
  | "not-persistent";

export type EphemeralStorageReport = {
  isEphemeral: boolean;
  likelyPrivate: boolean;
  persistenceStatus: PersistenceStatus;
  quotaBytes?: number;
  reasons: EphemeralStorageReason[];
};

export type DetectEphemeralStorageOptions = {
  storage?: StorageLike;
  localStorageLike?: Pick<Storage, "setItem" | "removeItem"> | null;
  privateQuotaThresholdBytes?: number;
  includeNonPersistent?: boolean;
};

/** Quota ceiling (256 MiB) commonly indicative of private/incognito temporary storage. */
export const PRIVATE_QUOTA_THRESHOLD_BYTES = 256 * 1024 * 1024;
export const EPHEMERAL_BANNER_DISMISS_KEY = "ephemeral-storage-banner-dismissed";

function defaultStorage(): StorageLike | undefined {
  return typeof navigator !== "undefined" ? navigator.storage : undefined;
}

function defaultLocalStorage(): Pick<Storage, "setItem" | "removeItem"> | null {
  try {
    return typeof localStorage !== "undefined" ? localStorage : null;
  } catch (error) {
    console.warn(`localStorage unavailable (${errorMessage(error)})`);
    return null;
  }
}

function defaultSessionStorage(): Pick<Storage, "getItem" | "setItem"> | null {
  try {
    return typeof sessionStorage !== "undefined" ? sessionStorage : null;
  } catch (error) {
    console.warn(`sessionStorage unavailable (${errorMessage(error)})`);
    return null;
  }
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

/**
 * Detect private/incognito windows or non-persistent storage environments (T1315)
 * using quota heuristics, OPFS availability, localStorage write probe, and persistence status.
 */
export async function detectEphemeralStorage(
  options: DetectEphemeralStorageOptions = {},
): Promise<EphemeralStorageReport> {
  const storage = "storage" in options ? options.storage : defaultStorage();
  const threshold = options.privateQuotaThresholdBytes ?? PRIVATE_QUOTA_THRESHOLD_BYTES;
  const localStore = "localStorageLike" in options ? options.localStorageLike : defaultLocalStorage();

  const reasons: EphemeralStorageReason[] = [];
  let likelyPrivate = false;
  let quotaBytes: number | undefined;

  const persistenceStatus = await checkStoragePersistence(storage);

  if (!storage) {
    reasons.push("storage-unavailable");
  } else {
    if (typeof storage.estimate === "function") {
      try {
        const estimate = await storage.estimate();
        quotaBytes = estimate.quota;
        if (quotaBytes !== undefined && quotaBytes > 0 && quotaBytes <= threshold) {
          reasons.push("private-quota");
          likelyPrivate = true;
        }
      } catch (error) {
        console.warn(`storage.estimate() failed during private-mode check (${errorMessage(error)})`);
      }
    }
    if (typeof storage.getDirectory === "function") {
      try {
        await storage.getDirectory();
      } catch (error) {
        console.warn(`storage.getDirectory() blocked (${errorMessage(error)})`);
        reasons.push("opfs-blocked");
        likelyPrivate = true;
      }
    }
  }

  if (localStore) {
    const probeKey = "__pyodide_llm_storage_probe__";
    try {
      localStore.setItem(probeKey, "1");
      localStore.removeItem(probeKey);
    } catch (error) {
      console.warn(`localStorage write probe failed (${errorMessage(error)})`);
      if (!reasons.includes("storage-unavailable")) reasons.push("storage-unavailable");
      likelyPrivate = true;
    }
  }

  if (persistenceStatus !== "persisted") {
    reasons.push("not-persistent");
  }

  const isEphemeral =
    likelyPrivate ||
    persistenceStatus === "unsupported" ||
    (Boolean(options.includeNonPersistent) && persistenceStatus === "denied");

  return {
    isEphemeral,
    likelyPrivate,
    persistenceStatus,
    quotaBytes,
    reasons,
  };
}

/** Return concise Japanese/English warning banner text, or null if storage is durable. */
export function formatEphemeralStorageBannerText(
  report: EphemeralStorageReport,
  locale: "ja" | "en" = "ja",
): string | null {
  if (!report.isEphemeral) return null;
  if (report.likelyPrivate) {
    return locale === "en"
      ? "Private/incognito or temporary storage detected — downloaded models and history will be cleared when this window closes."
      : "プライベート/シークレットモードまたは一時ストレージ環境です — ダウンロードしたモデルや履歴はウィンドウを閉じると消去されます";
  }
  return locale === "en"
    ? "Persistent storage is unavailable — the browser may automatically evict cached models."
    : "ストレージの永続化が無効です — ブラウザによりモデルキャッシュが自動削除される場合があります";
}

/** Mount a compact dismissible warning banner after `anchor` when storage is ephemeral. */
export async function mountEphemeralStorageBanner(
  anchor: HTMLElement | null,
  options: DetectEphemeralStorageOptions & {
    locale?: "ja" | "en";
    session?: Pick<Storage, "getItem" | "setItem"> | null;
  } = {},
): Promise<HTMLElement | null> {
  if (!anchor || typeof document === "undefined") return null;
  const session = "session" in options ? options.session : defaultSessionStorage();
  try {
    if (session?.getItem(EPHEMERAL_BANNER_DISMISS_KEY) === "1") return null;
  } catch (error) {
    console.warn(`sessionStorage read failed (${errorMessage(error)})`);
  }

  const report = await detectEphemeralStorage(options);
  const locale = options.locale ?? (document.documentElement.lang.startsWith("en") ? "en" : "ja");
  const message = formatEphemeralStorageBannerText(report, locale);
  if (!message) return null;

  const existing = document.getElementById("ephemeral-storage-banner");
  if (existing) existing.remove();

  const banner = document.createElement("div");
  banner.id = "ephemeral-storage-banner";
  banner.className = "ephemeral-storage-banner";
  banner.setAttribute("role", "status");
  banner.setAttribute("aria-live", "polite");
  banner.dataset.private = String(report.likelyPrivate);

  const textEl = document.createElement("span");
  textEl.className = "ephemeral-storage-text";
  textEl.textContent = message;

  const dismissBtn = document.createElement("button");
  dismissBtn.type = "button";
  dismissBtn.className = "ephemeral-storage-dismiss";
  dismissBtn.setAttribute("aria-label", locale === "en" ? "Dismiss storage warning" : "ストレージ警告を閉じる");
  dismissBtn.textContent = locale === "en" ? "Dismiss" : "閉じる";
  dismissBtn.addEventListener("click", () => {
    banner.remove();
    try {
      session?.setItem(EPHEMERAL_BANNER_DISMISS_KEY, "1");
    } catch (error) {
      console.warn(`sessionStorage write failed (${errorMessage(error)})`);
    }
  });

  banner.append(textEl, dismissBtn);
  anchor.insertAdjacentElement("afterend", banner);
  return banner;
}

// T1316: Unified localStorage/sessionStorage key naming convention (`pyodide-llm:<key>`)
// and lossless legacy-key migration helpers shared with remembered.ts.
export const STORAGE_KEY_PREFIX = "pyodide-llm:";

export const STORAGE_KEYS = {
  model: `${STORAGE_KEY_PREFIX}model`,
  offline: `${STORAGE_KEY_PREFIX}offline`,
  cpuSpeed: `${STORAGE_KEY_PREFIX}benchmark:cpu`,
  gpuUsage: `${STORAGE_KEY_PREFIX}gpu:usage`,
  ephemeralBannerDismissed: `${STORAGE_KEY_PREFIX}ephemeral-storage-banner-dismissed`,
} as const;

export const LEGACY_STORAGE_KEY_MAP: Readonly<Record<string, string>> = {
  model: STORAGE_KEYS.model,
  offline: STORAGE_KEYS.offline,
  "benchmark:cpu": STORAGE_KEYS.cpuSpeed,
  "gpu:usage": STORAGE_KEYS.gpuUsage,
  [EPHEMERAL_BANNER_DISMISS_KEY]: STORAGE_KEYS.ephemeralBannerDismissed,
};

const LEGACY_DYNAMIC_PREFIXES = ["gpu:", "threads:"] as const;

/** Build a canonical `pyodide-llm:<key>` storage key (idempotent if already prefixed). */
export function canonicalStorageKey(key: string): string {
  return key.startsWith(STORAGE_KEY_PREFIX) ? key : `${STORAGE_KEY_PREFIX}${key}`;
}

export type StorageMigrationStore = Pick<Storage, "getItem" | "setItem" | "removeItem" | "key" | "length">;

export type StorageMigrationResult = {
  migrated: string[];
  skipped: string[];
  errors: string[];
};

/**
 * Migrate legacy unprefixed storage keys (from pre-T1316 persistence.ts / remembered.ts)
 * to the unified `pyodide-llm:*` namespace without overwriting existing canonical values.
 */
export function migrateLegacyStorageKeys(
  store: StorageMigrationStore | null | undefined,
  options: { removeLegacy?: boolean } = {},
): StorageMigrationResult {
  const result: StorageMigrationResult = { migrated: [], skipped: [], errors: [] };
  if (!store) return result;

  const keysToInspect: string[] = [];
  try {
    for (let i = 0; i < store.length; i++) {
      const k = store.key(i);
      if (k !== null) keysToInspect.push(k);
    }
  } catch (error) {
    const msg = errorMessage(error);
    console.warn(`storage enumeration failed during migration (${msg})`);
    result.errors.push(msg);
    return result;
  }

  for (const oldKey of keysToInspect) {
    let targetKey: string | undefined = LEGACY_STORAGE_KEY_MAP[oldKey];
    if (!targetKey && !oldKey.startsWith(STORAGE_KEY_PREFIX)) {
      if (LEGACY_DYNAMIC_PREFIXES.some((prefix) => oldKey.startsWith(prefix))) {
        targetKey = canonicalStorageKey(oldKey);
      }
    }
    if (!targetKey || targetKey === oldKey) continue;

    try {
      const existingCanonical = store.getItem(targetKey);
      if (existingCanonical !== null) {
        result.skipped.push(oldKey);
        continue;
      }
      const legacyValue = store.getItem(oldKey);
      if (legacyValue === null) {
        result.skipped.push(oldKey);
        continue;
      }
      store.setItem(targetKey, legacyValue);
      if (options.removeLegacy) {
        store.removeItem(oldKey);
      }
      result.migrated.push(`${oldKey}->${targetKey}`);
    } catch (error) {
      const msg = `${oldKey}: ${errorMessage(error)}`;
      console.warn(`storage key migration failed (${msg})`);
      result.errors.push(msg);
    }
  }
  return result;
}
