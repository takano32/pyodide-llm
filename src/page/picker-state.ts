// src/page/picker-state.ts (T800.2/T800.5/T1476): pure helpers for recently used and favorite/pinned
// model IDs, pinned ordering, plus browser device capability detection for the model picker.
import type { DeviceEnv } from "../models/picker-meta.ts";
import { told } from "../runtime/failure.ts";

const RECENT_STORAGE_KEY = "pyodide-llm:recent-models";
const PINNED_STORAGE_KEY = "pyodide-llm:pinned-models";
export const MAX_RECENT_MODELS = 6;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

const fallbackStorage = new Map<string, string>();

export function resetFallbackStorage(): void {
  fallbackStorage.clear();
}

function parseStoredIdList(raw: string | null): string[] {
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const seen = new Set<string>();
    const result: string[] = [];
    for (const item of parsed) {
      if (typeof item !== "string") continue;
      const trimmed = item.trim();
      if (!trimmed || seen.has(trimmed)) continue;
      seen.add(trimmed);
      result.push(trimmed);
    }
    return result;
  } catch (error) {
    console.warn(`picker: stored list ignored (${told(error)})`);
    return [];
  }
}

function readIdList(storage: StorageLike | undefined, key: string): string[] {
  const activeStorage = storage ?? browserStorage();
  if (!activeStorage) {
    return parseStoredIdList(fallbackStorage.get(key) ?? null);
  }
  try {
    return parseStoredIdList(activeStorage.getItem(key));
  } catch (error) {
    console.warn(`picker: stored list unavailable (${told(error)})`);
    return parseStoredIdList(fallbackStorage.get(key) ?? null);
  }
}

function writeIdList(storage: StorageLike | undefined, key: string, ids: readonly string[]): void {
  const serialized = JSON.stringify(ids);
  const activeStorage = storage ?? browserStorage();
  if (!activeStorage) {
    fallbackStorage.set(key, serialized);
    return;
  }
  try {
    activeStorage.setItem(key, serialized);
  } catch (error) {
    console.warn(`picker: stored list not saved (${told(error)})`);
    fallbackStorage.set(key, serialized);
  }
}

export function loadRecentModels(storage?: StorageLike): string[] {
  return readIdList(storage, RECENT_STORAGE_KEY);
}

export function recordRecentModel(id: string, maxCount?: number, storage?: StorageLike): string[];
export function recordRecentModel(id: string, storage?: StorageLike, maxCount?: number): string[];
export function recordRecentModel(
  id: string,
  maxCountOrStorage?: number | StorageLike,
  storageOrMaxCount?: StorageLike | number,
): string[] {
  const rawMax =
    typeof maxCountOrStorage === "number"
      ? maxCountOrStorage
      : typeof storageOrMaxCount === "number"
        ? storageOrMaxCount
        : MAX_RECENT_MODELS;
  const storage =
    typeof maxCountOrStorage === "object" && maxCountOrStorage !== null
      ? maxCountOrStorage
      : typeof storageOrMaxCount === "object" && storageOrMaxCount !== null
        ? storageOrMaxCount
        : undefined;
  const cap = Number.isFinite(rawMax) ? Math.max(0, Math.floor(rawMax)) : MAX_RECENT_MODELS;
  const trimmed = id.trim();
  if (!trimmed || trimmed === "local" || trimmed === "__other__") {
    return loadRecentModels(storage);
  }
  const existing = readIdList(storage, RECENT_STORAGE_KEY).filter((item) => item !== trimmed);
  const next = [trimmed, ...existing].slice(0, cap);
  writeIdList(storage, RECENT_STORAGE_KEY, next);
  return next;
}

export function loadFavoriteModels(storage?: StorageLike): string[] {
  return readIdList(storage, PINNED_STORAGE_KEY);
}

export function toggleFavoriteModel(id: string, storage?: StorageLike): string[] {
  const trimmed = id.trim();
  if (!trimmed) return loadFavoriteModels(storage);
  const existing = readIdList(storage, PINNED_STORAGE_KEY);
  const next = existing.includes(trimmed)
    ? existing.filter((item) => item !== trimmed)
    : [trimmed, ...existing];
  writeIdList(storage, PINNED_STORAGE_KEY, next);
  return next;
}

export function isFavoriteModel(id: string, storage?: StorageLike): boolean {
  const trimmed = id.trim();
  if (!trimmed) return false;
  return loadFavoriteModels(storage).includes(trimmed);
}

export function loadPinnedModels(storage?: StorageLike): string[] {
  return loadFavoriteModels(storage);
}

export function togglePinnedModel(id: string, storage?: StorageLike): string[] {
  return toggleFavoriteModel(id, storage);
}

export function sortWithPinnedModels<T extends { readonly id: string }>(
  items: readonly T[],
  favorites: readonly string[],
  recents: readonly string[],
): T[] {
  if (items.length === 0) return [];
  const byId = new Map<string, T>();
  for (const item of items) {
    if (!byId.has(item.id)) byId.set(item.id, item);
  }
  const placed = new Set<string>();
  const result: T[] = [];

  for (const id of favorites) {
    if (placed.has(id)) continue;
    const match = byId.get(id);
    if (match) {
      placed.add(id);
      result.push(match);
    }
  }

  for (const id of recents) {
    if (placed.has(id)) continue;
    const match = byId.get(id);
    if (match) {
      placed.add(id);
      result.push(match);
    }
  }

  for (const item of items) {
    if (!placed.has(item.id)) {
      result.push(item);
    }
  }

  return result;
}

export function detectDeviceEnv(keeps = true): DeviceEnv {
  const nav: { deviceMemory?: number; gpu?: unknown } =
    typeof navigator === "object" && navigator !== null ? navigator : {};
  return {
    deviceMemory: typeof nav.deviceMemory === "number" ? nav.deviceMemory : undefined,
    hasWebGpu: Boolean(nav.gpu),
    keeps,
  };
}

export function browserStorage(): StorageLike | undefined {
  try {
    if (typeof localStorage !== "undefined") return localStorage;
  } catch (error) {
    console.warn(`picker: localStorage unavailable (${told(error)})`);
    return undefined;
  }
  return undefined;
}

export type DownloadWarningTier = "light" | "wifi-recommended" | "large-download";

export interface PickerBadge {
  readonly id: "download-size" | "offline-ready" | "cached" | "mobile-warning";
  readonly label: string;
  readonly tone: "neutral" | "info" | "success" | "warning";
  readonly title: string;
}

export interface TranslationBadgeInput {
  readonly id?: string;
  readonly name?: string;
  readonly downloadBytes?: number;
  readonly download?: number;
  readonly tags?: readonly string[];
  readonly cached?: boolean;
}

export const LIGHT_DOWNLOAD_LIMIT_BYTES = 1_000_000_000;
export const LARGE_DOWNLOAD_LIMIT_BYTES = 3_000_000_000;

export function formatDownloadSizeLabel(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  if (bytes >= 1_000_000_000) {
    return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
  }
  if (bytes >= 1_000_000) {
    return `${Math.round(bytes / 1_000_000)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1_000))} KB`;
}

export function classifyDownloadWarningTier(bytes: number): DownloadWarningTier {
  if (!Number.isFinite(bytes) || bytes < LIGHT_DOWNLOAD_LIMIT_BYTES) {
    return "light";
  }
  if (bytes < LARGE_DOWNLOAD_LIMIT_BYTES) {
    return "wifi-recommended";
  }
  return "large-download";
}

export function isTranslationModel(model: TranslationBadgeInput): boolean {
  if (model.tags?.some((tag) => tag.toLowerCase() === "translation")) {
    return true;
  }
  const idMatch = typeof model.id === "string" && /translate/i.test(model.id);
  const nameMatch = typeof model.name === "string" && /translate/i.test(model.name);
  return idMatch || nameMatch;
}

export function getTranslationModelBadges(model: TranslationBadgeInput): readonly PickerBadge[] {
  const rawBytes = model.downloadBytes ?? model.download ?? 0;
  const bytes = Number.isFinite(rawBytes) && rawBytes > 0 ? rawBytes : 0;
  const sizeLabel = formatDownloadSizeLabel(bytes);
  const tier = classifyDownloadWarningTier(bytes);
  const isCached = model.cached === true;

  const badges: PickerBadge[] = [
    {
      id: "download-size",
      label: sizeLabel,
      tone: tier === "light" ? "info" : "warning",
      title: isCached
        ? `Model size: ${sizeLabel} (already cached locally)`
        : `Initial download size: ${sizeLabel}`,
    },
    {
      id: "offline-ready",
      label: "Offline-ready",
      tone: "success",
      title: "Runs locally in the browser with no external API calls after download",
    },
  ];

  if (isCached) {
    badges.push({
      id: "cached",
      label: "Cached offline",
      tone: "success",
      title: "Model weights are cached locally; no mobile data download needed",
    });
  } else if (tier === "wifi-recommended") {
    badges.push({
      id: "mobile-warning",
      label: "Wi-Fi recommended",
      tone: "warning",
      title: `Large download (${sizeLabel}): Wi-Fi recommended on mobile connections`,
    });
  } else if (tier === "large-download") {
    badges.push({
      id: "mobile-warning",
      label: "Large download",
      tone: "warning",
      title: `Very large download (${sizeLabel}): use Wi-Fi / desktop`,
    });
  }

  return badges;
}
