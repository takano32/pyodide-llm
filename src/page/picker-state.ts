// src/page/picker-state.ts (T800.2/T800.5): pure helpers for recently used and pinned model IDs
// plus browser device capability detection for the model picker.
import type { DeviceEnv } from "../models/picker-meta.ts";
import { told } from "../runtime/failure.ts";

export const RECENT_STORAGE_KEY = "pyodide-llm:recent-models";
export const PINNED_STORAGE_KEY = "pyodide-llm:pinned-models";
export const MAX_RECENT_MODELS = 6;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function readIdList(storage: StorageLike | undefined, key: string): string[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(key);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((item): item is string => typeof item === "string" && item.length > 0);
  } catch (error) {
    console.warn(`picker: stored list ignored (${told(error)})`);
    return [];
  }
}

function writeIdList(storage: StorageLike | undefined, key: string, ids: readonly string[]): void {
  if (!storage) return;
  try {
    storage.setItem(key, JSON.stringify(ids));
  } catch (error) {
    console.warn(`picker: stored list not saved (${told(error)})`);
  }
}

export function loadRecentModels(storage?: StorageLike): string[] {
  return readIdList(storage, RECENT_STORAGE_KEY);
}

export function recordRecentModel(id: string, storage?: StorageLike): string[] {
  const trimmed = id.trim();
  if (!trimmed || trimmed === "local" || trimmed === "__other__") {
    return loadRecentModels(storage);
  }
  const existing = readIdList(storage, RECENT_STORAGE_KEY).filter((item) => item !== trimmed);
  const next = [trimmed, ...existing].slice(0, MAX_RECENT_MODELS);
  writeIdList(storage, RECENT_STORAGE_KEY, next);
  return next;
}

export function loadPinnedModels(storage?: StorageLike): string[] {
  return readIdList(storage, PINNED_STORAGE_KEY);
}

export function togglePinnedModel(id: string, storage?: StorageLike): string[] {
  const trimmed = id.trim();
  if (!trimmed) return loadPinnedModels(storage);
  const existing = readIdList(storage, PINNED_STORAGE_KEY);
  const next = existing.includes(trimmed)
    ? existing.filter((item) => item !== trimmed)
    : [trimmed, ...existing];
  writeIdList(storage, PINNED_STORAGE_KEY, next);
  return next;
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
