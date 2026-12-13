// T2053: Audit & contract unit tests for src/page/picker-state.ts covering strict
// TypeScript compliance, lightweight lazy-load boundary, storage resilience, recent/pinned
// filtering & sorting invariants, and safe device-capability detection.

import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  browserStorage,
  detectDeviceEnv,
  isFavoriteModel,
  loadFavoriteModels,
  loadPinnedModels,
  loadRecentModels,
  MAX_RECENT_MODELS,
  recordRecentModel,
  resetFallbackStorage,
  type StorageLike,
  sortWithPinnedModels,
  toggleFavoriteModel,
  togglePinnedModel,
} from "../../src/page/picker-state.ts";

const ROOT = process.cwd();
const MODULE_PATH = path.resolve(ROOT, "src/page/picker-state.ts");
const SOURCE = fs.readFileSync(MODULE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function makeMemoryStorage(initial: Record<string, string> = {}): StorageLike & { store: Map<string, string> } {
  const store = new Map<string, string>(Object.entries(initial));
  return {
    store,
    getItem(key: string) {
      return store.get(key) ?? null;
    },
    setItem(key: string, value: string) {
      store.set(key, value);
    },
  };
}

function makeThrowingStorage(): StorageLike {
  return {
    getItem() {
      throw new Error("QuotaExceededError");
    },
    setItem() {
      throw new Error("QuotaExceededError");
    },
  };
}

afterEach(() => {
  resetFallbackStorage();
  vi.restoreAllMocks();
});

describe("src/page/picker-state.ts strict TypeScript & lazy-load boundary (T2053)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, type casts, non-null assertions, or bare catch blocks", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toMatch(/\bcatch\s*\{/);
  });

  it("stays lightweight with zero DOM/WASM/GPU/Pyodide value imports", () => {
    const valueImports = Array.from(SOURCE.matchAll(/^import\s+(?!type\s).*?from\s+["']([^"']+)["'];/gm)).map(
      (m) => m[1],
    );
    expect(valueImports).toEqual(["../runtime/failure.ts"]);
    expect(stripComments(SOURCE)).not.toMatch(/\b(document|window|HTMLElement)\b/);
  });
});

describe("src/page/picker-state.ts filtering, pinning, and storage invariants (T2053)", () => {
  it("deduplicates, trims, caps at MAX_RECENT_MODELS, and ignores sentinel IDs in recordRecentModel", () => {
    expect(MAX_RECENT_MODELS).toBe(6);
    const storage = makeMemoryStorage();

    // Sentinel & whitespace IDs are ignored
    expect(recordRecentModel("", storage)).toEqual([]);
    expect(recordRecentModel("   ", storage)).toEqual([]);
    expect(recordRecentModel("local", storage)).toEqual([]);
    expect(recordRecentModel("__other__", storage)).toEqual([]);

    // Supports both overload orders: (id, storage, maxCount) and (id, maxCount, storage)
    for (let i = 1; i <= 8; i++) {
      recordRecentModel(`  m${i}  `, storage);
    }
    expect(loadRecentModels(storage)).toEqual(["m8", "m7", "m6", "m5", "m4", "m3"]);

    // Re-recording an existing model promotes it to front without duplicates
    expect(recordRecentModel("m5", 4, storage)).toEqual(["m5", "m8", "m7", "m6"]);

    // Edge bounds: cap 0 empties, negative clamps to 0, NaN/Infinity fall back to MAX_RECENT_MODELS
    expect(recordRecentModel("m1", 0, storage)).toEqual([]);
    expect(recordRecentModel("m1", -3, storage)).toEqual([]);
    expect(recordRecentModel("m1", Number.NaN, storage)).toEqual(["m1"]);
    expect(recordRecentModel("m2", Number.POSITIVE_INFINITY, storage)).toEqual(["m2", "m1"]);
  });

  it("toggles favorites/pins symmetrically and ignores blank IDs", () => {
    const storage = makeMemoryStorage();

    expect(toggleFavoriteModel("   ", storage)).toEqual([]);
    expect(isFavoriteModel("   ", storage)).toBe(false);

    expect(toggleFavoriteModel(" model-a ", storage)).toEqual(["model-a"]);
    expect(togglePinnedModel("model-b", storage)).toEqual(["model-b", "model-a"]);
    expect(loadPinnedModels(storage)).toEqual(["model-b", "model-a"]);
    expect(loadFavoriteModels(storage)).toEqual(["model-b", "model-a"]);
    expect(isFavoriteModel("model-a", storage)).toBe(true);
    expect(isFavoriteModel("model-c", storage)).toBe(false);

    expect(toggleFavoriteModel("model-a", storage)).toEqual(["model-b"]);
    expect(isFavoriteModel("model-a", storage)).toBe(false);
  });

  it("recovers cleanly from corrupt JSON, non-array payloads, and throwing storage via fallbackStorage", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    const corrupt = makeMemoryStorage({
      "pyodide-llm:recent-models": "{bad-json",
      "pyodide-llm:pinned-models": JSON.stringify([123, null, "", "  ", "a", " a ", "b"]),
    });
    expect(loadRecentModels(corrupt)).toEqual([]);
    expect(loadFavoriteModels(corrupt)).toEqual(["a", "b"]);
    expect(warnSpy).toHaveBeenCalled();

    const nonArray = makeMemoryStorage({ "pyodide-llm:recent-models": JSON.stringify({ id: "x" }) });
    expect(loadRecentModels(nonArray)).toEqual([]);

    // Throwing storage falls back to in-memory fallbackStorage without crashing
    const broken = makeThrowingStorage();
    expect(toggleFavoriteModel("pinned-1", broken)).toEqual(["pinned-1"]);
    expect(loadFavoriteModels(broken)).toEqual(["pinned-1"]);
    resetFallbackStorage();
    expect(loadFavoriteModels(broken)).toEqual([]);
  });

  it("sorts deterministically (favorites -> recents -> rest) without mutating inputs or duplicating IDs", () => {
    const items = [{ id: "a" }, { id: "b" }, { id: "c" }, { id: "d" }, { id: "e" }] as const;
    const favorites = ["d", "missing-fav", "b", "d"] as const;
    const recents = ["b", "e", "missing-rec", "a"] as const;

    const sorted = sortWithPinnedModels(items, favorites, recents);
    expect(sorted.map((x) => x.id)).toEqual(["d", "b", "e", "a", "c"]);
    // Original order untouched
    expect(items.map((x) => x.id)).toEqual(["a", "b", "c", "d", "e"]);
    // Empty input returns empty array
    expect(sortWithPinnedModels([], favorites, recents)).toEqual([]);
  });

  it("safely probes browser device capabilities and storage in non-DOM/mobile environments", () => {
    const envDefault = detectDeviceEnv();
    expect(typeof envDefault.hasWebGpu).toBe("boolean");
    expect(envDefault.keeps).toBe(true);
    expect(envDefault.deviceMemory === undefined || typeof envDefault.deviceMemory === "number").toBe(true);

    const envNoKeep = detectDeviceEnv(false);
    expect(envNoKeep.keeps).toBe(false);

    // browserStorage() never throws even when localStorage is absent or restricted
    expect(() => browserStorage()).not.toThrow();
  });
});
