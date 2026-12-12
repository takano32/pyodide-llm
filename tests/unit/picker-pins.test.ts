// tests/unit/picker-pins.test.ts (T1476): unit tests for favorite/recent model persistence,
// in-memory fallback, corrupt JSON recovery, cap enforcement, and pinned picker ordering.
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  MAX_RECENT_MODELS,
  type StorageLike,
  isFavoriteModel,
  loadFavoriteModels,
  loadRecentModels,
  recordRecentModel,
  resetFallbackStorage,
  sortWithPinnedModels,
  toggleFavoriteModel,
} from "../../src/page/picker-state.ts";

function createMemoryStorage(): { storage: StorageLike; backing: Map<string, string> } {
  const backing = new Map<string, string>();
  const storage: StorageLike = {
    getItem: (key) => backing.get(key) ?? null,
    setItem: (key, value) => {
      backing.set(key, value);
    },
  };
  return { storage, backing };
}

describe("T1476: picker recent & favorite model pins", () => {
  beforeEach(() => {
    resetFallbackStorage();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    resetFallbackStorage();
  });

  it("persists favorite models round-trip via storage and reports isFavoriteModel", () => {
    const { storage } = createMemoryStorage();

    expect(loadFavoriteModels(storage)).toEqual([]);
    expect(isFavoriteModel("qwen3-0.6b", storage)).toBe(false);

    expect(toggleFavoriteModel("qwen3-0.6b", storage)).toEqual(["qwen3-0.6b"]);
    expect(isFavoriteModel("qwen3-0.6b", storage)).toBe(true);

    expect(toggleFavoriteModel("smollm2-135m", storage)).toEqual(["smollm2-135m", "qwen3-0.6b"]);
    expect(loadFavoriteModels(storage)).toEqual(["smollm2-135m", "qwen3-0.6b"]);
    expect(isFavoriteModel("smollm2-135m", storage)).toBe(true);

    // Toggle off removes only the targeted ID while preserving remaining order
    expect(toggleFavoriteModel("smollm2-135m", storage)).toEqual(["qwen3-0.6b"]);
    expect(isFavoriteModel("smollm2-135m", storage)).toBe(false);
    expect(isFavoriteModel("qwen3-0.6b", storage)).toBe(true);

    // Whitespace / empty IDs are ignored
    expect(toggleFavoriteModel("   ", storage)).toEqual(["qwen3-0.6b"]);
    expect(isFavoriteModel("   ", storage)).toBe(false);
  });

  it("uses global localStorage when no explicit storage argument is passed", () => {
    const { storage } = createMemoryStorage();
    vi.stubGlobal("localStorage", storage);

    expect(loadFavoriteModels()).toEqual([]);
    toggleFavoriteModel("gemma-3-270m");
    expect(loadFavoriteModels()).toEqual(["gemma-3-270m"]);
    expect(isFavoriteModel("gemma-3-270m")).toBe(true);

    recordRecentModel("tiny-lm", 5);
    recordRecentModel("stories260K", 5);
    expect(loadRecentModels()).toEqual(["stories260K", "tiny-lm"]);
  });

  it("falls back safely to in-memory storage when localStorage is unavailable or throws", () => {
    vi.stubGlobal("localStorage", undefined);

    expect(toggleFavoriteModel("fallback-a")).toEqual(["fallback-a"]);
    expect(loadFavoriteModels()).toEqual(["fallback-a"]);
    expect(isFavoriteModel("fallback-a")).toBe(true);

    expect(recordRecentModel("recent-a", 3)).toEqual(["recent-a"]);
    expect(loadRecentModels()).toEqual(["recent-a"]);

    // Throwing storage should warn and degrade to in-memory fallback without throwing
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const throwingStorage: StorageLike = {
      getItem: () => {
        throw new Error("SecurityError: storage blocked");
      },
      setItem: () => {
        throw new Error("QuotaExceededError");
      },
    };

    resetFallbackStorage();
    expect(toggleFavoriteModel("blocked-fav", throwingStorage)).toEqual(["blocked-fav"]);
    expect(loadFavoriteModels(throwingStorage)).toEqual(["blocked-fav"]);
    expect(recordRecentModel("blocked-recent", 5, throwingStorage)).toEqual(["blocked-recent"]);
    expect(loadRecentModels(throwingStorage)).toEqual(["blocked-recent"]);
    expect(warnSpy).toHaveBeenCalled();
  });

  it("recovers cleanly from corrupt JSON, non-array payloads, and dirty list entries", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { storage, backing } = createMemoryStorage();

    backing.set("pyodide-llm:pinned-models", "{not valid json");
    backing.set("pyodide-llm:recent-models", "[[[");
    expect(loadFavoriteModels(storage)).toEqual([]);
    expect(loadRecentModels(storage)).toEqual([]);
    expect(warnSpy).toHaveBeenCalled();

    // Non-array JSON values recover to empty lists
    backing.set("pyodide-llm:pinned-models", JSON.stringify({ id: "m1" }));
    backing.set("pyodide-llm:recent-models", JSON.stringify("m1"));
    expect(loadFavoriteModels(storage)).toEqual([]);
    expect(loadRecentModels(storage)).toEqual([]);

    // Mixed invalid types, empty strings, and duplicate entries are sanitized
    backing.set(
      "pyodide-llm:pinned-models",
      JSON.stringify(["m1", "", "   ", 42, null, "m1", " m2 ", "m2"]),
    );
    expect(loadFavoriteModels(storage)).toEqual(["m1", "m2"]);
  });

  it("deduplicates recent models in MRU order and enforces default and custom caps", () => {
    const { storage } = createMemoryStorage();

    recordRecentModel("m1", storage);
    recordRecentModel("m2", storage);
    recordRecentModel("m3", storage);
    // Re-recording m1 promotes it to the front without duplicating
    expect(recordRecentModel("m1", storage)).toEqual(["m1", "m3", "m2"]);

    // Ignored sentinel and empty IDs do not alter the list
    expect(recordRecentModel("local", storage)).toEqual(["m1", "m3", "m2"]);
    expect(recordRecentModel("__other__", storage)).toEqual(["m1", "m3", "m2"]);
    expect(recordRecentModel("   ", storage)).toEqual(["m1", "m3", "m2"]);

    // Custom cap of 5
    for (let i = 1; i <= 7; i += 1) {
      recordRecentModel(`cap-${i}`, 5, storage);
    }
    expect(loadRecentModels(storage)).toEqual(["cap-7", "cap-6", "cap-5", "cap-4", "cap-3"]);

    // Default cap (MAX_RECENT_MODELS)
    for (let i = 1; i <= MAX_RECENT_MODELS + 3; i += 1) {
      recordRecentModel(`def-${i}`, storage);
    }
    const defaultRecent = loadRecentModels(storage);
    expect(defaultRecent).toHaveLength(MAX_RECENT_MODELS);
    expect(defaultRecent[0]).toBe(`def-${MAX_RECENT_MODELS + 3}`);

    // Zero cap clears the stored recent list
    expect(recordRecentModel("zero-cap", 0, storage)).toEqual([]);
  });

  it("orders items with favorites first, then non-favorite recents, then remaining items", () => {
    const items = [
      { id: "a", name: "Alpha" },
      { id: "b", name: "Beta" },
      { id: "c", name: "Gamma" },
      { id: "d", name: "Delta" },
      { id: "e", name: "Epsilon" },
    ] as const;

    const sorted = sortWithPinnedModels(
      items,
      ["d", "missing-fav", "b", "d"],
      ["b", "e", "missing-recent", "a", "e"],
    );

    expect(sorted.map((item) => item.id)).toEqual(["d", "b", "e", "a", "c"]);
    // Original array is untouched
    expect(items.map((item) => item.id)).toEqual(["a", "b", "c", "d", "e"]);
  });

  it("handles empty inputs cleanly in sortWithPinnedModels", () => {
    const items = [{ id: "x" }, { id: "y" }];
    expect(sortWithPinnedModels([], ["x"], ["y"])).toEqual([]);
    expect(sortWithPinnedModels(items, [], [])).toEqual(items);
  });

  it("wires favorite star toggle accessibility attributes and pinned ordering in ModelPicker.tsx", () => {
    const pickerSource = readFileSync("src/page/components/ModelPicker.tsx", "utf-8");
    expect(pickerSource).toContain("sortWithPinnedModels");
    expect(pickerSource).toContain("toggleFavoriteModel");
    expect(pickerSource).toContain("picker-favorite-toggle");
    expect(pickerSource).toMatch(/aria-pressed=/);
    expect(pickerSource).toMatch(/aria-label=/);
  });
});
