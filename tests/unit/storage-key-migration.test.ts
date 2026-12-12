// tests/unit/storage-key-migration.test.ts (T1316): Unit tests for unified storage key naming
// conventions and lossless legacy-key migration across persistence.ts and remembered.ts.
import { describe, expect, it } from "vitest";
import {
  EPHEMERAL_BANNER_DISMISS_KEY,
  LEGACY_STORAGE_KEY_MAP,
  STORAGE_KEY_PREFIX,
  STORAGE_KEYS,
  type StorageMigrationStore,
  canonicalStorageKey,
  migrateLegacyStorageKeys,
} from "../../src/page/persistence.ts";

class MemoryStorage implements StorageMigrationStore {
  private map = new Map<string, string>();
  constructor(initial: Record<string, string> = {}) {
    for (const [k, v] of Object.entries(initial)) this.map.set(k, v);
  }
  get length(): number {
    return this.map.size;
  }
  key(index: number): string | null {
    return Array.from(this.map.keys())[index] ?? null;
  }
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
}

describe("Storage key naming convention & legacy migration (T1316)", () => {
  it("enforces the pyodide-llm: prefix across all canonical keys", () => {
    for (const value of Object.values(STORAGE_KEYS)) {
      expect(value.startsWith(STORAGE_KEY_PREFIX)).toBe(true);
    }
    expect(canonicalStorageKey("model")).toBe("pyodide-llm:model");
    expect(canonicalStorageKey("pyodide-llm:model")).toBe("pyodide-llm:model");
    expect(LEGACY_STORAGE_KEY_MAP[EPHEMERAL_BANNER_DISMISS_KEY]).toBe(
      STORAGE_KEYS.ephemeralBannerDismissed,
    );
  });

  it("migrates static and dynamic legacy keys losslessly without removing legacy keys by default", () => {
    const store = new MemoryStorage({
      model: '{"id":"qwen2.5-0.5b","kept":true}',
      offline: "off",
      "benchmark:cpu": '{"gbps":12.5}',
      "gpu:usage": '{"prompt":10,"written":20}',
      "gpu:qwen2.5-0.5b": '{"key":"adapter-1"}',
      "threads:qwen2.5-0.5b:8:8:UA": "4",
      [EPHEMERAL_BANNER_DISMISS_KEY]: "1",
      unrelated: "keep-me",
    });

    const res = migrateLegacyStorageKeys(store);
    expect(res.errors).toEqual([]);
    expect(res.migrated).toHaveLength(7);
    expect(store.getItem(STORAGE_KEYS.model)).toBe('{"id":"qwen2.5-0.5b","kept":true}');
    expect(store.getItem(STORAGE_KEYS.offline)).toBe("off");
    expect(store.getItem(STORAGE_KEYS.cpuSpeed)).toBe('{"gbps":12.5}');
    expect(store.getItem(STORAGE_KEYS.gpuUsage)).toBe('{"prompt":10,"written":20}');
    expect(store.getItem("pyodide-llm:gpu:qwen2.5-0.5b")).toBe('{"key":"adapter-1"}');
    expect(store.getItem("pyodide-llm:threads:qwen2.5-0.5b:8:8:UA")).toBe("4");
    expect(store.getItem(STORAGE_KEYS.ephemeralBannerDismissed)).toBe("1");
    // Legacy keys preserved when removeLegacy is false
    expect(store.getItem("model")).toBe('{"id":"qwen2.5-0.5b","kept":true}');
    expect(store.getItem("unrelated")).toBe("keep-me");
  });

  it("is idempotent and never overwrites an existing canonical key with a stale legacy value", () => {
    const store = new MemoryStorage({
      model: '{"id":"old-model","kept":false}',
      [STORAGE_KEYS.model]: '{"id":"new-model","kept":true}',
    });
    const res = migrateLegacyStorageKeys(store);
    expect(res.migrated).toEqual([]);
    expect(res.skipped).toContain("model");
    expect(store.getItem(STORAGE_KEYS.model)).toBe('{"id":"new-model","kept":true}');
  });

  it("removes legacy keys when removeLegacy is enabled and tolerates QuotaExceededError", () => {
    const store = new MemoryStorage({
      offline: "off",
      model: '{"id":"m1","kept":true}',
    });
    const res = migrateLegacyStorageKeys(store, { removeLegacy: true });
    expect(res.migrated).toHaveLength(2);
    expect(store.getItem("offline")).toBeNull();
    expect(store.getItem(STORAGE_KEYS.offline)).toBe("off");

    const throwingStore: StorageMigrationStore = {
      length: 1,
      key: (i) => (i === 0 ? "model" : null),
      getItem: (k) => (k === "model" ? '{"id":"m1"}' : null),
      setItem: () => {
        throw new Error("QuotaExceededError");
      },
      removeItem: () => {},
    };
    const errRes = migrateLegacyStorageKeys(throwingStore);
    expect(errRes.migrated).toEqual([]);
    expect(errRes.errors.length).toBe(1);
    expect(errRes.errors[0]).toContain("QuotaExceededError");
  });
});
