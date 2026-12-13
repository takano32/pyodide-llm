// T2052: Audit & behavioral unit tests for src/page/persistence.ts — storage quota/persistence,
// ephemeral/private detection, legacy key migration, bulk cache clear, in-memory fallback,
// lazy-load boundary, a11y/i18n, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  IN_MEMORY_FALLBACK_MAX_MODEL_BYTES,
  PRIVATE_QUOTA_THRESHOLD_BYTES,
  STORAGE_KEYS,
  type StorageMigrationStore,
  assessInMemoryModelFallback,
  buildCacheClearConfirmation,
  canonicalStorageKey,
  checkStoragePersistence,
  detectEphemeralStorage,
  executeBulkCacheClear,
  formatEphemeralStorageBannerText,
  formatStorageBytesCompact,
  inspectStorage,
  migrateLegacyStorageKeys,
  persistenceBadge,
  requestStoragePersistence,
} from "../../src/page/persistence.ts";

const SOURCE_PATH = path.resolve(process.cwd(), "src/page/persistence.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function makeMigrationStore(initial: Record<string, string> = {}): {
  store: StorageMigrationStore;
  data: Map<string, string>;
} {
  const data = new Map<string, string>(Object.entries(initial));
  const store: StorageMigrationStore = {
    get length() {
      return data.size;
    },
    key(index: number) {
      return Array.from(data.keys())[index] ?? null;
    },
    getItem(k: string) {
      return data.get(k) ?? null;
    },
    setItem(k: string, v: string) {
      data.set(k, v);
    },
    removeItem(k: string) {
      data.delete(k);
    },
  };
  return { store, data };
}

describe("src/page/persistence.ts static audit contracts (T2052)", () => {
  it("keeps a minimal lazy-load boundary and satisfies strict TypeScript cleanliness", () => {
    const clean = stripComments(SOURCE);
    const imports = Array.from(SOURCE.matchAll(/^import\s+.*?from\s+["']([^"']+)["'];/gm)).map((m) => m[1]);
    expect(imports).toEqual(["../runtime/failure.ts"]);

    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
  });

  it("uses accessible live-region attributes, XSS-safe textContent, and zero fixed-width inline styles", () => {
    expect(SOURCE).toContain('banner.setAttribute("role", "status")');
    expect(SOURCE).toContain('banner.setAttribute("aria-live", "polite")');
    expect(SOURCE).toContain('dismissBtn.type = "button"');
    expect(SOURCE).toContain("Dismiss storage warning");
    expect(SOURCE).toContain("ストレージ警告を閉じる");
    expect(SOURCE).not.toContain("innerHTML");
    expect(SOURCE).not.toMatch(/\.style\.width\s*=/);
  });
});

describe("storage persistence, quota inspection, and ephemeral detection (T2052)", () => {
  it("handles persisted, denied, unsupported, and throwing navigator.storage APIs", async () => {
    expect(await checkStoragePersistence(undefined)).toBe("unsupported");
    expect(await checkStoragePersistence({ persisted: async () => true, persist: async () => true })).toBe("persisted");
    expect(await checkStoragePersistence({ persisted: async () => false, persist: async () => false })).toBe("denied");
    expect(
      await checkStoragePersistence({
        persisted: async () => {
          throw new Error("blocked");
        },
      }),
    ).toBe("unsupported");

    expect(await requestStoragePersistence({ persisted: async () => false, persist: async () => true })).toBe(
      "persisted",
    );
    expect(await requestStoragePersistence({ persisted: async () => false, persist: async () => false })).toBe(
      "denied",
    );
    expect(await requestStoragePersistence({})).toBe("unsupported");

    expect(formatStorageBytesCompact(2.5e9)).toBe("2.5 GB");
    expect(formatStorageBytesCompact(512e6)).toBe("512 MB");
    expect(persistenceBadge("persisted")).toBe("Persistent");
    expect(persistenceBadge("denied")).toBe("Not persistent");
    expect(persistenceBadge("unsupported")).toBe("Persistence unsupported");
  });

  it("computes non-negative freeBytes and summary labels in inspectStorage()", async () => {
    const summary = await inspectStorage(200e6, {
      persisted: async () => true,
      persist: async () => true,
      estimate: async () => ({ quota: 2e9, usage: 500e6 }),
    });
    expect(summary.status).toBe("persisted");
    expect(summary.freeBytes).toBe(1.5e9);
    expect(summary.label).toBe("Total: 200 MB · Free: 1.5 GB · Persistent");

    const clamped = await inspectStorage(100e6, {
      persisted: async () => false,
      persist: async () => false,
      estimate: async () => ({ quota: 100e6, usage: 150e6 }),
    });
    expect(clamped.freeBytes).toBe(0);
  });

  it("detects private-quota, opfs-blocked, and localStorage-probe failures with ja/en banner text", async () => {
    const privateReport = await detectEphemeralStorage({
      storage: {
        persisted: async () => false,
        persist: async () => false,
        estimate: async () => ({ quota: PRIVATE_QUOTA_THRESHOLD_BYTES - 1024, usage: 0 }),
        getDirectory: async () => {
          throw new Error("SecurityError");
        },
      },
      localStorageLike: null,
    });
    expect(privateReport.isEphemeral).toBe(true);
    expect(privateReport.likelyPrivate).toBe(true);
    expect(privateReport.reasons).toContain("private-quota");
    expect(privateReport.reasons).toContain("opfs-blocked");
    expect(formatEphemeralStorageBannerText(privateReport, "ja")).toContain("プライベート/シークレット");
    expect(formatEphemeralStorageBannerText(privateReport, "en")).toContain("Private/incognito");

    const durableReport = await detectEphemeralStorage({
      storage: {
        persisted: async () => true,
        persist: async () => true,
        estimate: async () => ({ quota: 8e9, usage: 1e6 }),
        getDirectory: async () => ({}),
      },
      localStorageLike: { setItem() {}, removeItem() {} },
    });
    expect(durableReport.isEphemeral).toBe(false);
    expect(formatEphemeralStorageBannerText(durableReport, "en")).toBeNull();
  });
});

describe("legacy key migration, bulk cache clear, and in-memory fallback (T2052)", () => {
  it("migrates legacy keys losslessly without overwriting existing canonical keys", () => {
    expect(canonicalStorageKey("model")).toBe(STORAGE_KEYS.model);
    expect(canonicalStorageKey(STORAGE_KEYS.model)).toBe(STORAGE_KEYS.model);

    const { store, data } = makeMigrationStore({
      model: "stories15M",
      offline: "1",
      [STORAGE_KEYS.offline]: "0",
      "gpu:adapter1": "fast",
      "threads:tiny": "4",
    });

    const res = migrateLegacyStorageKeys(store, { removeLegacy: true });
    expect(res.errors).toEqual([]);
    expect(res.skipped).toContain("offline");
    expect(data.get(STORAGE_KEYS.offline)).toBe("0");
    expect(data.get(STORAGE_KEYS.model)).toBe("stories15M");
    expect(data.has("model")).toBe(false);
    expect(data.get("pyodide-llm:gpu:adapter1")).toBe("fast");
    expect(data.get("pyodide-llm:threads:tiny")).toBe("4");
  });

  it("handles scoped bulk cache clear ('temp-only' and 'all'), cancellation, and quota refresh", async () => {
    const dialogEn = buildCacheClearConfirmation(
      "temp-only",
      { modelCount: 2, tempCount: 3, modelBytes: 500e6, tempBytes: 50e6 },
      "en",
    );
    expect(dialogEn.bytesToFree).toBe(50e6);
    expect(dialogEn.title).toContain("temporary");

    const refreshed = vi.fn();
    const cancelled = await executeBulkCacheClear("all", {
      listModels: async () => [{ name: "m1", bytes: 100e6 }],
      listTempFiles: async () => [{ name: "t1", bytes: 10e6 }],
      deleteModel: async () => true,
      deleteTempFile: async () => true,
      confirm: () => false,
      onRefreshQuota: refreshed,
    });
    expect(cancelled.cancelled).toBe(true);
    expect(cancelled.freedBytes).toBe(0);
    expect(refreshed).not.toHaveBeenCalled();

    const cleared = await executeBulkCacheClear("all", {
      listModels: async () => [{ name: "m1", bytes: 100e6 }],
      listTempFiles: async () => [{ name: "t1", bytes: 10e6 }],
      deleteModel: async () => true,
      deleteTempFile: async () => true,
      confirm: () => true,
      storage: { persisted: async () => true, persist: async () => true, estimate: async () => ({ quota: 4e9, usage: 0 }) },
      onRefreshQuota: refreshed,
    });
    expect(cleared.cancelled).toBe(false);
    expect(cleared.removedModels).toBe(1);
    expect(cleared.removedTempFiles).toBe(1);
    expect(cleared.freedBytes).toBe(110e6);
    expect(refreshed).toHaveBeenCalledTimes(1);
  });

  it("assesses OPFS-unsupported in-memory fallback limits and bilingual warnings", () => {
    const okOpfs = assessInMemoryModelFallback({ opfsSupported: true, modelBytes: 2e9 });
    expect(okOpfs.mode).toBe("opfs");
    expect(okOpfs.exceedsLimit).toBe(false);
    expect(okOpfs.warning).toBeNull();

    const lowRam = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 300 * 1024 * 1024,
      deviceMemoryGb: 1,
      locale: "en",
    });
    expect(lowRam.mode).toBe("in-memory-fallback");
    expect(lowRam.maxRecommendedModelBytes).toBe(128 * 1024 * 1024);
    expect(lowRam.exceedsLimit).toBe(true);
    expect(lowRam.warning).toContain("OPFS is unsupported");

    const highRam = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 100 * 1024 * 1024,
      deviceMemoryGb: 16,
      locale: "ja",
    });
    expect(highRam.maxRecommendedModelBytes).toBe(IN_MEMORY_FALLBACK_MAX_MODEL_BYTES);
    expect(highRam.exceedsLimit).toBe(false);
    expect(highRam.warning).toBeNull();
  });
});
