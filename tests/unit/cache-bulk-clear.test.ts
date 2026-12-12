// tests/unit/cache-bulk-clear.test.ts (T1318): Unit tests for scoped bulk cache deletion
// ("all" vs "temp-only"), confirmation dialog gating, and immediate post-clear quota refresh.
import { describe, expect, it } from "vitest";
import {
  type StorageLike,
  type StorageSummary,
  buildCacheClearConfirmation,
  executeBulkCacheClear,
} from "../../src/page/persistence.ts";

describe("Bulk cache clear confirmation & quota refresh (T1318)", () => {
  it("builds localized confirmation dialog metadata for all vs temp-only scopes", () => {
    const stats = {
      modelCount: 2,
      tempCount: 3,
      modelBytes: 600_000_000,
      tempBytes: 150_000_000,
    };
    const allJa = buildCacheClearConfirmation("all", stats, "ja");
    expect(allJa.bytesToFree).toBe(750_000_000);
    expect(allJa.message).toContain("2 件");
    expect(allJa.message).toContain("3 件");

    const tempJa = buildCacheClearConfirmation("temp-only", stats, "ja");
    expect(tempJa.bytesToFree).toBe(150_000_000);
    expect(tempJa.modelCount).toBe(0);
    expect(tempJa.message).toContain("保存済みモデルは保持されます");

    const tempEn = buildCacheClearConfirmation("temp-only", stats, "en");
    expect(tempEn.message).toContain("Saved models will be kept");
  });

  it("aborts cleanly with zero deletions when user cancels confirmation", async () => {
    const deleted: string[] = [];
    const outcome = await executeBulkCacheClear("all", {
      listModels: async () => [{ name: "m1", bytes: 500_000_000 }],
      listTempFiles: async () => [{ name: "p1.tmp", bytes: 50_000_000 }],
      deleteModel: async (n) => {
        deleted.push(n);
        return true;
      },
      deleteTempFile: async (n) => {
        deleted.push(n);
        return true;
      },
      confirm: () => false,
    });
    expect(outcome.cancelled).toBe(true);
    expect(outcome.removedModels).toBe(0);
    expect(outcome.removedTempFiles).toBe(0);
    expect(outcome.afterStorage).toBeNull();
    expect(deleted).toEqual([]);
  });

  it("deletes only temporary files in temp-only mode and immediately refreshes quota", async () => {
    let usage = 700_000_000;
    const storage: StorageLike = {
      persisted: async () => true,
      estimate: async () => ({ usage, quota: 4_000_000_000 }),
    };
    const deletedModels: string[] = [];
    const deletedTemps: string[] = [];
    let refreshed: StorageSummary | null = null;

    const outcome = await executeBulkCacheClear("temp-only", {
      listModels: async () => [{ name: "qwen", bytes: 500_000_000 }],
      listTempFiles: async () => [{ name: "partial-1", bytes: 200_000_000 }],
      deleteModel: async (n) => {
        deletedModels.push(n);
        return true;
      },
      deleteTempFile: async (n) => {
        deletedTemps.push(n);
        usage -= 200_000_000;
        return true;
      },
      confirm: () => true,
      storage,
      onRefreshQuota: (summary) => {
        refreshed = summary;
      },
    });

    expect(outcome.cancelled).toBe(false);
    expect(outcome.removedModels).toBe(0);
    expect(outcome.removedTempFiles).toBe(1);
    expect(outcome.freedBytes).toBe(200_000_000);
    expect(deletedModels).toEqual([]);
    expect(deletedTemps).toEqual(["partial-1"]);
    expect(refreshed).not.toBeNull();
    expect(outcome.afterStorage?.keptBytes).toBe(500_000_000);
    expect(outcome.afterStorage?.freeBytes).toBe(3_500_000_000);
    expect(outcome.afterStorage?.label).toContain("3.5 GB");
  });

  it("deletes all models and temp files in all mode and refreshes quota to 0 kept", async () => {
    let usage = 800_000_000;
    const storage: StorageLike = {
      persisted: async () => true,
      estimate: async () => ({ usage, quota: 2_000_000_000 }),
    };
    const outcome = await executeBulkCacheClear("all", {
      listModels: async () => [
        { name: "m1", bytes: 400_000_000 },
        { name: "m2", bytes: 300_000_000 },
      ],
      listTempFiles: async () => [{ name: "t1", bytes: 100_000_000 }],
      deleteModel: async () => {
        usage -= 350_000_000;
        return true;
      },
      deleteTempFile: async () => {
        usage -= 100_000_000;
        return true;
      },
      confirm: () => true,
      storage,
    });

    expect(outcome.cancelled).toBe(false);
    expect(outcome.removedModels).toBe(2);
    expect(outcome.removedTempFiles).toBe(1);
    expect(outcome.freedBytes).toBe(800_000_000);
    expect(outcome.afterStorage?.keptBytes).toBe(0);
    expect(outcome.afterStorage?.freeBytes).toBe(2_000_000_000);
  });
});
