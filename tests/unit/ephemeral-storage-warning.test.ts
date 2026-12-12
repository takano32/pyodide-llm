// tests/unit/ephemeral-storage-warning.test.ts (T1315): Unit tests for private/incognito
// storage detection and compact non-persistent storage warning banner.
import { describe, expect, it } from "vitest";
import {
  PRIVATE_QUOTA_THRESHOLD_BYTES,
  detectEphemeralStorage,
  formatEphemeralStorageBannerText,
  type StorageLike,
} from "../../src/page/persistence.ts";

describe("detectEphemeralStorage (T1315)", () => {
  it("flags private/incognito mode when quota is below the private threshold", async () => {
    const incognitoStorage: StorageLike = {
      persisted: async () => false,
      persist: async () => false,
      estimate: async () => ({ usage: 0, quota: 120 * 1024 * 1024 }),
      getDirectory: async () => ({}),
    };
    const report = await detectEphemeralStorage({
      storage: incognitoStorage,
      localStorageLike: { setItem: () => {}, removeItem: () => {} },
    });
    expect(report.isEphemeral).toBe(true);
    expect(report.likelyPrivate).toBe(true);
    expect(report.reasons).toContain("private-quota");
    expect(report.quotaBytes).toBe(120 * 1024 * 1024);

    const ja = formatEphemeralStorageBannerText(report, "ja");
    const en = formatEphemeralStorageBannerText(report, "en");
    expect(ja).toContain("プライベート/シークレットモード");
    expect(en).toContain("Private/incognito");
  });

  it("flags private mode when OPFS getDirectory throws SecurityError", async () => {
    const blockedOpfs: StorageLike = {
      persisted: async () => false,
      persist: async () => false,
      estimate: async () => ({ usage: 0, quota: 2 * 1024 * 1024 * 1024 }),
      getDirectory: async () => {
        const err = new Error("SecurityError: OPFS disabled in private window");
        err.name = "SecurityError";
        throw err;
      },
    };
    const report = await detectEphemeralStorage({
      storage: blockedOpfs,
      localStorageLike: { setItem: () => {}, removeItem: () => {} },
    });
    expect(report.isEphemeral).toBe(true);
    expect(report.likelyPrivate).toBe(true);
    expect(report.reasons).toContain("opfs-blocked");
  });

  it("flags unavailable storage when navigator.storage is missing or localStorage write throws", async () => {
    const reportMissing = await detectEphemeralStorage({
      storage: undefined,
      localStorageLike: {
        setItem: () => {
          throw new Error("QuotaExceededError");
        },
        removeItem: () => {},
      },
    });
    expect(reportMissing.isEphemeral).toBe(true);
    expect(reportMissing.likelyPrivate).toBe(true);
    expect(reportMissing.persistenceStatus).toBe("unsupported");
    expect(reportMissing.reasons).toContain("storage-unavailable");
  });

  it("returns durable (non-ephemeral) for normal persistent desktop browsers", async () => {
    const normalStorage: StorageLike = {
      persisted: async () => true,
      persist: async () => true,
      estimate: async () => ({ usage: 1024, quota: PRIVATE_QUOTA_THRESHOLD_BYTES * 20 }),
      getDirectory: async () => ({}),
    };
    const report = await detectEphemeralStorage({
      storage: normalStorage,
      localStorageLike: { setItem: () => {}, removeItem: () => {} },
    });
    expect(report.isEphemeral).toBe(false);
    expect(report.likelyPrivate).toBe(false);
    expect(report.persistenceStatus).toBe("persisted");
    expect(report.reasons).toEqual([]);
    expect(formatEphemeralStorageBannerText(report, "ja")).toBeNull();
  });

  it("supports non-persistent warning when storage persistence is unsupported", async () => {
    const unsupportedStorage: StorageLike = {
      estimate: async () => ({ usage: 0, quota: 4 * 1024 * 1024 * 1024 }),
      getDirectory: async () => ({}),
    };
    const report = await detectEphemeralStorage({
      storage: unsupportedStorage,
      localStorageLike: { setItem: () => {}, removeItem: () => {} },
    });
    expect(report.isEphemeral).toBe(true);
    expect(report.likelyPrivate).toBe(false);
    expect(report.persistenceStatus).toBe("unsupported");
    expect(formatEphemeralStorageBannerText(report, "ja")).toContain("永続化が無効");
    expect(formatEphemeralStorageBannerText(report, "en")).toContain("Persistent storage is unavailable");
  });
});
