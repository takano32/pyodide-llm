// tests/unit/browser-compat-storage-estimate.test.ts (T2795):
// Cross-browser compatibility tests for navigator.storage.estimate() & persist() fallback.

import { describe, expect, it } from "vitest";
import {
  checkStoragePersistence,
  inspectStorage,
  requestStoragePersistence,
} from "../../src/page/persistence.ts";

describe("Cross-browser navigator.storage.estimate() & persist() fallback (T2795)", () => {
  it("returns 'unsupported' cleanly when navigator.storage is undefined (non-secure / older WebKit)", async () => {
    expect(await checkStoragePersistence(undefined)).toBe("unsupported");
    expect(await requestStoragePersistence(undefined)).toBe("unsupported");

    const summary = await inspectStorage(250_000_000, undefined);
    expect(summary.status).toBe("unsupported");
    expect(summary.freeBytes).toBeUndefined();
    expect(summary.label).toContain("Total: 250 MB");
    expect(summary.label).toContain("Persistence unsupported");
  });

  it("handles SecurityError rejections from estimate() / persist() / persisted() without throwing", async () => {
    const throwingStorage = {
      persisted: async () => {
        throw new DOMException("Denied in private browsing", "SecurityError");
      },
      persist: async () => {
        throw new DOMException("Denied in private browsing", "SecurityError");
      },
      estimate: async () => {
        throw new DOMException("Unavailable", "SecurityError");
      },
    };
    expect(await checkStoragePersistence(throwingStorage)).toBe("unsupported");
    expect(await requestStoragePersistence(throwingStorage)).toBe("unsupported");
    const summary = await inspectStorage(100_000_000, throwingStorage);
    expect(summary.status).toBe("unsupported");
    expect(summary.quotaBytes).toBeUndefined();
  });

  it("reports quota, free space, and persisted/denied states accurately when supported", async () => {
    const granted = {
      persisted: async () => false,
      persist: async () => true,
      estimate: async () => ({ usage: 500_000_000, quota: 4_500_000_000 }),
    };
    expect(await checkStoragePersistence(granted)).toBe("denied");
    expect(await requestStoragePersistence(granted)).toBe("persisted");

    const summary = await inspectStorage(500_000_000, {
      ...granted,
      persisted: async () => true,
    });
    expect(summary.status).toBe("persisted");
    expect(summary.freeBytes).toBe(4_000_000_000);
    expect(summary.label).toContain("Free: 4.0 GB");
    expect(summary.label).toContain("Persistent");
  });
});
