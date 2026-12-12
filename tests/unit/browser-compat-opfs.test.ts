// tests/unit/browser-compat-opfs.test.ts (T2774):
// Cross-browser compatibility tests for OPFS navigator.storage.getDirectory() and createSyncAccessHandle().

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { isSyncAccessLockContentionError, opfsOpens } from "../../src/runtime/kept/opfs.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser OPFS getDirectory & createSyncAccessHandle compatibility (T2774)", () => {
  it("opfsOpens() returns false when navigator.storage.getDirectory is absent", async () => {
    const prev = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });
    try {
      expect(await opfsOpens()).toBe(false);
    } finally {
      Object.defineProperty(globalThis, "navigator", { value: prev, configurable: true });
    }
  });

  it("opfsOpens() returns false cleanly when getDirectory() rejects (private browsing / SecurityError)", async () => {
    const prev = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", {
      value: {
        storage: {
          getDirectory: () => Promise.reject(new DOMException("SecurityError", "SecurityError")),
        },
      },
      configurable: true,
    });
    try {
      expect(await opfsOpens()).toBe(false);
    } finally {
      Object.defineProperty(globalThis, "navigator", { value: prev, configurable: true });
    }
  });

  it("isSyncAccessLockContentionError detects NoModificationAllowedError across engines", () => {
    expect(isSyncAccessLockContentionError(new DOMException("locked", "NoModificationAllowedError"))).toBe(true);
    expect(isSyncAccessLockContentionError(new Error("unrelated error"))).toBe(false);
  });

  it("opfs.ts and kv-snapshot.ts feature-detect createSyncAccessHandle before invoking it", () => {
    const opfs = fs.readFileSync(path.join(ROOT, "src/runtime/kept/opfs.ts"), "utf8");
    const kv = fs.readFileSync(path.join(ROOT, "src/runtime/worker/kv-snapshot.ts"), "utf8");
    expect(opfs).toContain('"createSyncAccessHandle" in handle && typeof handle.createSyncAccessHandle === "function"');
    expect(kv).toContain('typeof handle.createSyncAccessHandle === "function"');
  });
});
