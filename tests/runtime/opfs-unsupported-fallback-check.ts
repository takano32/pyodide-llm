// tests/runtime/opfs-unsupported-fallback-check.ts (T1319): Verify OPFS & kept.ts gracefully
// fall back without throwing when navigator.storage / OPFS / Cache API are unavailable.
import assert from "node:assert/strict";
import { invalidateOpfsManifestCache, listPartials, opfs, opfsOpens } from "../../src/runtime/kept/opfs.ts";
import { keptModels } from "../../src/runtime/kept.ts";

const originalNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
const originalCachesDesc = Object.getOwnPropertyDescriptor(globalThis, "caches");

try {
  // Simulate legacy browser with no navigator.storage and no Cache API
  Object.defineProperty(globalThis, "navigator", {
    value: { userAgent: "LegacyBrowser/1.0" },
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "caches", {
    value: undefined,
    configurable: true,
    writable: true,
  });
  invalidateOpfsManifestCache();

  assert.equal(await opfsOpens(), false, "opfsOpens() must return false when OPFS is absent");
  assert.deepEqual(await opfs.list(), [], "opfs.list() must return [] without throwing");
  assert.equal(await opfs.open("tiny-lm"), undefined, "opfs.open() must return undefined without throwing");
  assert.deepEqual(await listPartials(), [], "listPartials() must return [] without throwing");
  assert.deepEqual(await keptModels(), [], "keptModels() must return [] without throwing");

  // Also verify when navigator.storage.getDirectory exists but throws SecurityError
  Object.defineProperty(globalThis, "navigator", {
    value: {
      storage: {
        getDirectory: async () => {
          const err = new Error("OPFS blocked");
          err.name = "SecurityError";
          throw err;
        },
      },
    },
    configurable: true,
    writable: true,
  });
  invalidateOpfsManifestCache();
  assert.equal(await opfsOpens(), false, "opfsOpens() must return false on SecurityError");
  assert.deepEqual(await opfs.list(), [], "opfs.list() must return [] on SecurityError");

  console.log("opfs-unsupported-fallback-check: ok");
} finally {
  if (originalNavDesc) Object.defineProperty(globalThis, "navigator", originalNavDesc);
  if (originalCachesDesc) Object.defineProperty(globalThis, "caches", originalCachesDesc);
  invalidateOpfsManifestCache();
}
