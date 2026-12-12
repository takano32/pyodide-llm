// tests/runtime/opfs-manifest-cache-check.ts (T1313):
// Verify lightweight manifest cache eliminates redundant O(N) OPFS directory scans.
import assert from "node:assert/strict";
import { OpfsManifestCache, invalidateOpfsManifestCache, opfs } from "../../src/runtime/kept/opfs.ts";

// 1. Unit test OpfsManifestCache TTL, upsert, remove, and storageRef isolation
{
  const cache = new OpfsManifestCache(1000);
  const sample = {
    name: "m1",
    where: "opfs" as const,
    manifest: { id: "m1", name: "Model 1", repo: "org/m1", revision: "rev1", bytes: 1024, options: {}, converter: 1, saved: 100 },
  };
  cache.set([sample], 1000, "s1");
  assert.equal(cache.get(1500, "s1")?.length, 1);
  assert.equal(cache.get(1500, "s2"), null, "different storage reference must miss cache");
  assert.equal(cache.get(2500, "s1"), null, "expired TTL must miss cache");

  cache.set([sample], 3000, "s1");
  cache.upsert({ ...sample, name: "m2" }, 3100);
  assert.equal(cache.get(3200, "s1")?.length, 2);
  cache.remove("m1");
  assert.deepEqual(
    cache.get(3200, "s1")?.map((x) => x.name),
    ["m2"],
  );
}

// 2. Integration test with 30 mock OPFS model folders: 2nd opfs.list() performs 0 directory walks
{
  let manifestReads = 0;
  let dirWalks = 0;

  const modelFolders = new Map<string, { kind: "directory"; getFileHandle(n: string): Promise<{ getFile(): Promise<{ text(): Promise<string> }> }> }>();
  for (let i = 0; i < 30; i += 1) {
    const payload = JSON.stringify({ id: `model-${i}`, name: `Model ${i}`, repo: `org/m${i}`, revision: "rev1", bytes: 4096 + i, options: {}, converter: 1, saved: 1000 + i });
    modelFolders.set(`model-${i}`, {
      kind: "directory",
      async getFileHandle(name: string) {
        assert.equal(name, "manifest.json");
        manifestReads += 1;
        return { getFile: async () => ({ text: async () => payload }) };
      },
    });
  }

  const convertedDir = {
    kind: "directory" as const,
    async *entries() {
      dirWalks += 1;
      for (const pair of modelFolders.entries()) yield pair;
    },
    async removeEntry(name: string) {
      modelFolders.delete(name);
    },
  };
  const rootDir = {
    kind: "directory" as const,
    async getDirectoryHandle(name: string) {
      assert.equal(name, "converted-v1");
      return convertedDir;
    },
  };

  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const mockStorage = { getDirectory: async () => rootDir };
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { storage: mockStorage },
  });

  try {
    invalidateOpfsManifestCache();
    const first = await opfs.list();
    assert.equal(first.length, 30);
    assert.equal(dirWalks, 1);
    assert.equal(manifestReads, 30);

    // Warm call hits lightweight manifest cache with 0 extra walks or manifest reads
    const second = await opfs.list();
    assert.equal(second.length, 30);
    assert.equal(dirWalks, 1, "warm opfs.list() must not re-walk directory");
    assert.equal(manifestReads, 30, "warm opfs.list() must not re-read manifest.json files");

    // Removing a model updates cache immediately without full rescan
    await opfs.forget("model-0");
    const afterForget = await opfs.list();
    assert.equal(afterForget.length, 29);
    assert.equal(dirWalks, 1);

    // Explicit invalidation forces a fresh scan
    invalidateOpfsManifestCache();
    const fresh = await opfs.list();
    assert.equal(fresh.length, 29);
    assert.equal(dirWalks, 2);
  } finally {
    invalidateOpfsManifestCache();
    if (prevDesc) Object.defineProperty(globalThis, "navigator", prevDesc);
  }
}

console.log("opfs-manifest-cache-check: ok (30-model cache hit = 0 extra walks, forget + invalidate verified)");
