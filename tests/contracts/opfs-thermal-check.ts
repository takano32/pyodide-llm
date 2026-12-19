// tests/contracts/opfs-thermal-check.ts (T931.3.1, T931.3.3):
// Verifies OPFS GC under mixed healthy/incomplete/corrupt/orphan entries,
// broken-cache repair -> one-click refetch controller flow, thermal badge text, and DOM hooks.

import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  formatBytesCompact,
  OpfsRepairController,
  type OpfsGcStore,
  type OpfsModelEntry,
  planOpfsGcClient,
  runSafeOpfsGc,
} from "../../src/page/opfs-repair.ts";
import { thermalBadgeText } from "../../src/page/thermal-badge.ts";

async function main(): Promise<void> {
  // 1. T931.3.1: Mixed healthy + incomplete + corrupt + orphan files GC plan & execution
  const modelDirs: Record<string, OpfsModelEntry> = {
    "healthy-model": {
      manifest: { version: 1, chunks: 2, total_bytes: 2048 },
      files: {
        "manifest.json": 120,
        "chunk.000": 1024,
        "chunk.001": 1024,
        "chunk.001.tmp": 256,
      },
    },
    "interrupted-model": {
      manifest: { version: 1, chunks: 3, total_bytes: 3072 },
      files: {
        "manifest.json": 120,
        "chunk.000": 1024,
      },
    },
    "corrupt-model": {
      manifest: { version: 1, files: ["w.000", "w.001"], total_bytes: 2000 },
      files: {
        "w.000": 1000,
        "w.001": 500,
      },
    },
    "stale-version": {
      manifest: { version: 0, chunks: 1, total_bytes: 512 },
      files: {
        "chunk.000": 512,
      },
    },
  };
  const rootFiles: Record<string, number> = {
    "aborted.part": 640,
    "active.lock": 32,
    "keep.txt": 10,
  };

  const plan = planOpfsGcClient(modelDirs, rootFiles);
  assert.deepEqual(plan.healthyModels, ["healthy-model"]);
  assert.deepEqual(
    plan.brokenModels.map((b) => [b.modelId, b.status]),
    [
      ["corrupt-model", "corrupt"],
      ["interrupted-model", "incomplete"],
      ["stale-version", "version_mismatch"],
    ],
  );
  assert.ok(plan.deletePaths.includes("healthy-model/chunk.001.tmp"));
  assert.ok(!plan.deletePaths.includes("healthy-model/chunk.000"));
  assert.ok(plan.deletePaths.includes("interrupted-model/chunk.000"));
  assert.ok(plan.deletePaths.includes("aborted.part"));
  assert.ok(plan.deletePaths.includes("active.lock"));
  assert.ok(!plan.deletePaths.includes("keep.txt"));

  const deleted: string[] = [];
  const store: OpfsGcStore = {
    async listEntries() {
      return { modelDirs, rootFiles };
    },
    async deletePath(path: string) {
      deleted.push(path);
    },
  };

  // Run GC under OPFS_GC_LOCK via runSafeOpfsGc
  const gcOutcome = await runSafeOpfsGc(store);
  assert.equal(gcOutcome.deletedPaths.length, plan.deletePaths.length);
  assert.equal(deleted.length, plan.deletePaths.length);
  assert.equal(gcOutcome.reclaimedBytes, plan.reclaimableBytes);
  assert.ok(formatBytesCompact(gcOutcome.reclaimedBytes).endsWith("KiB"));

  // 2. T931.3.3: Broken-cache repair -> one-click refetch regression flow
  const controller = new OpfsRepairController();
  const repairOutcome = await controller.repair(store);
  assert.equal(repairOutcome.brokenModels.length, 3);
  assert.equal(controller.getBrokenModels().length, 3);

  const refetched: string[] = [];
  const targets = await controller.refetchBroken((modelId) => {
    refetched.push(modelId);
  });
  assert.deepEqual(targets, ["corrupt-model", "interrupted-model", "stale-version"]);
  assert.deepEqual(refetched, targets);
  assert.equal(controller.getBrokenModels().length, 0);

  // 3. T931.2.3: Thermal badge text states
  assert.equal(
    thermalBadgeText({
      state: "nominal",
      recentTps: 20,
      baselineTps: 20,
      ratio: 1,
      recommendedThreads: 4,
      recommendedBatch: 64,
      changed: false,
    }),
    "",
  );
  assert.match(
    thermalBadgeText({
      state: "throttled",
      recentTps: 9,
      baselineTps: 20,
      ratio: 0.45,
      recommendedThreads: 2,
      recommendedBatch: 32,
      changed: true,
    }),
    /2T \/ B32/,
  );
  assert.match(
    thermalBadgeText({
      state: "recovering",
      recentTps: 18,
      baselineTps: 20,
      ratio: 0.9,
      recommendedThreads: 3,
      recommendedBatch: 48,
      changed: true,
    }),
    /3T \/ B48/,
  );

  // 4. DOM hooks in index.html & styles in chat.css
  const html = readFileSync("index.html", "utf-8");
  for (const id of ["thermal-badge", "opfs-repair-btn", "opfs-refetch-btn"]) {
    assert.ok(html.includes(`id="${id}"`), `index.html missing #${id}`);
  }
  const css = readProductionChatCssBundle();
  assert.ok(css.includes(".thermal-badge"), "chat.css missing .thermal-badge");
  assert.ok(css.includes("#opfs-repair-btn"), "chat.css missing #opfs-repair-btn");


  // 5. T1293: Zero-byte chunk, per-file size mismatch, partial delete failure & partial refetch recovery
  const edgePlan = planOpfsGcClient({
    "zero-chunk": {
      manifest: { version: 1, chunks: 2, total_bytes: 100 },
      files: { "chunk.000": 0, "chunk.001": 100 },
    },
    "swapped-sizes": {
      manifest: {
        version: 1,
        files: ["a.bin", "b.bin"],
        total_bytes: 300,
        file_sizes: { "a.bin": 150, "b.bin": 150 },
      },
      files: { "a.bin": 100, "b.bin": 200 },
    },
  });
  assert.deepEqual(edgePlan.healthyModels, []);
  assert.deepEqual(
    edgePlan.brokenModels.map((b) => [b.modelId, b.status]),
    [
      ["swapped-sizes", "corrupt"],
      ["zero-chunk", "corrupt"],
    ],
  );

  // Partial delete failure continues cleaning remaining orphans & accurately counts reclaimedBytes
  const partialDeleted: string[] = [];
  const flakyStore: OpfsGcStore = {
    async listEntries() {
      return {
        modelDirs: {},
        rootFiles: { "locked.part": 500, "clean.tmp": 200 },
      };
    },
    async deletePath(path: string) {
      if (path === "locked.part") throw new Error("NoModificationAllowedError");
      partialDeleted.push(path);
    },
  };
  const partialOutcome = await runSafeOpfsGc(flakyStore);
  assert.deepEqual(partialDeleted, ["clean.tmp"]);
  assert.equal(partialOutcome.reclaimedBytes, 200);
  assert.equal(partialOutcome.failedDeletes.length, 1);
  assert.equal(partialOutcome.failedDeletes[0].path, "locked.part");

  // Partial refetch failure keeps only un-refetched models for retry
  const retryCtrl = new OpfsRepairController();
  await retryCtrl.repair(store);
  const attempts: string[] = [];
  let failOnce = true;
  await assert.rejects(
    retryCtrl.refetchBroken((id) => {
      attempts.push(id);
      if (id === "interrupted-model" && failOnce) {
        failOnce = false;
        throw new Error("network dropped");
      }
    }),
    /network dropped/,
  );
  // First model succeeded and was removed; remaining two stay queued
  assert.deepEqual(
    retryCtrl.getBrokenModels().map((b) => b.modelId),
    ["interrupted-model", "stale-version"],
  );
  const resumed = await retryCtrl.refetchBroken((id) => {
    attempts.push(`retry:${id}`);
  });
  assert.deepEqual(resumed, ["interrupted-model", "stale-version"]);
  assert.equal(retryCtrl.getBrokenModels().length, 0);

  console.log("opfs-thermal-check: OK (GC plan, repair->refetch, thermal badge, DOM hooks)");
}

await main();
