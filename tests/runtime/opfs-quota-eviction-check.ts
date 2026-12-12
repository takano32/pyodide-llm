// tests/runtime/opfs-quota-eviction-check.ts (T885.3.2):
// Unit contract test for OPFS quota preflight estimate, shortage formatting, LRU auto-eviction,
// protected active-model preservation, and post-eviction retry.
import assert from "node:assert/strict";
import { ensureOpfsSpace, estimateOpfsSpace, formatQuotaEvictionSuggestion, isQuotaExceededError, rollbackOnQuotaExceeded, selectLruEvictions, storageRefusedMessage } from "../../src/runtime/kept/opfs.ts";
import type { EvictionCandidate } from "../../src/runtime/kept/opfs.ts";

const GiB = 1024 * 1024 * 1024;
const MiB = 1024 * 1024;

// 1. Sufficient quota -> no eviction, no error message
{
  const est = await estimateOpfsSpace(2 * GiB, {
    headroomBytes: 64 * MiB,
    estimate: async () => ({ quota: 10 * GiB, usage: 3 * GiB }),
  });
  assert.equal(est.sufficient, true);
  assert.equal(est.deficit, 0);
  assert.equal(est.message, null);
}

// 2. Shortage detection + human-readable message formatting
{
  const est = await estimateOpfsSpace(4 * GiB, {
    headroomBytes: 64 * MiB,
    estimate: async () => ({ quota: 6 * GiB, usage: 3 * GiB }),
  });
  assert.equal(est.sufficient, false);
  assert.equal(est.deficit, 1 * GiB + 64 * MiB);
  assert.ok(est.message && est.message.includes("OPFS storage short by"), `unexpected message: ${est.message}`);
}

// 3. LRU candidate ordering: oldest saved first, tie-break larger bytes first, respect protect list
{
  const candidates: EvictionCandidate[] = [
    { name: "active-oldest", bytes: 2 * GiB, saved: 100 },
    { name: "old-small", bytes: 512 * MiB, saved: 200 },
    { name: "old-large", bytes: 1536 * MiB, saved: 200 },
    { name: "recent-model", bytes: 2 * GiB, saved: 500 },
  ];
  const plan = selectLruEvictions(candidates, 1.5 * GiB, { protect: ["active-oldest"] });
  assert.deepEqual(
    plan.evict.map((c) => c.name),
    ["old-large"],
    "must skip protected active-oldest and tie-break equal timestamp by larger bytes first",
  );
  assert.equal(plan.reclaimedBytes, 1536 * MiB);
  assert.equal(plan.sufficientAfterEviction, true);
}

// 4. ensureOpfsSpace(): shortage -> LRU eviction -> re-estimate retry succeeds
{
  const store = new Map<string, EvictionCandidate>([
    ["active-model", { name: "active-model", bytes: 1 * GiB, saved: 50 }],
    ["stale-a", { name: "stale-a", bytes: 1 * GiB, saved: 100 }],
    ["stale-b", { name: "stale-b", bytes: 1 * GiB, saved: 200 }],
    ["fresh-c", { name: "fresh-c", bytes: 1 * GiB, saved: 900 }],
  ]);
  const quota = 5 * GiB;
  const currentUsage = () => [...store.values()].reduce((sum, item) => sum + item.bytes, 0);

  const res = await ensureOpfsSpace(2 * GiB, {
    protect: ["active-model"],
    headroomBytes: 0,
    estimate: async () => ({ quota, usage: currentUsage() }),
    listKept: async () => [...store.values()],
    removeEntry: async (name) => {
      store.delete(name);
    },
  });

  assert.equal(res.ok, true, "retry after LRU eviction must succeed");
  assert.deepEqual(res.evicted, ["stale-a"], "only oldest non-protected model needed to free 1 GiB");
  assert.equal(res.reclaimedBytes, 1 * GiB);
  assert.equal(res.estimate.sufficient, true);
  assert.ok(store.has("active-model"), "protected active model must never be evicted");
  assert.ok(store.has("fresh-c"), "fresh model must remain cached");
}

// 5. Still insufficient even after evicting all non-protected models -> ok: false with clear message
{
  const store = new Map<string, EvictionCandidate>([
    ["active-model", { name: "active-model", bytes: 4 * GiB, saved: 10 }],
    ["stale-a", { name: "stale-a", bytes: 512 * MiB, saved: 20 }],
  ]);
  const quota = 5 * GiB;
  const currentUsage = () => [...store.values()].reduce((sum, item) => sum + item.bytes, 0);

  const res = await ensureOpfsSpace(3 * GiB, {
    protect: ["active-model"],
    headroomBytes: 0,
    estimate: async () => ({ quota, usage: currentUsage() }),
    listKept: async () => [...store.values()],
    removeEntry: async (name) => {
      store.delete(name);
    },
  });

  assert.equal(res.ok, false, "must report insufficient when quota still short after evicting all non-protected models");
  assert.deepEqual(res.evicted, ["stale-a"]);
  assert.ok(res.estimate.deficit > 0 && res.estimate.message !== null);
  assert.ok(store.has("active-model"), "protected model still intact");
}

// 6. T1291: QuotaExceededError detection, LRU eviction suggestion, and partial rollback
{
  const quotaErr = Object.assign(new Error("The quota has been exceeded."), { name: "QuotaExceededError" });
  const shortWriteErr = new Error("the origin private file system took only part of a write");
  const otherErr = new Error("network reset");
  assert.equal(isQuotaExceededError(quotaErr), true);
  assert.equal(isQuotaExceededError(shortWriteErr), true);
  assert.equal(isQuotaExceededError(otherErr), false);

  const candidates: EvictionCandidate[] = [
    { name: "partial-target", bytes: 500 * MiB, saved: 999 },
    { name: "oldest-model", bytes: 1 * GiB, saved: 10 },
    { name: "mid-model", bytes: 2 * GiB, saved: 20 },
  ];
  const hint = formatQuotaEvictionSuggestion(candidates, 1.5 * GiB, ["partial-target"]);
  assert.ok(hint && hint.includes("oldest-model") && hint.includes("mid-model"), `unexpected hint: ${hint}`);

  const msg = storageRefusedMessage(quotaErr, 2 * GiB, candidates.filter((c) => c.name !== "partial-target"));
  assert.ok(msg.includes("not enough browser storage") && msg.includes("oldest-model"), `unexpected msg: ${msg}`);

  const removed: string[] = [];
  const rb = await rollbackOnQuotaExceeded("partial-target", 2 * GiB, quotaErr, {
    removePartial: async (n) => { removed.push(n); },
    listKept: async () => candidates,
  });
  assert.equal(rb.isQuota, true);
  assert.equal(rb.rolledBack, true);
  assert.deepEqual(removed, ["partial-target"]);
  assert.deepEqual(rb.suggestedEvictions.map((c) => c.name), ["oldest-model", "mid-model"]);
  assert.ok(rb.message.includes("oldest-model"), `rollback message must include LRU suggestion: ${rb.message}`);
}

// 9. T1774: non-finite neededBytes/headroom/deficit guards, partial eviction resilience, and rollback listKept fallback
{
  const estNaN = await estimateOpfsSpace(Number.NaN, {
    headroomBytes: Number.NaN,
    estimate: async () => ({ quota: 2 * GiB, usage: 0 }),
  });
  assert.equal(estNaN.sufficient, true, "NaN neededBytes/headroom must default safely without NaN deficit");
  assert.equal(estNaN.deficit, 0);

  const lruNaN = selectLruEvictions(
    [{ name: "a", bytes: 100, saved: 1 }, { name: "bad-bytes", bytes: Number.NaN, saved: 0 }],
    Number.NaN,
  );
  assert.deepEqual(lruNaN.evict, [], "NaN deficit must not evict any models");
  assert.equal(lruNaN.sufficientAfterEviction, true);

  const lruBadSaved = selectLruEvictions(
    [
      { name: "nan-saved", bytes: 500, saved: Number.NaN },
      { name: "old", bytes: 500, saved: 100 },
      { name: "zero-bytes", bytes: 0, saved: 1 },
    ],
    400,
  );
  assert.deepEqual(lruBadSaved.evict.map((c) => c.name), ["old"], "finite oldest saved entry must be evicted before NaN saved");

  // ensureOpfsSpace continues evicting remaining entries when one removeEntry fails (locked by another tab)
  let availAfter = 3 * GiB;
  const removedNames: string[] = [];
  const res = await ensureOpfsSpace(2.5 * GiB, {
    headroomBytes: 0,
    estimate: async () => ({ quota: 4 * GiB, usage: 4 * GiB - availAfter + (removedNames.length ? 0 : 2 * GiB) }),
    listKept: async () => [
      { name: "locked-oldest", bytes: 1 * GiB, saved: 1 },
      { name: "unlocked-second", bytes: 1 * GiB, saved: 2 },
    ],
    removeEntry: async (n) => {
      if (n === "locked-oldest") throw new Error("NoModificationAllowedError");
      removedNames.push(n);
    },
  });
  assert.deepEqual(removedNames, ["unlocked-second"], "ensureOpfsSpace must skip locked entry and evict remaining candidates");
  assert.equal(res.evicted.length, 1);

  // rollbackOnQuotaExceeded still returns structured result if listKept throws
  const rbErr = await rollbackOnQuotaExceeded("target", 1 * GiB, new Error("QuotaExceededError"), {
    removePartial: async () => {},
    listKept: async () => { throw new Error("storage offline"); },
  });
  assert.equal(rbErr.isQuota, true);
  assert.equal(rbErr.rolledBack, true);
  assert.deepEqual(rbErr.suggestedEvictions, []);
  assert.ok(rbErr.message.includes("not enough browser storage"));
}

console.log("opfs-quota-eviction-check: ok (preflight estimate, shortage message, LRU eviction + protect + retry verified)");
