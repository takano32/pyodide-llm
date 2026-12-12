// tests/runtime/worker-pool-degradation-check.ts (T1344): Verify worker pool spawn
// retry, progressive thread-count degradation (8 -> 4 -> 2 -> 1), and zero worker leaks.
import assert from "node:assert/strict";

if (!("self" in globalThis)) {
  Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true, writable: true });
}

const { buildThreadDegradationLadder, spawnWorkerPoolWithDegradation } = await import(
  "../../src/runtime/worker/pool.ts"
);

// 1. Ladder construction
assert.deepEqual(buildThreadDegradationLadder(8), [8, 4, 2, 1]);
assert.deepEqual(buildThreadDegradationLadder(6), [6, 4, 2, 1]);
assert.deepEqual(buildThreadDegradationLadder(4), [4, 2, 1]);
assert.deepEqual(buildThreadDegradationLadder(1), [1]);

// 2. Transient failure recovers on retry at the same thread count with zero leaked workers
{
  let alive = 0;
  let failedOnce = false;
  const res = await spawnWorkerPoolWithDegradation(
    4,
    async (index) => {
      if (!failedOnce && index === 2) {
        failedOnce = true;
        throw new Error("transient worker init timeout");
      }
      alive += 1;
      return {
        terminate() {
          alive -= 1;
        },
      };
    },
    { retriesPerLevel: 1 },
  );
  assert.equal(res.effectiveThreads, 4);
  assert.equal(res.degraded, false);
  assert.equal(res.workers.length, 3);
  assert.equal(alive, 3, "partial workers from failed attempt were terminated");
  for (const w of res.workers) w.terminate();
  assert.equal(alive, 0);
}

// 3. Memory-capped device supporting at most 3 helper workers degrades 8 -> 4 safely
{
  let alive = 0;
  const MAX_HELPERS = 3;
  const res = await spawnWorkerPoolWithDegradation(
    8,
    async () => {
      if (alive >= MAX_HELPERS) {
        throw new Error("RangeError: Out of memory creating Worker");
      }
      alive += 1;
      return {
        terminate() {
          alive -= 1;
        },
      };
    },
    { retriesPerLevel: 1 },
  );
  assert.equal(res.requestedThreads, 8);
  assert.equal(res.effectiveThreads, 4);
  assert.equal(res.degraded, true);
  assert.equal(res.workers.length, 3);
  assert.equal(alive, 3, "no leaked workers across 8->4 degradation");
  for (const w of res.workers) w.terminate();
  assert.equal(alive, 0);
}

// 4. Severe OOM where zero helpers can spawn degrades 8 -> 4 -> 2 -> 1 cleanly
{
  let alive = 0;
  const res = await spawnWorkerPoolWithDegradation(
    8,
    async () => {
      throw new Error("Out of memory");
    },
    { retriesPerLevel: 0 },
  );
  assert.equal(res.effectiveThreads, 1);
  assert.equal(res.degraded, true);
  assert.equal(res.workers.length, 0);
  assert.equal(res.attempts, 3, "attempted 8, 4, 2 before falling back to 1");
  assert.equal(alive, 0);
}

console.log("worker-pool-degradation-check: ok");
