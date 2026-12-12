// tests/worker/worker-burst-order-check.ts (T1781):
// Race-free ordering and resource cleanup verification under 100+ rapid back-to-back
// `load` / `generate` / `stop` / `cancel` messages sent to src/runtime/worker.ts.
//   node tests/worker/worker-burst-order-check.ts
import assert from "node:assert/strict";
import { workerHarness } from "./worker-harness.ts";

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const smallModel = (idx: number) => ({
  id: `model-${idx}`,
  name: `Model ${idx}`,
  checkpoint: `model-${idx}`,
  tokenizer: `model-${idx}.tokenizer.bin`,
  bytes: 64,
  options: {},
});

// ---- 1. 100 rapid `load` bursts: strict serialization (max concurrency 1), superseded loads short-circuit cleanly
{
  const { context, messages, run } = workerHarness();
  let activeLoads = 0;
  let maxConcurrentLoads = 0;
  const startedIds: number[] = [];
  const completedIds: number[] = [];

  context.stand = {
    load: async (_model: unknown, signal: AbortSignal, id: number) => {
      activeLoads++;
      maxConcurrentLoads = Math.max(maxConcurrentLoads, activeLoads);
      startedIds.push(id);
      try {
        await new Promise<void>((resolve, reject) => {
          if (signal.aborted) { reject(signal.reason); return; }
          const onAbort = () => { clearTimeout(timer); reject(signal.reason); };
          signal.addEventListener("abort", onAbort, { once: true });
          const timer = setTimeout(() => {
            signal.removeEventListener("abort", onAbort);
            resolve();
          }, 8);
        });
        completedIds.push(id);
        context.postMessage({ type: "ready", load: id });
      } finally {
        activeLoads--;
      }
    },
  };
  run("initialized = Promise.resolve(); load = stand.load;");

  const promises: Promise<void>[] = [];
  for (let i = 1; i <= 100; i++) {
    promises.push(context.onmessage({ data: { type: "load", load: i, search: "", model: smallModel(i) } }));
  }
  await Promise.all(promises);

  assert.equal(maxConcurrentLoads, 1, "loads must never overlap concurrently");
  assert.deepEqual(completedIds, [100], "only the final load #100 should complete");
  assert.equal(startedIds.at(-1), 100, `final load #100 must run last (started=${startedIds.length})`);
  for (let i = 1; i < startedIds.length; i++) assert.ok(startedIds[i] > startedIds[i - 1], "loads must start in strictly increasing order");
  assert.equal(run("loading"), undefined, "loading controller must be cleared after burst settles");
  const errors = messages.filter((m) => m.type === "error");
  assert.deepEqual(errors, [], `cancelled loads must not emit errors, got ${JSON.stringify(errors)}`);
  const readies = messages.filter((m) => m.type === "ready").map((m) => m.load);
  assert.deepEqual(readies, [100], "only load #100 may post ready");
  console.log(`ok: 100 rapid load burst serialized cleanly (started=${startedIds.length}, completed=${completedIds.join(",")})`);
}

// ---- 2. 100 interleaved `generate` / `stop` / `load` / `cancel` bursts: zero overlap, zero leaked generators, clean post-storm recovery
{
  const { context, messages, run } = workerHarness();
  let activeOps = 0;
  let maxConcurrentOps = 0;
  let piecesCreated = 0;
  let piecesDestroyed = 0;
  let piecesReturned = 0;

  const makeFakeLlama = (tag: string) => ({
    stats: { toJs: () => ({ prompt_tokens: 1, generated_tokens: 2, prompt_s: 0.01, decode_s: 0.01 }) },
    destroy() {},
    generate: {
      callKwargs: (_prompt: string, _opts: unknown) => {
        piecesCreated++;
        let step = 0;
        let destroyed = false;
        return {
          next() {
            if (destroyed) throw new Error("used after destroy");
            if (step >= 3) return { done: true, value: undefined };
            step++;
            return { done: false, value: `${tag}:${step}` };
          },
          return() {
            piecesReturned++;
          },
          destroy() {
            if (!destroyed) {
              destroyed = true;
              piecesDestroyed++;
            }
          },
        };
      },
    },
  });

  context.stand = {
    load: async (model: { id: string }, signal: AbortSignal, id: number) => {
      activeOps++;
      maxConcurrentOps = Math.max(maxConcurrentOps, activeOps);
      try {
        await sleep(2);
        signal.throwIfAborted();
        context.stand.currentLlama = makeFakeLlama(model.id);
        run("adopted({ llama: stand.currentLlama })");
        context.postMessage({ type: "ready", load: id });
      } finally {
        activeOps--;
      }
    },
  };
  run("initialized = Promise.resolve(); load = stand.load;");

  // Prime with an initial loaded model
  await context.onmessage({ data: { type: "load", load: 1, search: "", model: smallModel(1) } });

  const storm: Promise<void>[] = [];
  for (let i = 1; i <= 100; i++) {
    const mod = i % 4;
    if (mod === 1) {
      storm.push(context.onmessage({ data: { type: "generate", prompt: `p-${i}` } }));
    } else if (mod === 2) {
      storm.push(context.onmessage({ data: { type: "stop" } }));
    } else if (mod === 3) {
      storm.push(context.onmessage({ data: { type: "load", load: 100 + i, search: "", model: smallModel(100 + i) } }));
    } else {
      storm.push(context.onmessage({ data: { type: "cancel" } }));
    }
  }
  await Promise.all(storm);

  assert.equal(maxConcurrentOps, 1, "load operations must stay strictly serialized under mixed bursts");
  assert.equal(piecesDestroyed, piecesCreated, `every Python generator proxy must be destroyed (${piecesDestroyed}/${piecesCreated})`);
  assert.equal(piecesReturned, piecesCreated, `every Python generator proxy must be closed (${piecesReturned}/${piecesCreated})`);
  assert.equal(run("generating"), undefined, "generating must be undefined after storm settles");
  assert.equal(run("loading"), undefined, "loading must be undefined after storm settles");
  assert.equal(run("genAbort"), undefined, "genAbort must be undefined after storm settles");

  // Post-storm recovery: fresh load + generate must succeed and post done
  const beforeRecovery = messages.length;
  await context.onmessage({ data: { type: "load", load: 999, search: "", model: smallModel(999) } });
  await context.onmessage({ data: { type: "generate", prompt: "final check" } });
  const afterMsgs = messages.slice(beforeRecovery);
  assert.ok(afterMsgs.some((m) => m.type === "ready" && m.load === 999), "post-storm load must emit ready");
  assert.ok(afterMsgs.some((m) => m.type === "done"), "post-storm generate must complete with done");
  assert.equal(piecesDestroyed, piecesCreated, "post-storm generator proxy must also be destroyed");
  console.log(`ok: 100 interleaved generate/stop/load/cancel burst race-free (generators=${piecesCreated}, all destroyed, post-storm recovery ok)`);
}

console.log("worker-burst-order-check: ok");
