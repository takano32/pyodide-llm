// tests/runtime/atomics-recovery-check.ts (T1089):
// SharedArrayBuffer parallel worker (shared & shared64) Atomics.wait / Atomics.notify
// timeout, heartbeat liveness, hung-worker deadlock detection, clean QUIT teardown,
// and post-recovery control-area reuse tests.
//
//   node tests/runtime/atomics-recovery-check.ts

import assert from "node:assert/strict";
import { Worker } from "node:worker_threads";
import { controlArea } from "../../src/runtime/forward/control.ts";
import { ACTIVE, CONTROL_BYTES, COUNTER, FINISHED, GEN, QUIT, TOTAL, WAKE } from "../../src/runtime/jobs.ts";

const WORKER_SCRIPT = `
const { parentPort, workerData } = require("node:worker_threads");
const { memory, share, mode, WAKE, GEN, QUIT, COUNTER, FINISHED, ACTIVE, TOTAL, CONTROL_BYTES } = workerData;
const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
parentPort.postMessage("ready");

let gen = Atomics.load(ctl, WAKE + share);
for (;;) {
  Atomics.wait(ctl, WAKE + share, gen);
  gen = Atomics.load(ctl, WAKE + share);
  if (Atomics.load(ctl, QUIT)) break;
  if (gen & 1) continue;
  Atomics.add(ctl, ACTIVE, 1);
  if (mode === "hang") {
    // Simulate a hung/stalled worker that stops reporting FINISHED until QUIT wakes it.
    if (Atomics.sub(ctl, ACTIVE, 1) === 1) Atomics.notify(ctl, ACTIVE);
    continue;
  }
  if (Atomics.load(ctl, GEN) === gen) {
    const total = Atomics.load(ctl, TOTAL);
    for (let c = Atomics.add(ctl, COUNTER, 1); c < total; c = Atomics.add(ctl, COUNTER, 1)) {
      if (Atomics.add(ctl, FINISHED, 1) + 1 === total) Atomics.notify(ctl, FINISHED);
    }
  }
  if (Atomics.sub(ctl, ACTIVE, 1) === 1) Atomics.notify(ctl, ACTIVE);
}
parentPort.postMessage("exited");
`;

function spawnHelper(memory: WebAssembly.Memory, share: number, mode: "normal" | "hang"): Promise<{ worker: Worker; exited: Promise<void> }> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(WORKER_SCRIPT, {
      eval: true,
      workerData: { memory, share, mode, WAKE, GEN, QUIT, COUNTER, FINISHED, ACTIVE, TOTAL, CONTROL_BYTES },
    });
    let resolveExit!: () => void;
    const exited = new Promise<void>((r) => {
      resolveExit = r;
    });
    worker.on("message", (msg) => {
      if (msg === "ready") resolve({ worker, exited });
      if (msg === "exited") resolveExit();
    });
    worker.on("error", reject);
    worker.on("exit", () => resolveExit());
  });
}

async function runSuiteForMemory(label: string, memory: WebAssembly.Memory): Promise<void> {
  // 1. Stale control-area words from a prior crashed engine must be zeroed by controlArea()
  const rawCtl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
  rawCtl[ACTIVE] = 7;
  rawCtl[GEN] = 42;
  rawCtl[FINISHED] = 99;
  rawCtl[QUIT] = 1;

  const { ctl, waitUntil } = controlArea({ memory, sharedMemory: true, stalledMs: 120 });
  assert.ok(ctl !== null, `${label}: ctl must be non-null for sharedMemory=true`);
  assert.equal(Atomics.load(ctl, ACTIVE), 0, `${label}: ACTIVE reset to 0`);
  assert.equal(Atomics.load(ctl, GEN), 0, `${label}: GEN reset to 0`);
  assert.equal(Atomics.load(ctl, FINISHED), 0, `${label}: FINISHED reset to 0`);
  assert.equal(Atomics.load(ctl, QUIT), 0, `${label}: QUIT reset to 0`);

  // 2. Heartbeat liveness: alive word keeps moving while done word stays 0, then done flips
  {
    const beatWorker = new Worker(
      `
      const { workerData } = require("node:worker_threads");
      const ctl = new Int32Array(workerData.memory.buffer, 0, workerData.len);
      let n = 0;
      const timer = setInterval(() => {
        n += 1;
        Atomics.add(ctl, 1, 1);
        Atomics.notify(ctl, 1);
        if (n >= 4) {
          clearInterval(timer);
          Atomics.store(ctl, 0, 1);
          Atomics.notify(ctl, 0);
        }
      }, 45);
      `,
      { eval: true, workerData: { memory, len: CONTROL_BYTES / 4 } },
    );
    const ok = waitUntil(0, (seen) => seen === 1, 1);
    await beatWorker.terminate();
    assert.equal(ok, true, `${label}: heartbeat liveness must prevent premature stall timeout`);
  }

  // Re-zero control area for real helper-worker deadlock + recovery scenario
  const phase = controlArea({ memory, sharedMemory: true, stalledMs: 120 });
  assert.ok(phase.ctl !== null);
  const pCtl = phase.ctl;

  // 3. Spawn 1 healthy helper + 1 hung helper; publish 4 chunks where hung worker steals nothing and
  //    coordinator purposefully withholds 1 chunk so FINISHED stalls at 3/4 -> triggers stalledMs timeout
  const h0 = await spawnHelper(memory, 0, "hang");
  const h1 = await spawnHelper(memory, 1, "normal");

  Atomics.store(pCtl, TOTAL, 4);
  Atomics.store(pCtl, COUNTER, 1); // simulate 1 chunk lost to crashed worker (only chunks 1,2,3 remain -> FINISHED stops at 3)
  Atomics.store(pCtl, FINISHED, 0);
  Atomics.store(pCtl, GEN, 2);
  Atomics.store(pCtl, WAKE + 0, 2);
  Atomics.store(pCtl, WAKE + 1, 2);
  Atomics.notify(pCtl, WAKE + 0, 1);
  Atomics.notify(pCtl, WAKE + 1, 1);

  const t0 = performance.now();
  const completed = phase.waitUntil(FINISHED, (seen) => seen >= 4);
  const elapsed = performance.now() - t0;
  assert.equal(completed, false, `${label}: stalled phase must return false instead of deadlocking`);
  assert.ok(elapsed >= 100 && elapsed < 2000, `${label}: stall timeout elapsed=${elapsed.toFixed(0)}ms out of bounds`);
  assert.equal(Atomics.load(pCtl, FINISHED), 3, `${label}: healthy worker should have completed 3 chunks`);

  // 4. Clean QUIT teardown via Atomics.notify wakes all sleeping helpers without hanging
  Atomics.store(pCtl, QUIT, 1);
  Atomics.store(pCtl, WAKE + 0, 4);
  Atomics.store(pCtl, WAKE + 1, 4);
  Atomics.notify(pCtl, WAKE + 0);
  Atomics.notify(pCtl, WAKE + 1);
  await Promise.all([h0.exited, h1.exited]);
  await Promise.all([h0.worker.terminate(), h1.worker.terminate()]);

  // 5. Post-recovery reuse on the exact same WebAssembly.Memory with 2 healthy helpers succeeds cleanly
  const recovered = controlArea({ memory, sharedMemory: true, stalledMs: 1000 });
  assert.ok(recovered.ctl !== null);
  const rCtl = recovered.ctl;
  const r0 = await spawnHelper(memory, 0, "normal");
  const r1 = await spawnHelper(memory, 1, "normal");

  Atomics.store(rCtl, TOTAL, 16);
  Atomics.store(rCtl, COUNTER, 0);
  Atomics.store(rCtl, FINISHED, 0);
  Atomics.store(rCtl, GEN, 2);
  Atomics.store(rCtl, WAKE + 0, 2);
  Atomics.store(rCtl, WAKE + 1, 2);
  Atomics.notify(rCtl, WAKE + 0, 1);
  Atomics.notify(rCtl, WAKE + 1, 1);

  const recoveredOk = recovered.waitUntil(FINISHED, (seen) => seen >= 16);
  assert.equal(recoveredOk, true, `${label}: recovered parallel phase must complete all 16 chunks`);
  assert.equal(Atomics.load(rCtl, FINISHED), 16, `${label}: FINISHED must equal 16`);

  Atomics.store(rCtl, QUIT, 1);
  Atomics.store(rCtl, WAKE + 0, 4);
  Atomics.store(rCtl, WAKE + 1, 4);
  Atomics.notify(rCtl, WAKE + 0);
  Atomics.notify(rCtl, WAKE + 1);
  await Promise.all([r0.exited, r1.exited]);
  await Promise.all([r0.worker.terminate(), r1.worker.terminate()]);
}

const mem32 = new WebAssembly.Memory({ initial: 16, maximum: 64, shared: true });
await runSuiteForMemory("shared32", mem32);

const mem64 = new WebAssembly.Memory({ initial: 16n, maximum: 262144n, shared: true, address: "i64" });
await runSuiteForMemory("shared64", mem64);

console.log("atomics-recovery-check: ok (shared32 + shared64: stale-ctl reset, heartbeat liveness, stall timeout, QUIT notify teardown, and post-recovery reuse verified)");
