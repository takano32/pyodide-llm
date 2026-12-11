// tests/contracts/error-recovery-check.ts (T893.3.2):
// Unit tests for cause-specific error classification and one-click recovery buttons
// (network retry, OOM 6-bit reload, WebGPU fallback to CPU, OPFS cache cleanup).
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { classifyError, recoveryActionsFor, WORKER_AUTO_RESTART_MAX, WorkerCrashSupervisor } from "../../src/page/recovery.ts";

// 1. OOM classification -> 6-bit reload + retry
assert.equal(classifyError("failed to allocate memory", { memory: true }), "oom");
assert.equal(classifyError("Out of memory while allocating WASM heap"), "oom");
assert.deepEqual(
  recoveryActionsFor("Out of memory", { memory: true }).map((a) => a.kind),
  ["reload-6bit", "retry"],
);

// 2. WebGPU device lost -> CPU fallback + retry
assert.equal(classifyError("WebGPU device lost (destroyed)"), "webgpu-lost");
assert.equal(classifyError("the GPU refused a block (validation)"), "webgpu-lost");
assert.deepEqual(
  recoveryActionsFor("WebGPU device lost").map((a) => a.kind),
  ["fallback-cpu", "retry"],
);

// 3. Storage / OPFS quota -> clear cache + retry
assert.equal(classifyError("OPFS quota exceeded: insufficient free space"), "storage");
assert.deepEqual(
  recoveryActionsFor("OPFS quota exceeded").map((a) => a.kind),
  ["clear-cache", "retry"],
);

// 4. Network / timeout -> retry
assert.equal(classifyError("Failed to fetch part 003 (timed out)"), "network");
assert.deepEqual(
  recoveryActionsFor("Failed to fetch").map((a) => a.kind),
  ["retry"],
);

// 5. Fallback / other -> retry
assert.equal(classifyError("unexpected tokenizer header"), "other");
assert.deepEqual(
  recoveryActionsFor("unexpected tokenizer header").map((a) => a.kind),
  ["retry"],
);

// 6. Verify UI wiring in draw.ts and receiver.ts
const read = (rel: string) => fs.readFileSync(fileURLToPath(new URL(`../../${rel}`, import.meta.url)), "utf8");
const drawSrc = read("src/page/draw.ts");
const receiverSrc = read("src/page/receiver.ts");
assert.ok(drawSrc.includes("messageWithActions") && drawSrc.includes("recovery-btn"), "draw.ts must render .recovery-btn action buttons");
assert.ok(receiverSrc.includes('"reload-6bit"') && receiverSrc.includes('"fallback-cpu"') && receiverSrc.includes('"clear-cache"'),
  "receiver.ts must handle reload-6bit, fallback-cpu, and clear-cache actions");


// 7. T1323: WorkerCrashSupervisor bounded auto-restart, model config restore, and receiver.ts onerror cleanup
const supervisor = new WorkerCrashSupervisor({ maxAutoRestarts: WORKER_AUTO_RESTART_MAX, windowMs: 60_000 });
supervisor.recordModelConfig({ modelId: "gemma-3-1b", bits: "8" });
assert.deepEqual(supervisor.getLastModelConfig(), { modelId: "gemma-3-1b", bits: "8" });

const p1 = supervisor.handleCrash("Worker killed (OOM)", { now: 10_000 });
assert.equal(p1.errorKind, "oom");
assert.equal(p1.shouldAutoRestart, true);
assert.equal(p1.crashCount, 1);
assert.deepEqual(p1.restoreConfig, { modelId: "gemma-3-1b", bits: "8" });

const p2 = supervisor.handleCrash("Worker killed (OOM)", { now: 20_000 });
assert.equal(p2.shouldAutoRestart, true);
assert.equal(p2.crashCount, 2);

// 3rd crash within window suppresses auto-restart to prevent infinite crash loops
const p3 = supervisor.handleCrash("Worker killed (OOM)", { now: 30_000 });
assert.equal(p3.shouldAutoRestart, false);
assert.equal(p3.crashCount, 3);

// After window expires, counter resets and auto-restart is allowed again
const p4 = supervisor.handleCrash("Failed to start the worker: crashed", { now: 100_000 });
assert.equal(p4.shouldAutoRestart, true);
assert.equal(p4.crashCount, 1);

// markHealthy resets crash history
supervisor.markHealthy();
const p5 = supervisor.handleCrash("WebGPU device lost", { now: 101_000 });
assert.equal(p5.errorKind, "webgpu-lost");
assert.equal(p5.shouldAutoRestart, false);
assert.equal(p5.actions[0]?.kind, "fallback-cpu");

// Static check: receiver.ts worker.onerror unsticks loading UI and wires recovery actions
const onerrorIdx = receiverSrc.indexOf("worker.onerror = async (event)");
assert.ok(onerrorIdx >= 0, "receiver.ts defines worker.onerror");
const onerrorBody = receiverSrc.slice(onerrorIdx);
for (const snippet of [
  "loadingAwake.releaseAll()",
  "progress.hidden = true",
  "cancelLoad.hidden = true",
  "idle()",
  "select.disabled = files.disabled = false",
  "workerCrashSupervisor.handleCrash",
  "messageWithActions(",
]) {
  assert.ok(onerrorBody.includes(snippet), `receiver.ts worker.onerror missing ${snippet}`);
}

console.log("error-recovery-check: ok (OOM, WebGPU lost, OPFS storage, network, and UI recovery actions verified)");
