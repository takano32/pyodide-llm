// tests/runtime/gpuside-contract-check.ts (T1322):
// Verifies shared control helpers and contracts extracted between gpuside.ts and alone.ts.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { classifyError, recoveryActionsFor } from "../../src/page/recovery.ts";
import { aloneVerdict, gpuPacking, OUTSIDE_VOCABULARY } from "../../src/runtime/forward/alone.ts";
import {
  buildGpuTokensPlan,
  nextRecheckSide,
  resolveNoGpuReason,
} from "../../src/runtime/forward/gpusidehelpers.ts";
import { REASONS } from "../../src/runtime/forward/reasons.ts";

// 1. resolveNoGpuReason matches REASONS
assert.equal(resolveNoGpuReason(true), REASONS.notUsedInRound);
assert.equal(resolveNoGpuReason(false), REASONS.noWebGpu);

// 2. nextRecheckSide schedules recheck cleanly and resets counter
{
  let since = 0;
  let recheck: "cpu" | "gpu" | null = null;
  for (let i = 0; i < 3; i++) {
    const r = nextRecheckSide(true, false, true, since, 4, recheck, false);
    assert.equal(r.triggered, false);
    since = r.since;
    recheck = r.recheck;
  }
  const hit = nextRecheckSide(true, false, true, since, 4, recheck, false);
  assert.equal(hit.triggered, true);
  assert.equal(hit.recheck, "cpu");
  assert.equal(hit.since, 0);

  // Suppressed while always=true or searching=true
  const sup = nextRecheckSide(true, true, false, 10, 4, null, false);
  assert.equal(sup.triggered, false);
  const searching = nextRecheckSide(true, false, false, 3, 4, null, true);
  assert.equal(searching.triggered, false);
}

// 3. buildGpuTokensPlan preserves alone.ts gpuPacking contract
{
  const plan = buildGpuTokensPlan(
    { dim: 64, vocab: 128, sharedClassifier: false, softcap: 0 },
    {
      base: 1024,
      embedding: { kind: "int8", offset: 256, scales: 512, shape: [128, 64] },
      wcls: { rows: 128, n: 64, kind: "int8", layer: () => [2048, 4096], layers: null },
      finalW: 64,
      finalB: 0,
      positions: 0,
      channels: [1, 3],
    },
    8192,
    4,
  );
  assert.equal(plan.classifier.packing, gpuPacking("int8"));
  assert.deepEqual(plan.classifier.at, [2048, 4096]);
  assert.equal(plan.embedding?.packing, gpuPacking("int8"));
  assert.deepEqual(plan.embedding?.at, [1280, 1536]);
  assert.equal(plan.outliers, true);
  assert.equal(plan.most, 4);
}

// 4. alone.ts shared constants & verdict remain coherent
assert.ok(OUTSIDE_VOCABULARY.includes("not finite"));
assert.equal(gpuPacking("Q4_K"), "Q4_K");
const v = aloneVerdict({ size: 1e9, layerWeights: 9e8, cpu: { GBps: 20, promptGMACs: 100 }, gpu: { stepMs: 10, promptMs: 5 } });
assert.equal(v.cpuFaster, false);
assert.ok(v.cpu > v.gpu);


// T1052: GPUDevice.lost / refused token classification & in-flight waiter wake contract
for (const msg of [
  "the GPU was lost (unknown: TDR timeout on Mali)",
  "the GPU refused a token (validation error)",
  "The GPU stopped (device lost), and this model's weights were on it alone",
]) {
  assert.equal(classifyError(msg), "webgpu-lost", `must classify as webgpu-lost: ${msg}`);
  const actions = recoveryActionsFor(msg);
  assert.equal(actions[0]?.kind, "fallback-cpu", `first recovery action must be fallback-cpu for: ${msg}`);
}
const gpusideSource = readFileSync("src/runtime/forward/gpuside.ts", "utf8");
assert.match(gpusideSource, /function wakeInFlightGpuAsFailed/, "gpuside.ts must define wakeInFlightGpuAsFailed");
assert.match(gpusideSource, /Atomics\.notify\(ctl, GPU_DONE\)/, "gpuside.ts must wake Atomics.wait on device.lost");

console.log("gpuside-contract-check: ok (shared gpuside/alone contract & helpers verified)");
