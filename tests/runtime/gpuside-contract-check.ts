// tests/runtime/gpuside-contract-check.ts (T1322):
// Verifies shared control helpers and contracts extracted between gpuside.ts and alone.ts.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { classifyError, recoveryActionsFor } from "../../src/page/recovery.ts";
import {
  aloneHolds,
  aloneVerdict,
  BOTH_ON_8,
  cpuReadBytes,
  formatPlacementTelemetry,
  gpuPacking,
  OUTSIDE_VOCABULARY,
  placer,
  ROTATE_MOST,
  rotatedBlockUnfit,
  weightsPlace,
} from "../../src/runtime/forward/alone.ts";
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


// T1701: alone.ts boundary guards (rotatedBlockUnfit, weightsPlace, placer, aloneVerdict, aloneHolds, gpuPacking)
{
  assert.equal(rotatedBlockUnfit(0), false);
  assert.equal(rotatedBlockUnfit(32), false);
  assert.equal(rotatedBlockUnfit(ROTATE_MOST), false);
  for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, -32, 16, 48, 32.5, ROTATE_MOST * 2]) {
    assert.equal(rotatedBlockUnfit(bad), true, `rotatedBlockUnfit must reject ${String(bad)}`);
  }

  const GiB = 2 ** 30;
  const both = weightsPlace({ cpu: 1 * GiB, gpu: 1 * GiB, deviceMemory: 8, eligible: true });
  assert.equal(both.mode, "both");
  assert.equal(both.gpuRoom, BOTH_ON_8 - 1 * GiB);
  const gpuOnly = weightsPlace({ cpu: 4 * GiB, gpu: 3 * GiB, deviceMemory: 8, eligible: true });
  assert.equal(gpuOnly.mode, "gpu");
  const cpuFallback = weightsPlace({ cpu: 4 * GiB, gpu: 3 * GiB, deviceMemory: 8, eligible: false });
  assert.equal(cpuFallback.mode, "cpu");
  const nanMem = weightsPlace({ cpu: 0.5 * GiB, gpu: 0.5 * GiB, deviceMemory: Number.NaN, eligible: true });
  assert.equal(nanMem.mode, "both");
  const tel = formatPlacementTelemetry({ cpu: 1 * GiB, gpu: 1 * GiB, deviceMemory: 8, eligible: true }, both);
  assert.ok(tel.line.includes("mode=both") && tel.line.includes("device=8GiB"));

  const place = placer([[100, 300], [500, 600]]);
  assert.equal(place(50), 50);
  assert.equal(place(300), 100);
  assert.equal(place(700), 400);

  const infVerdict = aloneVerdict({
    size: 1e9,
    layerWeights: 1e9,
    cpu: { GBps: Number.POSITIVE_INFINITY, promptGMACs: Number.NaN },
    gpu: { stepMs: 10, promptMs: 5 },
  });
  assert.equal(infVerdict.cpuFaster, false);
  assert.equal(aloneHolds({ key: "k1", cpu: { GBps: 10, promptGMACs: 50 } }, "k1", { GBps: 10, promptGMACs: 50 }), true);
  assert.equal(aloneHolds({ key: "k1", cpu: { GBps: 10, promptGMACs: 50 } }, "k2", { GBps: 10, promptGMACs: 50 }), false);
  assert.throws(() => gpuPacking("unsupported_dtype"), /takes no matrix/);
  assert.equal(cpuReadBytes(1000, "float32"), 1000);
}

console.log("gpuside-contract-check: ok (shared gpuside/alone contract & helpers verified)");
