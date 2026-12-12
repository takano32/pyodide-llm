// tests/runtime/wasm64-memory-pressure-check.ts (T1783):
// 64-bit WASM (memory64) OS physical RAM pressure detection and model-size warning thresholds.
//   node tests/runtime/wasm64-memory-pressure-check.ts
import assert from "node:assert/strict";
import {
  WASM64_HEAP_LIMIT,
  WASM64_MIN_OS_RESERVE,
  WASM64_RAM_CRITICAL_RATIO,
  WASM64_RAM_WARN_RATIO,
  checkWasm64MemoryPressure,
} from "../../src/runtime/forward/memory.ts";
import { workerHarness } from "../worker/worker-harness.ts";

const GiB = 1024 ** 3;

// ---- 1. Low-RAM 4 GiB device with >4 GiB model -> critical ----
{
  const res = checkWasm64MemoryPressure(4.2 * GiB, 0.3 * GiB, { deviceMemoryGiB: 4, shared: true });
  assert.equal(res.level, "critical");
  assert.ok(res.ratio !== null && res.ratio > 1.1);
  assert.ok(res.headroomBytes !== null && res.headroomBytes < 0);
  assert.ok(res.message && res.message.includes("critical OS RAM pressure"));
}

// ---- 2. 8 GiB RAM device transitions: safe -> warn -> critical (headroom & ratio) ----
{
  // 4.5 GiB / 8 GiB = 56.25%, headroom 3.5 GiB >= 1.5 GiB -> safe
  const safe = checkWasm64MemoryPressure(4.0 * GiB, 0.5 * GiB, { deviceMemoryGiB: 8 });
  assert.equal(safe.level, "safe");
  assert.equal(safe.message, null);

  // 5.3 GiB / 8 GiB = 66.25% (>= 65%), headroom 2.7 GiB >= 1.5 GiB -> warn
  const warn = checkWasm64MemoryPressure(4.8 * GiB, 0.5 * GiB, { deviceMemoryGiB: 8 });
  assert.equal(warn.level, "warn");
  assert.ok(warn.message && warn.message.includes("close other tabs"));

  // 6.6 GiB / 8 GiB = 82.5% (< 85%) BUT headroom 1.4 GiB < 1.5 GiB minOsReserve -> critical
  const lowHeadroom = checkWasm64MemoryPressure(6.0 * GiB, 0.6 * GiB, { deviceMemoryGiB: 8 });
  assert.equal(lowHeadroom.level, "critical");
  assert.ok(lowHeadroom.headroomBytes !== null && lowHeadroom.headroomBytes < WASM64_MIN_OS_RESERVE);

  // 7.0 GiB / 8 GiB = 87.5% (>= 85%) -> critical
  const highRatio = checkWasm64MemoryPressure(6.5 * GiB, 0.5 * GiB, { deviceMemoryGiB: 8 });
  assert.equal(highRatio.level, "critical");
  assert.ok(highRatio.ratio !== null && highRatio.ratio >= WASM64_RAM_CRITICAL_RATIO);
}

// ---- 3. 16 GiB RAM device and >16 GiB memory64 ceiling ----
{
  const safe16 = checkWasm64MemoryPressure(8.0 * GiB, 1.0 * GiB, { deviceMemoryGiB: 16 });
  assert.equal(safe16.level, "safe");

  const warn16 = checkWasm64MemoryPressure(10.0 * GiB, 1.0 * GiB, { deviceMemoryGiB: 16 });
  assert.equal(warn16.level, "warn");
  assert.ok(warn16.ratio !== null && warn16.ratio >= WASM64_RAM_WARN_RATIO);

  const crit16 = checkWasm64MemoryPressure(13.0 * GiB, 1.0 * GiB, { deviceMemoryGiB: 16 });
  assert.equal(crit16.level, "critical");

  const over16 = checkWasm64MemoryPressure(WASM64_HEAP_LIMIT, 65536, { deviceMemoryGiB: 32 });
  assert.equal(over16.level, "exceeds_limit");
  assert.ok(over16.message && over16.message.includes("16.00 GiB"));
}

// ---- 4. Unreported navigator.deviceMemory (Firefox / Safari) ----
{
  const smallUnknown = checkWasm64MemoryPressure(2.0 * GiB, 0.5 * GiB, { deviceMemoryGiB: null });
  assert.equal(smallUnknown.level, "safe");
  assert.equal(smallUnknown.deviceMemoryBytes, null);

  const largeUnknown = checkWasm64MemoryPressure(4.5 * GiB, 0.5 * GiB, { deviceMemoryGiB: undefined });
  assert.equal(largeUnknown.level, "warn");
  assert.equal(largeUnknown.deviceMemoryBytes, null);
  assert.ok(largeUnknown.message && largeUnknown.message.includes("at least 8 GiB physical RAM"));
}

// ---- 5. Invalid argument guards ----
for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
  assert.throws(() => checkWasm64MemoryPressure(bad, 0), /invalid checkpoint size/);
  assert.throws(() => checkWasm64MemoryPressure(0, bad), /invalid forward footprint/);
}
assert.throws(() => checkWasm64MemoryPressure(0, 0, { warnRatio: 0 }), /invalid warnRatio/);
assert.throws(() => checkWasm64MemoryPressure(0, 0, { warnRatio: 0.9, criticalRatio: 0.8 }), /invalid criticalRatio/);
assert.throws(() => checkWasm64MemoryPressure(0, 0, { criticalRatio: 1.1 }), /invalid criticalRatio/);
assert.throws(() => checkWasm64MemoryPressure(0, 0, { minOsReserveBytes: -1 }), /invalid minOsReserveBytes/);
console.log("ok: memory64 OS RAM pressure thresholds, unknown-RAM fallback, and input guards verified");

// ---- 6. Worker weightsBuffer integration: emits warning on low-RAM memory64 load ----
{
  const { context, run } = workerHarness();
  const warnings: string[] = [];
  const origWarn = context.console.warn;
  context.console.warn = (...args: unknown[]) => { warnings.push(args.map(String).join(" ")); };
  context.self.navigator = { deviceMemory: 4 };
  const fakeMemory = { buffer: new ArrayBuffer(65536 * 2), grow: () => 2 };
  context.stand = {
    forward: {
      pastWide: () => false,
      needsWide: () => true,
      gpuOnlyUnfit: () => "too large",
      blocksForm: () => false,
      gpuBytes: () => 0,
      footprint: () => 512 * 1024 * 1024,
      weightsPlace: () => ({ mode: "cpu", gpuRoom: 0 }),
      weightsMemory: () => ({ memory: fakeMemory, base: 64 }),
      growMemory: () => {},
      keysInHalf: () => false,
      checkWasm64MemoryPressure,
    },
  };
  run("forwardModule = stand.forward; jsKernels = { plain: {} }; wideKernels = { plain: {} }; sharedKernels = undefined; wideUpdated = undefined; llm = { OUTLIER_CHANNELS: 8, dtype_weights: () => 0 };");
  const header = [1024, 2048, 8, 8, 8, 1000, 1024];
  run(`weightsBuffer(${5 * GiB}, ${JSON.stringify(header)}, { dtype: "int8", arch: "llama" })`);
  context.console.warn = origWarn;
  assert.ok(warnings.some((w) => w.includes("memory64: critical OS RAM pressure")), `expected memory64 critical warning, got ${JSON.stringify(warnings)}`);
}
console.log("ok: worker weightsBuffer emits memory64 OS RAM pressure warning on low-RAM device");
console.log("wasm64-memory-pressure-check: ok");
