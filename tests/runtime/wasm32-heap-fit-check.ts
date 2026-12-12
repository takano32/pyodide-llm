// tests/runtime/wasm32-heap-fit-check.ts (T1782):
// Pre-flight 32-bit WASM heap accommodation checks near 2 GiB / 4 GiB ceilings and safe error messages.
//   node tests/runtime/wasm32-heap-fit-check.ts
import assert from "node:assert/strict";
import { CONTROL_BYTES } from "../../src/runtime/jobs.ts";
import {
  WASM32_HEAP_LIMIT_2G,
  WASM32_HEAP_LIMIT_4G,
  WASM32_SAFETY_HEADROOM,
  checkWasm32HeapFit,
  needsWide,
  pastWide,
  weightsMemory,
} from "../../src/runtime/forward/memory.ts";
import { workerHarness } from "../worker/worker-harness.ts";

// ---- 1. Exact 2 GiB and 4 GiB boundary checks (ok / near_limit / exceeds_limit) ----
for (const [label, limit] of [
  ["2 GiB", WASM32_HEAP_LIMIT_2G],
  ["4 GiB", WASM32_HEAP_LIMIT_4G],
] as const) {
  for (const shared of [false, true]) {
    const base = shared ? CONTROL_BYTES : 64;
    const headroom = WASM32_SAFETY_HEADROOM;

    // Exactly at headroom boundary -> ok (remainingBytes === headroom)
    const okFit = checkWasm32HeapFit(limit - base - headroom, 0, { limitBytes: limit, shared });
    assert.equal(okFit.status, "ok", `${label} shared=${shared} at headroom boundary must be ok`);
    assert.equal(okFit.fits, true);
    assert.equal(okFit.remainingBytes, headroom);
    assert.equal(okFit.message, null);

    // 1 byte inside headroom -> near_limit
    const nearStart = checkWasm32HeapFit(limit - base - headroom + 1, 0, { limitBytes: limit, shared });
    assert.equal(nearStart.status, "near_limit", `${label} shared=${shared} 1B inside headroom must be near_limit`);
    assert.equal(nearStart.fits, true);
    assert.equal(nearStart.remainingBytes, headroom - 1);
    assert.ok(nearStart.message && nearStart.message.includes("32-bit WebAssembly heap limit"), "near_limit must include clear warning");

    // Exact ceiling (remainingBytes === 0) -> near_limit (still fits, 0 headroom)
    const atCeiling = checkWasm32HeapFit(limit - base, 0, { limitBytes: limit, shared });
    assert.equal(atCeiling.status, "near_limit", `${label} shared=${shared} exact ceiling must be near_limit`);
    assert.equal(atCeiling.fits, true);
    assert.equal(atCeiling.remainingBytes, 0);

    // 1 byte over ceiling -> exceeds_limit (no Memory64)
    const overNo64 = checkWasm32HeapFit(limit - base + 1, 0, { limitBytes: limit, shared, hasMemory64: false });
    assert.equal(overNo64.status, "exceeds_limit", `${label} shared=${shared} +1B over ceiling must exceed`);
    assert.equal(overNo64.fits, false);
    assert.equal(overNo64.remainingBytes, -1);
    assert.ok(overNo64.message && overNo64.message.includes("exceeds") && overNo64.message.includes("Chrome or Firefox"));

    // 64 KiB over ceiling -> exceeds_limit (with Memory64)
    const overWith64 = checkWasm32HeapFit(limit - base, 65536, { limitBytes: limit, shared, hasMemory64: true });
    assert.equal(overWith64.status, "exceeds_limit");
    assert.equal(overWith64.fits, false);
    assert.ok(overWith64.message && overWith64.message.includes("64-bit WebAssembly memory"));
  }
}
console.log("ok: 2 GiB and 4 GiB 32-bit WASM heap boundaries (ok / near_limit / exceeds_limit) verified");

// ---- 2. Fail-closed invalid/non-finite/negative input guards ----
for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
  assert.equal(needsWide(bad, 0), true, `needsWide(${bad}, 0) must fail closed`);
  assert.equal(needsWide(0, bad), true, `needsWide(0, ${bad}) must fail closed`);
  assert.equal(pastWide(bad, 0), true, `pastWide(${bad}, 0) must fail closed`);
  assert.equal(pastWide(0, bad), true, `pastWide(0, ${bad}) must fail closed`);
  assert.throws(() => checkWasm32HeapFit(bad, 0), /invalid checkpoint size/);
  assert.throws(() => checkWasm32HeapFit(0, bad), /invalid forward footprint/);
  assert.throws(() => weightsMemory(64, { after: bad }), /invalid forward footprint/);
  assert.throws(() => weightsMemory(64, { spare: bad }), /invalid spare bytes/);
}
assert.throws(() => checkWasm32HeapFit(0, 0, { limitBytes: 0 }), /invalid limitBytes/);
assert.throws(() => checkWasm32HeapFit(0, 0, { limitBytes: Number.NaN }), /invalid limitBytes/);
assert.throws(() => checkWasm32HeapFit(0, 0, { headroomBytes: -1 }), /invalid headroomBytes/);
console.log("ok: fail-closed non-finite/negative guards on needsWide, pastWide, weightsMemory, checkWasm32HeapFit");

// ---- 3. Worker pre-flight refusal >4 GiB without Memory64 with safe error message ----
{
  const { context, run } = workerHarness();
  let gpuCalled = false;
  context.stand = {
    forward: {
      pastWide: () => false,
      needsWide: () => true,
      gpuOnlyUnfit: () => "too large",
      gpuBytes: () => 0,
      blocksForm: () => false,
      footprint: () => 512 * 1024 * 1024,
      weightsPlace: () => { gpuCalled = true; return { mode: "cpu", gpuRoom: 0 }; },
      checkWasm32HeapFit,
    },
  };
  run("forwardModule = stand.forward; jsKernels = { plain: {} }; wideKernels = undefined; wideUpdated = undefined; llm = { OUTLIER_CHANNELS: 8, dtype_weights: () => 0 };");
  const header = [1024, 2048, 8, 8, 8, 1000, 1024];
  assert.throws(
    () => run(`weightsBuffer(${4 * 1024 ** 3}, ${JSON.stringify(header)}, { dtype: "int8", arch: "llama" })`),
    /This model needs more than 4 GB of memory.*no 64-bit WebAssembly memory.*Chrome and Firefox can/,
    "worker must refuse >4 GiB without Memory64 using safe actionable error message",
  );
  assert.equal(gpuCalled, true);
}
console.log("ok: worker weightsBuffer pre-flight >4 GiB refusal message verified");
console.log("wasm32-heap-fit-check: ok");
