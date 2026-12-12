// tests/runtime/gpu-only-ram-reduction-check.ts (T1343): Verify bounded CPU->GPU staging
// buffer sizing and peak CPU RAM reduction metrics for GPU-only placement on 3B–7B models.
import assert from "node:assert/strict";
import {
  FLOW_BYTES_DEFAULT,
  FLOW_BYTES_MID,
  FLOW_BYTES_MOBILE,
  gpuOnlyFlowBytes,
  gpuOnlyWeights,
  measureGpuOnlyPeakRamSavings,
} from "../../src/runtime/forward/aloneplan.ts";
import type { Tensors } from "../../src/runtime/contracts/plan.ts";

// 1. Device-memory adaptive staging window
assert.equal(gpuOnlyFlowBytes(2), FLOW_BYTES_MOBILE, "2 GB mobile -> 16 MiB staging cap");
assert.equal(gpuOnlyFlowBytes(4), FLOW_BYTES_MOBILE, "4 GB mobile -> 16 MiB staging cap");
assert.equal(gpuOnlyFlowBytes(8), FLOW_BYTES_MID, "8 GB device -> 32 MiB staging cap");
assert.equal(gpuOnlyFlowBytes(16), FLOW_BYTES_DEFAULT, "16 GB desktop -> 64 MiB staging cap");
assert.equal(gpuOnlyFlowBytes(undefined), FLOW_BYTES_DEFAULT);

// 2. Peak RAM savings for 3B (~1.8 GB) and 7B (~4.2 GB) GPU-only models
const savings3B = measureGpuOnlyPeakRamSavings({
  checkpointBytes: 1_800 * 1024 * 1024,
  gpuOffloadedBytes: 1_550 * 1024 * 1024,
  deviceMemoryGb: 4,
});
assert.equal(savings3B.stagingWindowBytes, FLOW_BYTES_MOBILE);
assert.ok(savings3B.reductionPercent > 80, `3B GPU-only reduction should exceed 80%, got ${savings3B.reductionPercent}%`);

const savings7B = measureGpuOnlyPeakRamSavings({
  checkpointBytes: 4_200 * 1024 * 1024,
  gpuOffloadedBytes: 3_700 * 1024 * 1024,
  apartTableBytes: 256 * 1024 * 1024,
  deviceMemoryGb: 8,
});
assert.equal(savings7B.stagingWindowBytes, FLOW_BYTES_MID);
assert.ok(savings7B.reductionPercent > 90, `7B GPU-only reduction should exceed 90%, got ${savings7B.reductionPercent}%`);

// 3. Streaming weights through gpuOnlyWeights transfers slices and tracks bounded in-flight bytes
const memory = new WebAssembly.Memory({ initial: 4, maximum: 8 });
const tensors: Tensors = {
  rms_final_weight: { kind: "float32", offset: 0, shape: [1024], group: 0, scales: 0 },
  wq: { kind: "int8", offset: 4096, shape: [1, 64, 128], group: 64, scales: 12288 },
  wo: { kind: "int8", offset: 12800, shape: [1, 64, 128], group: 64, scales: 20992 },
};
let transferredBytes = 0;
let takenView: BigInt64Array | null = null;
const mockWorker = {
  postMessage(message: { type: string; bytes?: Uint8Array }, transfer: Transferable[]) {
    if (message.type === "weights" && message.bytes) {
      assert.equal(transfer.length, 1, "slice buffer must be transferred zero-copy");
      transferredBytes += message.bytes.byteLength;
      if (takenView) Atomics.add(takenView, 0, BigInt(message.bytes.byteLength));
    }
  },
};

const weights = gpuOnlyWeights({
  memory,
  base: 0,
  size: 21504,
  tensors,
  worker: mockWorker,
  flowBytes: FLOW_BYTES_MOBILE,
});
takenView = new BigInt64Array(weights.flow);
assert.equal(weights.flowBytes, FLOW_BYTES_MOBILE);
assert.equal(weights.stored, 4096, "only non-GPU embedding stays in CPU WASM memory");

// Stream in 4 KiB chunks
for (let offset = 0; offset < 21504; offset += 4096) {
  const len = Math.min(4096, 21504 - offset);
  const chunk = new Uint8Array(len).fill((offset / 4096) + 1);
  weights.write(offset, chunk);
  await weights.room();
}
await weights.drained();
assert.equal(transferredBytes, 17408, "all GPU-offloaded matrix bytes streamed");
assert.ok(weights.peakInFlightBytes() <= FLOW_BYTES_MOBILE, "in-flight staging stayed within mobile budget");

console.log(
  `gpu-only-ram-reduction-check: ok (3B=${savings3B.reductionPercent}% saved, 7B=${savings7B.reductionPercent}% saved, peakInFlight=${weights.peakInFlightBytes()}B)`,
);
