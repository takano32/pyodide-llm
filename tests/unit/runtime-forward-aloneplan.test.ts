// tests/unit/runtime-forward-aloneplan.test.ts (T1702): Unit & resilience tests for src/runtime/forward/aloneplan.ts.
import { describe, expect, it } from "vitest";
import type { ToGpu } from "../../src/runtime/contracts/gpu/protocol.ts";
import type { Tensors } from "../../src/runtime/contracts/plan.ts";
import {
  FLOW_BYTES_DEFAULT,
  FLOW_BYTES_MID,
  FLOW_BYTES_MOBILE,
  gpuOnlyFlowBytes,
  gpuOnlyPlan,
  gpuOnlyWeights,
  measureGpuOnlyPeakRamSavings,
  type StackFact,
  stackPlacesOf,
} from "../../src/runtime/forward/aloneplan.ts";

function makeHeader(layers = 2): number[] {
  // [dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len]
  return [64, 128, layers, 4, 2, 256, 128];
}

describe("gpuOnlyFlowBytes & measureGpuOnlyPeakRamSavings", () => {
  it("selects adaptive staging budgets and guards invalid deviceMemoryGb", () => {
    expect(gpuOnlyFlowBytes(2)).toBe(FLOW_BYTES_MOBILE);
    expect(gpuOnlyFlowBytes(4)).toBe(FLOW_BYTES_MOBILE);
    expect(gpuOnlyFlowBytes(6)).toBe(FLOW_BYTES_MID);
    expect(gpuOnlyFlowBytes(8)).toBe(FLOW_BYTES_MID);
    expect(gpuOnlyFlowBytes(16)).toBe(FLOW_BYTES_DEFAULT);
    expect(gpuOnlyFlowBytes(undefined)).toBe(FLOW_BYTES_DEFAULT);
    expect(gpuOnlyFlowBytes(0)).toBe(FLOW_BYTES_DEFAULT);
    expect(gpuOnlyFlowBytes(-4)).toBe(FLOW_BYTES_DEFAULT);
    expect(gpuOnlyFlowBytes(Number.NaN)).toBe(FLOW_BYTES_DEFAULT);
    expect(gpuOnlyFlowBytes(Number.POSITIVE_INFINITY)).toBe(FLOW_BYTES_DEFAULT);
  });

  it("clamps negative, overflowing, and non-finite savings inputs safely", () => {
    const clean = measureGpuOnlyPeakRamSavings({
      checkpointBytes: 500 * 1024 * 1024,
      gpuOffloadedBytes: 400 * 1024 * 1024,
      apartTableBytes: 50 * 1024 * 1024,
      deviceMemoryGb: 4,
    });
    expect(clean.stagingWindowBytes).toBe(FLOW_BYTES_MOBILE);
    expect(clean.cpuFullPeakBytes).toBe(500 * 1024 * 1024);
    expect(clean.gpuOnlyPeakBytes).toBe(50 * 1024 * 1024 + FLOW_BYTES_MOBILE);
    expect(clean.savedBytes).toBe(500 * 1024 * 1024 - clean.gpuOnlyPeakBytes);
    expect(clean.reductionPercent).toBeGreaterThan(80);

    const overflow = measureGpuOnlyPeakRamSavings({
      checkpointBytes: 100,
      gpuOffloadedBytes: 500,
      apartTableBytes: 200,
    });
    expect(overflow.cpuFullPeakBytes).toBe(100);
    expect(overflow.savedBytes).toBe(0);
    expect(overflow.reductionPercent).toBe(0);

    const nonFinite = measureGpuOnlyPeakRamSavings({
      checkpointBytes: Number.NaN,
      gpuOffloadedBytes: Number.POSITIVE_INFINITY,
      apartTableBytes: -100,
    });
    expect(nonFinite.cpuFullPeakBytes).toBe(0);
    expect(nonFinite.savedBytes).toBe(0);
    expect(nonFinite.reductionPercent).toBe(0);
    expect(Number.isFinite(nonFinite.gpuOnlyPeakBytes)).toBe(true);
  });
});

describe("gpuOnlyWeights routing, boundaries, error handling, and cleanup", () => {
  it("routes CPU bytes into WASM memory, streams GPU holes to worker, and skips apart range", async () => {
    const memory = new WebAssembly.Memory({ initial: 2, maximum: 2 });
    const tensors: Tensors = {
      rms_final_weight: { kind: "float32", offset: 0, shape: [16], group: 0, scales: 0 },
      wq: { kind: "int8", offset: 64, shape: [1, 4, 32], group: 32, scales: 192 },
    };
    // wq occupies [64, 192) for values and [192, 208) for 4 float32 scales; apart covers [208, 256)
    const posted: { offset: number; bytes: Uint8Array }[] = [];
    let takenView: BigInt64Array | null = null;
    const worker = {
      postMessage(msg: ToGpu, transfer: Transferable[]) {
        if (msg.type === "weights") {
          expect(transfer.length).toBe(1);
          posted.push({ offset: msg.offset, bytes: new Uint8Array(msg.bytes) });
          if (takenView) {
            Atomics.add(takenView, 0, BigInt(msg.bytes.byteLength));
            Atomics.notify(takenView, 0);
          }
        }
      },
    };

    const weights = gpuOnlyWeights({
      memory,
      base: 32,
      size: 320,
      tensors,
      worker,
      apart: [208, 256],
      flowBytes: 1024,
    });
    takenView = new BigInt64Array(weights.flow);
    expect(weights.stored).toBe(128); // 64 (before wq) + 64 (after apart [256..320))

    // Empty write is a no-op
    weights.write(0, new Uint8Array(0));
    expect(posted.length).toBe(0);

    const payload = new Uint8Array(320);
    for (let i = 0; i < payload.length; i++) payload[i] = (i * 7) & 0xff;
    weights.write(0, payload);

    await weights.room();
    await weights.drained();
    expect(weights.lost()).toBeUndefined();
    expect(weights.peakInFlightBytes()).toBe(0);

    // Verify CPU prefix [0..64) and suffix [256..320) landed compactly at base=32
    const memView = new Uint8Array(memory.buffer, 32, 128);
    expect(Array.from(memView.subarray(0, 64))).toEqual(Array.from(payload.subarray(0, 64)));
    expect(Array.from(memView.subarray(64, 128))).toEqual(Array.from(payload.subarray(256, 320)));

    // Verify GPU worker received wq bytes and did NOT receive apart [208..256)
    const gpuTotal = posted.reduce((sum, p) => sum + p.bytes.byteLength, 0);
    expect(gpuTotal).toBe(144);
    expect(posted.every((p) => p.offset < 208 || p.offset >= 256)).toBe(true);
  });

  it("validates invalid constructor and write boundaries", () => {
    const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
    const tensors: Tensors = {
      wq: { kind: "int8", offset: 0, shape: [1, 4, 32], group: 32, scales: 128 },
    };
    const noopWorker = { postMessage(_msg: ToGpu, _transfer: Transferable[]) {} };

    expect(() =>
      gpuOnlyWeights({ memory, base: -1, size: 256, tensors, worker: noopWorker }),
    ).toThrow(Error);
    expect(() =>
      gpuOnlyWeights({ memory, base: 0, size: -10, tensors, worker: noopWorker }),
    ).toThrow(Error);
    expect(() =>
      gpuOnlyWeights({ memory, base: 0, size: 256, tensors, worker: noopWorker, flowBytes: 0 }),
    ).toThrow(Error);
    expect(() =>
      gpuOnlyWeights({ memory, base: 0, size: 256, tensors, worker: noopWorker, apart: [100, 50] }),
    ).toThrow(Error);
    // Hole bytes (144) exceed size (64)
    expect(() =>
      gpuOnlyWeights({ memory, base: 0, size: 64, tensors, worker: noopWorker }),
    ).toThrow(Error);

    const w = gpuOnlyWeights({ memory, base: 0, size: 256, tensors, worker: noopWorker });
    expect(() => w.write(-1, new Uint8Array(8))).toThrow(Error);

    // Out-of-bounds write into WASM memory
    const nearEnd = gpuOnlyWeights({
      memory,
      base: memory.buffer.byteLength - 4,
      size: 256,
      tensors: {},
      worker: noopWorker,
    });
    expect(() => nearEnd.write(0, new Uint8Array(16))).toThrow(Error);
  });

  it("handles worker.postMessage failure cleanly and transitions to lost state", async () => {
    const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
    const tensors: Tensors = {
      wq: { kind: "int8", offset: 0, shape: [1, 4, 32], group: 32, scales: 128 },
    };
    const failingWorker = {
      postMessage(_msg: ToGpu, _transfer: Transferable[]) {
        throw new Error("worker terminated");
      },
    };
    const w = gpuOnlyWeights({ memory, base: 0, size: 256, tensors, worker: failingWorker });
    expect(() => w.write(0, new Uint8Array(256))).toThrow("worker terminated");
    expect(w.lost()).toContain("worker terminated");
    await expect(w.drained()).rejects.toThrow("worker terminated");
    await expect(w.room()).rejects.toThrow("worker terminated");
  });

  it("immediately wakes fallback waiters and cleans timers on gone() when Atomics.waitAsync is absent", async () => {
    const origDesc = Object.getOwnPropertyDescriptor(Atomics, "waitAsync");
    Object.defineProperty(Atomics, "waitAsync", { value: undefined, writable: true, configurable: true });
    try {
      const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
      const tensors: Tensors = {
        wq: { kind: "int8", offset: 0, shape: [1, 4, 32], group: 32, scales: 128 },
      };
      let calls = 0;
      const silentWorker = {
        postMessage(_msg: ToGpu, _transfer: Transferable[]) {
          calls += 1;
        },
      };
      const w = gpuOnlyWeights({ memory, base: 0, size: 256, tensors, worker: silentWorker, flowBytes: 16 });
      w.write(0, new Uint8Array(256));
      expect(calls).toBeGreaterThan(0);

      const drainedPromise = w.drained();
      const roomPromise = w.room();
      setTimeout(() => w.gone("device lost"), 5);

      await expect(drainedPromise).rejects.toThrow("device lost");
      await expect(roomPromise).rejects.toThrow("device lost");

      // Subsequent writes drop GPU posts once lost
      const before = calls;
      w.write(0, new Uint8Array(256));
      expect(calls).toBe(before);
    } finally {
      if (origDesc) Object.defineProperty(Atomics, "waitAsync", origDesc);
    }
  });
});

describe("stackPlacesOf & gpuOnlyPlan", () => {
  it("computes stack places for uniform, per-layer, wide-head, shared-KV, and double-FFN layers", () => {
    const uniform: StackFact[] = [
      { kind: "attention", wide: false, stack: 0, kept: 0, double: false, ffn: 0 },
      { kind: "attention", wide: false, stack: 1, kept: 1, double: false, ffn: 1 },
    ];
    expect(stackPlacesOf(uniform, false)).toEqual({});
    expect(stackPlacesOf(uniform, true).per_layer_projection).toEqual([0, -1]);

    const heterogeneous: StackFact[] = [
      { kind: "attention", wide: false, stack: 0, kept: 0, double: false, ffn: 0 },
      { kind: "attention", wide: true, stack: 0, kept: -1, double: true, ffn: 0 },
    ];
    const places = stackPlacesOf(heterogeneous, false);
    expect(places.wq).toEqual([0, -1]);
    expect(places.wq_wide).toEqual([-1, 0]);
    expect(places.wk_wide).toEqual([-1, -1]);
    expect(places.w1).toEqual([0, -1]);
    expect(places.w1_double).toEqual([-1, 0]);
  });

  it("builds valid GPU-only plans for tied/untied tables and per-layer packings, and rejects invalid tensors", () => {
    const header = makeHeader(2);
    const tiedTensors: Tensors = {
      token_embedding_table: { kind: "int8", offset: 0, scales: 16384, group: 32, shape: [256, 64] },
      wq: { kind: "int8", offset: 32768, scales: 40960, group: 32, shape: [2, 64, 64] },
    };
    const tiedPlan = gpuOnlyPlan(header, tiedTensors);
    expect(tiedPlan.layers).toBe(2);
    expect(tiedPlan.tables.embedding).toBeNull();
    expect(tiedPlan.tables.classifier.rows).toBe(256);
    expect(tiedPlan.matrices.wq.layers).toEqual([
      [32768, 40960],
      [32768 + 4096, 40960 + (4096 / 32) * 4],
    ]);

    // Untied wcls + per-layer mixed packings
    const untiedTensors: Tensors = {
      token_embedding_table: { kind: "int8", offset: 0, scales: 16384, group: 32, shape: [256, 64] },
      wcls: { kind: "int8", offset: 20000, scales: 36384, group: 32, shape: [256, 64] },
      wq: {
        kind: "int8",
        offset: 40000,
        scales: 48000,
        group: 32,
        shape: [2, 64, 64],
        layers: [
          { kind: "int8", offset: 40000, scales: 48000 },
          { kind: "Q4_K", offset: 45000, scales: 50000 },
        ],
      },
    };
    const untiedPlan = gpuOnlyPlan(header, untiedTensors);
    expect(untiedPlan.tables.embedding).not.toBeNull();
    expect(untiedPlan.matrices.wq.packing).toBe("layers");
    expect(untiedPlan.matrices.wq.layers).toEqual([
      [40000, 48000],
      [45000, 50000],
    ]);

    // Error guards
    expect(() => gpuOnlyPlan(makeHeader(-1), tiedTensors)).toThrow(Error);
    expect(() => gpuOnlyPlan(header, {})).toThrow("missing token_embedding_table");
    expect(() =>
      gpuOnlyPlan(header, {
        token_embedding_table: { kind: "int8", offset: 0, scales: 100, group: 32, shape: [256, 64] },
        wq: { kind: "float32", offset: 1000, scales: 0, group: 0, shape: [2, 64, 64] },
      }),
    ).toThrow("unpacked matrix kind");
    expect(() =>
      gpuOnlyPlan(header, {
        token_embedding_table: { kind: "int8", offset: 0, scales: 100, group: 32, shape: [256, 64] },
        wq: { kind: "int8", offset: 1000, scales: 2000, group: 0, shape: [2, 64, 64] },
      }),
    ).toThrow(Error);
    expect(() =>
      gpuOnlyPlan(header, {
        token_embedding_table: { kind: "int8", offset: 0, scales: 100, group: 32, shape: [256] },
      }),
    ).toThrow(Error);
  });
});
