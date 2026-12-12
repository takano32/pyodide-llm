import { afterEach, describe, expect, it, vi } from "vitest";
import type { Moe, NgramPle } from "../../src/runtime/contracts/form.ts";
import { ExpertLruCache, NgramPleReader } from "../../src/runtime/forward.ts";
import type { ExpertIndexEntry } from "../../src/runtime/forward/expert-cache.ts";
import type { Reader } from "../../src/runtime/kept.ts";
import {
  attachOpfsExperts,
  attachOpfsPle,
  detectArchitectureExtensions,
  expertCacheNow,
  extensionsNow,
  moeOffloadPlanNow,
  opfsExpertReader,
  opfsPleRowReader,
  planMoeOffload,
  pleReaderNow,
  releaseExtensions,
} from "../../src/runtime/worker/extensions.ts";

function makeReader(
  backing: Uint8Array,
  opts: { failClose?: boolean } = {},
): { reader: Reader; closeCount: () => number; readCalls: () => number } {
  let closes = 0;
  let reads = 0;
  return {
    closeCount: () => closes,
    readCalls: () => reads,
    reader: {
      read(into: Uint8Array, at: number): number {
        reads += 1;
        const take = Math.min(into.byteLength, Math.max(0, backing.byteLength - at));
        into.set(backing.subarray(at, at + take));
        return take;
      },
      async close(): Promise<void> {
        closes += 1;
        if (opts.failClose) {
          throw new Error("simulated close failure");
        }
      },
    },
  };
}

const SAMPLE_MOE: Moe = {
  experts: 8,
  top_k: 2,
  shared: 1,
  expert_dim: 64,
  shared_dim: 64,
  norm_topk: true,
};

const SAMPLE_PLE: NgramPle = {
  n: 3,
  buckets: 8,
  dim: 4,
  target_layer: 1,
  quant: "int8",
};

afterEach(async () => {
  await releaseExtensions();
});

describe("runtime/worker/extensions (T1742)", () => {
  it("detects architecture extensions and Ergo flags without leaking internal mutable state", () => {
    const empty = detectArchitectureExtensions(undefined);
    expect(empty).toEqual({ moe: null, sparseAttn: null, gatedResidual: null, ngramPle: null, ergo: false });

    const nonErgo = detectArchitectureExtensions({ moe: SAMPLE_MOE });
    expect(nonErgo.ergo).toBe(false);

    const byRouter = detectArchitectureExtensions({ moe: { ...SAMPLE_MOE, router: "sigmoid" } });
    expect(byRouter.ergo).toBe(true);

    const byNorm = detectArchitectureExtensions({ moe: { ...SAMPLE_MOE, expert_norm: true } });
    expect(byNorm.ergo).toBe(true);

    const byDense = detectArchitectureExtensions({ moe: { ...SAMPLE_MOE, dense_layers: [0] } });
    expect(byDense.ergo).toBe(true);

    // Mutating returned snapshot must not corrupt stored state.
    const snap = extensionsNow();
    snap.ergo = false;
    expect(extensionsNow().ergo).toBe(true);
  });

  it("opfsExpertReader reads exact bytes, skips 0-byte reads, and enforces Wasm memory bounds", () => {
    const backing = new Uint8Array(256);
    for (let i = 0; i < backing.length; i++) backing[i] = (i * 13 + 7) & 0xff;
    const mock = makeReader(backing);
    const memory = new WebAssembly.Memory({ initial: 1 }); // 65536 bytes
    const readExpert = opfsExpertReader(mock.reader, memory);

    // Zero-byte read is a safe no-op.
    readExpert(0, 0, 128);
    expect(mock.readCalls()).toBe(0);

    // Normal read copies bytes into linear memory.
    readExpert(16, 32, 256);
    expect(mock.readCalls()).toBe(1);
    expect(Array.from(new Uint8Array(memory.buffer, 256, 32))).toEqual(Array.from(backing.subarray(16, 48)));

    // Short read throws explicitly.
    expect(() => readExpert(240, 32, 256)).toThrow("OPFS expert read short");

    // Out-of-bounds Wasm destination rejected before allocation/read.
    expect(() => readExpert(0, 64, memory.buffer.byteLength - 32)).toThrow("exceeds WebAssembly memory size");

    // Negative / NaN / non-integer parameters rejected.
    expect(() => readExpert(-1, 16, 0)).toThrow("Invalid OPFS expert read offset");
    expect(() => readExpert(0, -1, 0)).toThrow("Invalid OPFS expert read byte count");
    expect(() => readExpert(0, 16, Number.NaN)).toThrow("Invalid OPFS expert destination offset");
  });

  it("opfsPleRowReader validates destination bounds, offset/bytes, and short reads", () => {
    const backing = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const mock = makeReader(backing);
    const readRow = opfsPleRowReader(mock.reader);

    const dst = new Uint8Array(4);
    readRow(0, 0, dst);
    expect(mock.readCalls()).toBe(0);

    readRow(2, 4, dst);
    expect(Array.from(dst)).toEqual([3, 4, 5, 6]);

    // Reading more bytes than destination capacity must throw instead of truncating.
    expect(() => readRow(0, 8, dst)).toThrow("exceeds destination buffer");

    // Short read throws explicitly.
    expect(() => readRow(6, 4, dst)).toThrow("OPFS PLE row read short");

    // Invalid offsets / byte counts rejected.
    expect(() => readRow(-1, 2, dst)).toThrow("Invalid OPFS PLE row read offset");
    expect(() => readRow(0, Number.NaN, dst)).toThrow("Invalid OPFS PLE row read byte count");
  });

  it("attachOpfsPle and attachOpfsExperts guard missing constructors, invalid params, and ctor throws", async () => {
    const mock = makeReader(new Uint8Array(256));
    const memory = new WebAssembly.Memory({ initial: 1 });
    let cursor = 64;
    const room = {
      alloc(bytes: number): number {
        const out = cursor;
        cursor += Math.ceil(bytes / 64) * 64;
        return out;
      },
    };
    const entries: ExpertIndexEntry[] = [
      {
        layer: 0,
        expert: 0,
        w1: { offset: 0, bytes: 16, scalesOffset: 16, scalesBytes: 4 },
        w2: { offset: 32, bytes: 16, scalesOffset: 48, scalesBytes: 4 },
        w3: { offset: 64, bytes: 16, scalesOffset: 80, scalesBytes: 4 },
      },
    ];

    // Missing constructor throws before tracking reader.
    expect(() => attachOpfsPle(mock.reader, SAMPLE_PLE)).toThrow("forwardModule is not loaded");
    expect(() => attachOpfsExperts(mock.reader, memory, room, SAMPLE_MOE, entries, 1)).toThrow(
      "forwardModule is not loaded",
    );

    // Invalid options rejected.
    expect(() => attachOpfsPle(mock.reader, SAMPLE_PLE, { PleClass: NgramPleReader, baseOffset: -1 })).toThrow(
      "Invalid PLE baseOffset",
    );
    expect(() => attachOpfsPle(mock.reader, SAMPLE_PLE, { PleClass: NgramPleReader, cacheRows: 0 })).toThrow(
      "Invalid PLE cacheRows",
    );
    expect(() => attachOpfsExperts(mock.reader, memory, room, SAMPLE_MOE, entries, 0, ExpertLruCache)).toThrow(
      "Invalid ExpertLruCache maxSlots",
    );

    // Constructor throw must not leak reader into ownedReaders.
    class FailingPle extends NgramPleReader {
      constructor() {
        super({ n: 3, buckets: 8, dim: 4, targetLayer: 1, quant: "int8", readRow: () => undefined });
        throw new Error("boom in ctor");
      }
    }
    expect(() => attachOpfsPle(mock.reader, SAMPLE_PLE, { PleClass: FailingPle })).toThrow("boom in ctor");
    expect(pleReaderNow()).toBeNull();
    await releaseExtensions();
    expect(mock.closeCount()).toBe(0);

    // Shared reader attached to both PLE and Experts is closed exactly once on releaseExtensions().
    const ple = attachOpfsPle(mock.reader, SAMPLE_PLE, { PleClass: NgramPleReader });
    const cache = attachOpfsExperts(mock.reader, memory, room, SAMPLE_MOE, entries, 1, ExpertLruCache);
    expect(pleReaderNow()).toBe(ple);
    expect(expertCacheNow()).toBe(cache);
    await releaseExtensions();
    expect(mock.closeCount()).toBe(1);
    expect(pleReaderNow()).toBeNull();
    expect(expertCacheNow()).toBeNull();
  });

  it("planMoeOffload handles normal cases, non-finite deviceMemory fallback, and invalid bounds", () => {
    const small = planMoeOffload({
      checkpointBytes: 512 * 1024 * 1024,
      deviceMemoryGiB: 8,
      moe: SAMPLE_MOE,
      layers: 4,
      slotBytes: 4 * 1024 * 1024,
    });
    expect(small.offload).toBe(false);
    expect(small.maxSlots).toBe(32);
    expect(moeOffloadPlanNow()).toEqual(small);

    // Non-finite / non-positive deviceMemoryGiB falls back safely to 4 GiB default.
    for (const badMem of [0, -4, Number.NaN, Number.POSITIVE_INFINITY]) {
      const plan = planMoeOffload({
        checkpointBytes: 3 * 1024 * 1024 * 1024, // > 45% of 4 GiB
        deviceMemoryGiB: badMem,
        moe: SAMPLE_MOE,
        layers: 2,
        slotBytes: 1024 * 1024,
      });
      expect(plan.offload).toBe(true);
      expect(Number.isFinite(plan.budgetBytes)).toBe(true);
    }

    // Invalid numeric inputs throw explicitly.
    expect(() =>
      planMoeOffload({ checkpointBytes: -1, moe: SAMPLE_MOE, layers: 2, slotBytes: 1024 }),
    ).toThrow("Invalid checkpointBytes");
    expect(() =>
      planMoeOffload({ checkpointBytes: Number.NaN, moe: SAMPLE_MOE, layers: 2, slotBytes: 1024 }),
    ).toThrow("Invalid checkpointBytes");
    expect(() =>
      planMoeOffload({ checkpointBytes: 1024, moe: SAMPLE_MOE, layers: 2, slotBytes: 0 }),
    ).toThrow("Invalid slotBytes");
    expect(() =>
      planMoeOffload({ checkpointBytes: 1024, moe: SAMPLE_MOE, layers: 2, slotBytes: Number.NaN }),
    ).toThrow("Invalid slotBytes");
    expect(() =>
      planMoeOffload({ checkpointBytes: 1024, moe: SAMPLE_MOE, layers: 0, slotBytes: 1024 }),
    ).toThrow("Invalid MoE layers");
    expect(() =>
      planMoeOffload({
        checkpointBytes: 1024,
        moe: SAMPLE_MOE,
        layers: 2,
        slotBytes: 1024,
        recommendSlots: () => 0,
      }),
    ).toThrow("Invalid recommended maxSlots");
  });

  it("releaseExtensions closes all remaining readers even when an earlier close() rejects", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const failing = makeReader(new Uint8Array(64), { failClose: true });
    const healthy = makeReader(new Uint8Array(64));
    const memory = new WebAssembly.Memory({ initial: 1 });
    let cursor = 64;
    const room = {
      alloc(bytes: number): number {
        const out = cursor;
        cursor += Math.ceil(bytes / 64) * 64;
        return out;
      },
    };
    const entries: ExpertIndexEntry[] = [
      {
        layer: 0,
        expert: 0,
        w1: { offset: 0, bytes: 8, scalesOffset: 8, scalesBytes: 4 },
        w2: { offset: 16, bytes: 8, scalesOffset: 24, scalesBytes: 4 },
        w3: { offset: 32, bytes: 8, scalesOffset: 40, scalesBytes: 4 },
      },
    ];

    attachOpfsPle(failing.reader, SAMPLE_PLE, { PleClass: NgramPleReader });
    attachOpfsExperts(healthy.reader, memory, room, SAMPLE_MOE, entries, 1, ExpertLruCache);
    planMoeOffload({ checkpointBytes: 1024, moe: SAMPLE_MOE, layers: 1, slotBytes: 1024 });

    await releaseExtensions();

    expect(failing.closeCount()).toBe(1);
    expect(healthy.closeCount()).toBe(1);
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(pleReaderNow()).toBeNull();
    expect(expertCacheNow()).toBeNull();
    expect(moeOffloadPlanNow()).toBeNull();
    expect(extensionsNow()).toEqual({ moe: null, sparseAttn: null, gatedResidual: null, ngramPle: null, ergo: false });

    // Idempotent second release does not re-close readers.
    await releaseExtensions();
    expect(failing.closeCount()).toBe(1);
    expect(healthy.closeCount()).toBe(1);
    warnSpy.mockRestore();
  });
});
