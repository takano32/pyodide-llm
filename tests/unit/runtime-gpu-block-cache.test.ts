// tests/unit/runtime-gpu-block-cache.test.ts (T1803): Unit & contract tests for src/runtime/gpu/block-cache.ts.
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Cache as Sent } from "../../src/runtime/contracts/gpu/protocol.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

interface FakeBuffer {
  id: string;
  size: number;
  usage: number;
  destroyed: boolean;
  mappedData: ArrayBuffer;
  mapAsyncCalls: number;
  unmapCalls: number;
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

interface CopyRecord {
  src: unknown;
  srcOffset: number;
  dst: unknown;
  dstOffset: number;
  size: number;
}

interface BindRecord {
  pipeline: unknown;
  entries: unknown[];
}

interface UploadRecord {
  op: "copyIn" | "narrowIn";
  target: unknown;
  srcOffset: number;
  amount: number;
  dstOffset: number;
}

const mocks = vi.hoisted(() => {
  let nextId = 0;
  const createdBuffers: FakeBuffer[] = [];
  const uniforms: Array<{ data: Uint32Array; buf: FakeBuffer }> = [];
  const binds: BindRecord[] = [];
  const heldCalls: FakeBuffer[][] = [];
  const uploads: UploadRecord[] = [];
  let failOnBindCall: number | null = null;

  const makeBuffer = (size: number, usage = 0, label?: string): FakeBuffer => {
    const id = label ?? `buf-${++nextId}`;
    const buf: FakeBuffer = {
      id,
      size,
      usage,
      destroyed: false,
      mappedData: new ArrayBuffer(Math.max(size, 64)),
      mapAsyncCalls: 0,
      unmapCalls: 0,
      destroy() {
        buf.destroyed = true;
      },
      async mapAsync() {
        buf.mapAsyncCalls++;
      },
      getMappedRange() {
        return buf.mappedData;
      },
      unmap() {
        buf.unmapCalls++;
      },
    };
    return buf;
  };

  return {
    createdBuffers,
    uniforms,
    binds,
    heldCalls,
    uploads,
    makeBuffer,
    set failOnBindCall(v: number | null) {
      failOnBindCall = v;
    },
    get failOnBindCall() {
      return failOnBindCall;
    },
    reset() {
      nextId = 0;
      createdBuffers.length = 0;
      uniforms.length = 0;
      binds.length = 0;
      heldCalls.length = 0;
      uploads.length = 0;
      failOnBindCall = null;
    },
  };
});

vi.mock("../../src/runtime/gpu/device.ts", () => ({
  STORAGE: 0x80,
  COPY_DST: 0x8,
  COPY_SRC: 0x4,
  MAP_READ: 0x1,
  held(_m: unknown, list: FakeBuffer[]) {
    mocks.heldCalls.push(list);
  },
  buffer(_m: unknown, size: number, usage: number, owned?: FakeBuffer[]) {
    const buf = mocks.makeBuffer(size, usage);
    mocks.createdBuffers.push(buf);
    owned?.push(buf);
    return buf;
  },
  uniform(_m: unknown, data: Uint32Array, owned?: FakeBuffer[]) {
    const buf = mocks.makeBuffer(data.byteLength, 0x40, `uniform-${mocks.uniforms.length + 1}`);
    mocks.uniforms.push({ data: new Uint32Array(data), buf });
    mocks.createdBuffers.push(buf);
    owned?.push(buf);
    return buf;
  },
  copyIn(_m: unknown, target: unknown, srcOffset: number, bytes: number, dstOffset: number) {
    mocks.uploads.push({ op: "copyIn", target, srcOffset, amount: bytes, dstOffset });
  },
  narrowIn(_m: unknown, target: unknown, srcOffset: number, elements: number, dstOffset: number) {
    mocks.uploads.push({ op: "narrowIn", target, srcOffset, amount: elements, dstOffset });
  },
  bind(_m: unknown, pipeline: unknown, entries: unknown[]) {
    const callIdx = mocks.binds.length;
    if (mocks.failOnBindCall !== null && callIdx === mocks.failOnBindCall) {
      throw new Error(`Simulated bind failure at #${callIdx}`);
    }
    const rec: BindRecord = { pipeline, entries };
    mocks.binds.push(rec);
    return rec;
  },
  widestHead(plan: { shapes: Array<{ head: number }> }) {
    let max = 0;
    for (const s of plan.shapes) {
      if (s.head > max) max = s.head;
    }
    return max;
  },
}));

import { buildBlockCache, keysBack, keysIn, keysOut } from "../../src/runtime/gpu/block-cache.ts";

function isDestroyed(buf: object): boolean {
  return "destroyed" in buf && buf.destroyed === true;
}

function isModel(value: object): value is Model {
  return "device" in value && "plan" in value && "block" in value && "memory" in value;
}

function isCommandEncoder(value: object): value is GPUCommandEncoder {
  return "copyBufferToBuffer" in value && "finish" in value;
}

function createFakeEncoder() {
  const copies: CopyRecord[] = [];
  let finished = 0;
  const encoderObj = {
    copyBufferToBuffer(src: unknown, srcOffset: number, dst: unknown, dstOffset: number, size: number) {
      copies.push({ src, srcOffset, dst, dstOffset, size });
    },
    finish() {
      finished++;
      return { finished };
    },
  };
  if (!isCommandEncoder(encoderObj)) {
    throw new Error("Fake encoder failed type guard.");
  }
  return { encoder: encoderObj, copies, get finished() { return finished; } };
}

function createFakeModel(options?: {
  seqLen?: number;
  batch?: number;
  heads?: number;
  kvHeads?: number;
  limit?: number;
  direct?: boolean;
  staging?: number;
  memoryBytes?: number;
  scoreSoftcap?: number;
  kinds?: string[];
  local?: number[];
  windows?: number[];
  shapes?: Array<{ head: number; kvHeads?: number; kept: number; reads: number }>;
  pipelines?: Record<number, object>;
  stateBytes?: number;
  states?: Array<{ buffer: FakeBuffer; bytes: number }>;
  readbackBytes?: number;
}) {
  const encoders: Array<ReturnType<typeof createFakeEncoder>> = [];
  const submitted: unknown[][] = [];
  const readback = mocks.makeBuffer(options?.readbackBytes ?? 4096, 0x1, "readback");
  const angles = mocks.makeBuffer(64, 0x80, "angles");
  const anglesLocal = mocks.makeBuffer(64, 0x80, "anglesLocal");
  const q = mocks.makeBuffer(64, 0x80, "q");
  const k = mocks.makeBuffer(64, 0x80, "k");
  const v = mocks.makeBuffer(64, 0x80, "v");
  const xb = mocks.makeBuffer(64, 0x80, "xb");
  const step = mocks.makeBuffer(64, 0x40, "step");
  const ropePipeline = { name: "rope-pipeline" };
  const pipelines = options?.pipelines ?? { 4: { name: "attn-4" }, 8: { name: "attn-8" } };

  const shapes = options?.shapes ?? [
    { head: 4, kvHeads: 2, kept: 0, reads: 0 },
    { head: 4, kvHeads: 2, kept: 1, reads: 1 },
  ];
  const kinds = options?.kinds ?? shapes.map(() => "attention");

  const initialCache: ReturnType<typeof buildBlockCache> | null = null;
  const modelObj = {
    limit: options?.limit ?? 1024 * 1024,
    memory: { buffer: new ArrayBuffer(options?.memoryBytes ?? 4096) },
    device: {
      createCommandEncoder() {
        const enc = createFakeEncoder();
        encoders.push(enc);
        return enc.encoder;
      },
      queue: {
        submit(cmds: unknown[]) {
          submitted.push(cmds);
        },
      },
    },
    plan: {
      seqLen: options?.seqLen ?? 64,
      batch: options?.batch ?? 4,
      heads: options?.heads ?? 4,
      kvHeads: options?.kvHeads ?? 2,
      direct: options?.direct ?? false,
      staging: options?.staging ?? 256,
      scoreSoftcap: options?.scoreSoftcap ?? 0,
      kinds,
      local: options?.local ?? [],
      windows: options?.windows ?? shapes.map(() => 0),
      shapes,
    },
    forms: {
      attention: {
        pipelines,
      },
    },
    block: {
      cache: initialCache,
      readback,
      states: options?.states ?? [],
      stateBytes: options?.stateBytes ?? 0,
      rope: ropePipeline,
      q,
      k,
      v,
      xb,
      step,
      angles,
      anglesLocal,
      ropeOf: (l: number) => mocks.makeBuffer(16, 0x40, `rope-${l}`),
    },
  };

  if (!isModel(modelObj)) {
    throw new Error("Fake model failed type guard.");
  }

  return {
    model: modelObj,
    encoders,
    submitted,
    readback,
    angles,
    anglesLocal,
  };
}

beforeEach(() => {
  mocks.reset();
});

describe("T1803: runtime/gpu/block-cache.ts WebGPU compatibility, bounds, and cleanup", () => {
  describe("buildBlockCache()", () => {
    it("allocates KV buffers, shares KV buffers for kept < 0, deduplicates uniforms, and selects local angles", () => {
      const { model, submitted, angles, anglesLocal } = createFakeModel({
        seqLen: 32,
        kinds: ["attention", "convolution", "attention", "attention"],
        local: [2],
        windows: [0, 0, 8, 0],
        shapes: [
          { head: 4, kvHeads: 2, kept: 0, reads: 0 },
          { head: 4, kvHeads: 2, kept: -1, reads: -1 }, // convolution layer (skipped by attendingOf)
          { head: 4, kvHeads: 2, kept: 1, reads: 1 },
          { head: 4, kvHeads: 2, kept: -1, reads: 0 }, // shared KV reading place 0
        ],
      });

      const cache = buildBlockCache(model, 8);
      expect(cache.capacity).toBe(8);
      expect(cache.keys).toHaveLength(3);
      expect(cache.values).toHaveLength(3);
      // Shared layer (place 2, layer 3) reuses place 0's buffers
      expect(cache.keys[2]).toBe(cache.keys[0]);
      expect(cache.values[2]).toBe(cache.values[0]);
      // 2 owned layers * 2 (K+V) + 2 distinct uniforms (window=0 and window=8) = 6 buffers
      expect(cache.owned).toHaveLength(6);
      expect(mocks.uniforms).toHaveLength(2);
      // Local layer (place 1, layer 2) bound anglesLocal; global layers bound angles
      expect(mocks.binds[0].entries[5]).toBe(angles);
      expect(mocks.binds[2].entries[5]).toBe(anglesLocal);
      expect(mocks.binds[4].entries[5]).toBe(angles);
      expect(submitted).toHaveLength(1);
      expect(mocks.heldCalls).toHaveLength(1);
      expect(mocks.heldCalls[0]).toBe(cache.owned);
    });

    it("grows capacity by doubling (clamped to seqLen), copies old KV buffers, and destroys old buffers", () => {
      const { model, encoders } = createFakeModel({ seqLen: 12 });
      const first = buildBlockCache(model, 4);
      model.block.cache = first;

      const second = buildBlockCache(model, 6);
      expect(second.capacity).toBe(8);
      // 2 layers * 2 buffers copied: old.capacity (4) * (kvHeads 2 * head 4 * 2 bytes = 16) = 64 bytes each
      expect(encoders[1].copies).toHaveLength(4);
      expect(encoders[1].copies[0].size).toBe(64);
      // All old buffers destroyed after submit
      expect(first.owned.every((b) => isDestroyed(b))).toBe(true);

      model.block.cache = second;
      const third = buildBlockCache(model, 10);
      expect(third.capacity).toBe(12); // clamped to seqLen
    });

    it("handles empty attending layers cleanly without -Infinity limit bug", () => {
      const { model } = createFakeModel({
        kinds: ["convolution"],
        shapes: [{ head: 4, kvHeads: 2, kept: -1, reads: -1 }],
      });
      const cache = buildBlockCache(model, 4);
      expect(cache.capacity).toBe(4);
      expect(cache.owned).toHaveLength(0);
      expect(cache.keys).toHaveLength(0);
    });

    it("validates bounds, limits, softcap, shared reads, and cleans up newly allocated buffers on error without destroying old cache", () => {
      const { model } = createFakeModel({ seqLen: 16, limit: 128 });
      expect(() => buildBlockCache(model, 0)).toThrowError(/needed positions/);
      expect(() => buildBlockCache(model, 17)).toThrowError(/exceeds plan\.seqLen/);
      expect(() => buildBlockCache(model, 12)).toThrowError(/more than a buffer of this GPU/);

      const badSoftcap = createFakeModel({ scoreSoftcap: Number.NaN });
      expect(() => buildBlockCache(badSoftcap.model, 4)).toThrowError(/scoreSoftcap/);

      const badShared = createFakeModel({
        shapes: [{ head: 4, kvHeads: 2, kept: -1, reads: 3 }],
      });
      expect(() => buildBlockCache(badShared.model, 4)).toThrowError(/invalid source place/);

      // Cleanup on bind failure: new buffers destroyed, old cache remains intact!
      const fix = createFakeModel({ seqLen: 32 });
      const oldCache = buildBlockCache(fix.model, 4);
      fix.model.block.cache = oldCache;
      const beforeCount = mocks.createdBuffers.length;
      mocks.failOnBindCall = mocks.binds.length + 1;

      expect(() => buildBlockCache(fix.model, 8)).toThrowError(/Simulated bind failure/);
      const leaked = mocks.createdBuffers.slice(beforeCount).filter((b) => !b.destroyed);
      expect(leaked).toHaveLength(0);
      expect(oldCache.owned.every((b) => !isDestroyed(b))).toBe(true);

      // Missing pipeline destroys newly created buffers
      const beforeMissingPipe = mocks.createdBuffers.length;
      const missingPipe = createFakeModel({ pipelines: {} });
      expect(() => buildBlockCache(missingPipe.model, 4)).toThrowError(/Missing attention pipeline for head size 4/);
      expect(mocks.createdBuffers.slice(beforeMissingPipe).every((b) => b.destroyed)).toBe(true);
    });
  });

  describe("keysIn()", () => {
    it("uploads half-precision via copyIn, f32 via narrowIn, handles ring wrap, and skips shared/empty ranges", () => {
      const { model } = createFakeModel({
        seqLen: 32,
        shapes: [
          { head: 4, kvHeads: 2, kept: 0, reads: 0 },
          { head: 4, kvHeads: 2, kept: -1, reads: 0 },
        ],
      });
      model.block.cache = buildBlockCache(model, 16);

      // Half precision with ring=4: from=2, pos=10 -> first=6, slot=2, count=4, kvRow=16
      const sentHalf: Sent = {
        half: true,
        places: [
          { keys: 0, values: 512, row: 16, ring: 4 },
          { keys: 0, values: 0, row: 16, ring: 0 },
        ],
      };
      keysIn(model, sentHalf, 2, 10);
      expect(mocks.uploads).toEqual([
        { op: "copyIn", target: model.block.cache.keys[0], srcOffset: 0 + 2 * 16, amount: 4 * 16, dstOffset: 6 * 16 },
        { op: "copyIn", target: model.block.cache.values[0], srcOffset: 512 + 2 * 16, amount: 4 * 16, dstOffset: 6 * 16 },
      ]);

      // Float32 without ring: narrows count * kvDim elements
      mocks.uploads.length = 0;
      const sentF32: Sent = {
        half: false,
        places: [{ keys: 128, values: 1024, row: 32, ring: 0 }],
      };
      keysIn(model, sentF32, 1, 4);
      expect(mocks.uploads).toEqual([
        { op: "narrowIn", target: model.block.cache.keys[0], srcOffset: 128 + 1 * 32, amount: 3 * 8, dstOffset: 1 * 16 },
        { op: "narrowIn", target: model.block.cache.values[0], srcOffset: 1024 + 1 * 32, amount: 3 * 8, dstOffset: 1 * 16 },
      ]);

      // Empty range (from >= pos) is a clean no-op
      mocks.uploads.length = 0;
      keysIn(model, sentF32, 5, 5);
      expect(mocks.uploads).toHaveLength(0);
    });

    it("rejects missing cache, pos > capacity, too many places, and out-of-bounds memory reads", () => {
      const { model } = createFakeModel({ memoryBytes: 128 });
      const sent: Sent = { half: true, places: [{ keys: 0, values: 64, row: 16, ring: 0 }] };
      expect(() => keysIn(model, sent, 0, 2)).toThrowError("missing block cache");

      model.block.cache = buildBlockCache(model, 8);
      expect(() => keysIn(model, sent, 0, 9)).toThrowError(/exceeds block cache capacity/);
      expect(() => keysIn(model, sent, 0, 5)).toThrowError(/exceeds memory/);
    });
  });

  describe("keysOut() and keysBack()", () => {
    it("encodes KV and state copies in keysOut and respects plan.direct", () => {
      const stateBuf = mocks.makeBuffer(32, 0x80, "state-0");
      const { model } = createFakeModel({
        batch: 4,
        states: [{ buffer: stateBuf, bytes: 32 }],
        stateBytes: 32,
      });
      model.block.cache = buildBlockCache(model, 8);

      const enc = createFakeEncoder();
      keysOut(model, enc.encoder, 2, 3);
      // 2 attending layers * 2 (K+V) + 1 state buffer = 5 copies
      expect(enc.copies).toHaveLength(5);
      // row = 2 * 4 * 2 = 16; B = 4 -> layer stride = 64
      expect(enc.copies[0]).toMatchObject({ srcOffset: 2 * 16, dstOffset: 0, size: 3 * 16 });
      expect(enc.copies[1]).toMatchObject({ srcOffset: 2 * 16, dstOffset: 2 * 64, size: 3 * 16 });
      expect(enc.copies[4]).toMatchObject({ src: stateBuf, srcOffset: 0, dstOffset: 4 * 64, size: 32 });

      // count = 0 skips KV copies, still copies states
      const encZero = createFakeEncoder();
      keysOut(model, encZero.encoder, 0, 0);
      expect(encZero.copies).toHaveLength(1);
      expect(encZero.copies[0].src).toBe(stateBuf);

      // Bounds guards
      expect(() => keysOut(model, enc.encoder, 0, 5)).toThrowError(/exceeds plan\.batch/);
      expect(() => keysOut(model, enc.encoder, 6, 3)).toThrowError(/exceeds block cache capacity/);
    });

    it("copies mapped readback bytes in keysBack and always unmaps on success, unwanted, or error", async () => {
      const { model, readback } = createFakeModel({
        batch: 2,
        staging: 64,
        memoryBytes: 1024,
        stateBytes: 16,
        readbackBytes: 256,
      });
      // bytes = 2 * 2 layers * 2 batch * 2 kvHeads * 4 head * 2 + 16 = 128 + 16 = 144
      new Uint8Array(readback.mappedData, 0, 144).fill(0x5a);

      await keysBack(model, () => true);
      expect(readback.mapAsyncCalls).toBe(1);
      expect(readback.unmapCalls).toBe(1);
      expect(Array.from(new Uint8Array(model.memory.buffer, 64, 144)).every((b) => b === 0x5a)).toBe(true);

      // wanted() === false skips copy but still unmaps
      new Uint8Array(model.memory.buffer, 64, 144).fill(0);
      await keysBack(model, () => false);
      expect(readback.unmapCalls).toBe(2);
      expect(Array.from(new Uint8Array(model.memory.buffer, 64, 144)).every((b) => b === 0)).toBe(true);

      // wanted() throws -> still unmaps
      await expect(
        keysBack(model, () => {
          throw new Error("wanted threw");
        }),
      ).rejects.toThrowError("wanted threw");
      expect(readback.unmapCalls).toBe(3);

      // staging overflow rejected before mapAsync
      const smallMem = createFakeModel({ batch: 2, staging: 64, memoryBytes: 100, stateBytes: 16 });
      await expect(keysBack(smallMem.model, () => true)).rejects.toThrowError(/exceeds memory/);
      expect(smallMem.readback.mapAsyncCalls).toBe(0);
    });
  });
});
