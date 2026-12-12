// tests/unit/runtime-forward-cache.test.ts (T1707): Unit & contract tests for src/runtime/forward/cache.ts.
import { describe, expect, it } from "vitest";
import { type CacheKernels, keyValueCache } from "../../src/runtime/forward/cache.ts";
import type { Room } from "../../src/runtime/forward/kinds.ts";

function createTestRoom(initialBytes = 65536, maxBytes = 262144) {
  let buffer = new ArrayBuffer(initialBytes);
  let cursor = 0;
  let allocCalls = 0;
  let failNextAlloc = false;

  const room: Room = {
    alloc(bytes: number): number {
      allocCalls++;
      if (failNextAlloc) {
        failNextAlloc = false;
        throw new Error("Simulated OOM during room.alloc");
      }
      if (cursor + bytes > maxBytes) {
        throw new Error(`Allocation of ${bytes} bytes exceeds maxBytes (${maxBytes}).`);
      }
      if (cursor + bytes > buffer.byteLength) {
        let nextSize = buffer.byteLength;
        while (nextSize < cursor + bytes) nextSize *= 2;
        const grown = new ArrayBuffer(Math.min(nextSize, maxBytes));
        new Uint8Array(grown).set(new Uint8Array(buffer));
        buffer = grown;
      }
      const at = cursor;
      cursor += bytes;
      return at;
    },
    get F(): Float32Array {
      return new Float32Array(buffer);
    },
    get U(): Uint8Array {
      return new Uint8Array(buffer);
    },
    get H(): Uint16Array {
      return new Uint16Array(buffer);
    },
  };

  return {
    room,
    get allocCalls() {
      return allocCalls;
    },
    failOnce() {
      failNextAlloc = true;
    },
  };
}

function floatToHalfBits(val: number): number {
  if (!Number.isFinite(val)) return 0x7c00;
  if (val === 0) return 0;
  const sign = val < 0 ? 1 : 0;
  const abs = Math.abs(val);
  const exp = Math.floor(Math.log2(abs));
  const biased = exp + 15;
  if (biased >= 31) return (sign << 15) | 0x7c00;
  if (biased <= 0) return sign << 15;
  const mant = Math.round((abs / 2 ** exp - 1) * 1024) & 0x3ff;
  return (sign << 15) | (biased << 10) | mant;
}

function createTestKernels(room: Room) {
  const calls: Array<{ op: "to_f16" | "from_f16"; dst: number; src: number; n: number }> = [];
  const k: CacheKernels = {
    to_f16(dst: number, src: number, n: number): number {
      calls.push({ op: "to_f16", dst, src, n });
      const F = room.F;
      const H = room.H;
      let bad = 0;
      for (let i = 0; i < n; i++) {
        const v = F[src / 4 + i];
        if (!Number.isFinite(v)) bad = 1;
        H[dst / 2 + i] = floatToHalfBits(v);
      }
      return bad;
    },
    from_f16(dst: number, src: number, n: number): void {
      calls.push({ op: "from_f16", dst, src, n });
      const F = room.F;
      const H = room.H;
      for (let i = 0; i < n; i++) {
        // Simple deterministic stub decode for exact unit verification
        F[dst / 4 + i] = H[src / 2 + i] === 0x3c00 ? 1.0 : H[src / 2 + i] === 0x4000 ? 2.0 : 0.0;
      }
    },
  };
  return { k, calls };
}

describe("keyValueCache constructor and hold/place guards", () => {
  it("rejects invalid constructor bounds", () => {
    const { room } = createTestRoom();
    const { k } = createTestKernels(room);

    expect(() => keyValueCache({ room, k, kvDim: -1, half: false, start: 4, seqLen: 16 })).toThrow(Error);
    expect(() => keyValueCache({ room, k, kvDim: 1.5, half: false, start: 4, seqLen: 16 })).toThrow(Error);
    expect(() => keyValueCache({ room, k, kvDim: 4, half: false, start: -1, seqLen: 16 })).toThrow(Error);
    expect(() => keyValueCache({ room, k, kvDim: 4, half: false, start: 4, seqLen: -1 })).toThrow(Error);
    expect(() => keyValueCache({ room, k, kvDim: 4, half: false, start: 20, seqLen: 16 })).toThrow(Error);
    expect(() => keyValueCache({ room, k, kvDim: Number.NaN, half: false, start: 0, seqLen: 8 })).toThrow(Error);
  });

  it("enforces atomic hold() validation and rejects duplicate place() or post-place hold()", () => {
    const { room } = createTestRoom();
    const { k } = createTestKernels(room);
    const cache = keyValueCache({ room, k, kvDim: 4, half: false, start: 4, seqLen: 128 });

    expect(cache.hold(1)).toBe(0);
    // Second entry exceeds kvDim -> atomic rollback, place 1 must not be added
    expect(() => cache.hold(2, [0, 0], [4, 8])).toThrow("widest are 4");
    expect(cache.width(1)).toBeUndefined();
    expect(() => cache.hold(-1)).toThrow(Error);
    expect(() => cache.hold(1, [-2], [4])).toThrow(Error);
    expect(() => cache.hold(1, [0], [-1])).toThrow(Error);

    cache.place();
    expect(() => cache.place()).toThrow("has its room already");
    expect(() => cache.hold(1)).toThrow("has its room already");
  });

  it("keeps cache unplaced when room.alloc() throws during place()", () => {
    const env = createTestRoom();
    const { k } = createTestKernels(env.room);
    const cache = keyValueCache({ room: env.room, k, kvDim: 4, half: false, start: 4, seqLen: 16 });
    cache.hold(2);

    env.failOnce();
    expect(() => cache.place()).toThrow("Simulated OOM");
    expect(cache.capacity).toBe(0);
    // Subsequent place() succeeds cleanly because placed was not prematurely flipped
    cache.place();
    expect(cache.capacity).toBe(4);
  });
});

describe("keyValueCache growth, heterogeneous widths, rings, and reads", () => {
  it("preserves heterogeneous layer keys and values across multiple grow() calls", () => {
    const env = createTestRoom();
    const { k } = createTestKernels(env.room);
    // Scratch region at start of room for source vectors
    const srcK = env.room.alloc(64);
    const srcV = env.room.alloc(64);

    const cache = keyValueCache({ room: env.room, k, kvDim: 4, half: false, start: 2, seqLen: 8 });
    // Layer 0: width 4, Layer 1: width 2, Layer 2: width 0 (KV-shared), Layer 3: width 4
    cache.hold(4, [0, 0, 0, 0], [4, 2, 0, 4]);
    cache.place();

    expect(cache.index(0)).toBe(0);
    expect(cache.index(1)).toBe(1);
    expect(cache.index(2)).toBe(-1);
    expect(cache.index(3)).toBe(2);

    const writeLayerPos = (place: number, pos: number, kVals: number[], vVals: number[]) => {
      const idx = cache.index(place);
      const row = cache.row(place);
      const off = cache.offset(idx);
      const F = env.room.F;
      for (let i = 0; i < kVals.length; i++) {
        F[srcK / 4 + i] = kVals[i];
        F[srcV / 4 + i] = vVals[i];
      }
      const kAt = cache.keys + cache.capacity * off + pos * row;
      const vAt = cache.values + cache.capacity * off + pos * row;
      cache.put(pos, kAt, vAt, srcK, srcV, kVals.length);
    };

    writeLayerPos(0, 0, [1, 2, 3, 4], [10, 20, 30, 40]);
    writeLayerPos(0, 1, [5, 6, 7, 8], [50, 60, 70, 80]);
    writeLayerPos(1, 0, [11, 12], [110, 120]);
    writeLayerPos(1, 1, [13, 14], [130, 140]);
    writeLayerPos(3, 0, [21, 22, 23, 24], [210, 220, 230, 240]);
    writeLayerPos(3, 1, [25, 26, 27, 28], [250, 260, 270, 280]);

    // Growing for pos=1 (already < capacity 2) is a no-op
    const allocsBefore = env.allocCalls;
    cache.grow(1);
    expect(env.allocCalls).toBe(allocsBefore);
    expect(cache.capacity).toBe(2);

    // Grow for pos=2 -> doubles capacity to 4
    cache.grow(2);
    expect(cache.capacity).toBe(4);

    // Grow for pos=7 -> caps at seqLen 8
    cache.grow(7);
    expect(cache.capacity).toBe(8);

    const readBack = cache.read(0, 2);
    // Total non-zero widths = 4 + 2 + 4 = 10 floats per position -> 20 floats
    expect(Array.from(readBack.keys)).toEqual([
      1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26, 27, 28,
    ]);
    expect(Array.from(readBack.values)).toEqual([
      10, 20, 30, 40, 50, 60, 70, 80, 110, 120, 130, 140, 210, 220, 230, 240, 250, 260, 270, 280,
    ]);
  });

  it("handles ring-windowed layers, wrap-around reads, and reset() cleanup", () => {
    const env = createTestRoom(131072, 262144);
    const { k } = createTestKernels(env.room);
    const srcK = env.room.alloc(64);
    const srcV = env.room.alloc(64);

    // window=4, BATCH=16 => 2*(4+16) = 40 < seqLen 128 => ring size = 20
    const cache = keyValueCache({ room: env.room, k, kvDim: 2, half: false, start: 4, seqLen: 128 });
    cache.hold(2, [4, 0], [2, 2]);
    cache.place();

    const ring0 = cache.ring(0);
    expect(ring0).not.toBeNull();
    expect(cache.ring(1)).toBeNull();
    if (ring0 === null) return;

    expect(ring0.size).toBe(20);
    expect(ring0.latest).toBe(-1);

    // Write position 0 into ring0 and full layer 1
    env.room.F[srcK / 4] = 3.5;
    env.room.F[srcK / 4 + 1] = -2.5;
    env.room.F[srcV / 4] = 7.0;
    env.room.F[srcV / 4 + 1] = 8.0;
    cache.put(0, ring0.keys, ring0.values, srcK, srcV, 2);
    ring0.latest = 0;

    const fullIdx = cache.index(1);
    const fullOff = cache.offset(fullIdx);
    cache.put(0, cache.keys + cache.capacity * fullOff, cache.values + cache.capacity * fullOff, srcK, srcV, 2);

    const beforeReset = cache.read(0, 1);
    expect(Array.from(beforeReset.keys)).toEqual([3.5, -2.5, 3.5, -2.5]);
    expect(Array.from(beforeReset.values)).toEqual([7.0, 8.0, 7.0, 8.0]);

    // reset() zeroes both ring and block memory and resets ring.latest
    cache.reset();
    expect(ring0.latest).toBe(-1);
    const afterReset = cache.read(0, 1);
    expect(Array.from(afterReset.keys)).toEqual([0, 0, 0, 0]);
    expect(Array.from(afterReset.values)).toEqual([0, 0, 0, 0]);
  });

  it("enforces grow() and read() boundary and OOM-safety guards", () => {
    const env = createTestRoom();
    const { k } = createTestKernels(env.room);
    const cache = keyValueCache({ room: env.room, k, kvDim: 2, half: false, start: 2, seqLen: 6 });
    cache.hold(1);

    expect(() => cache.grow(2)).toThrow("before place()");
    expect(() => cache.read(0, 1)).toThrow("before place()");
    // reset() before place() is a safe no-op
    expect(() => cache.reset()).not.toThrow();

    cache.place();
    expect(() => cache.grow(-1)).toThrow(Error);
    expect(() => cache.grow(6)).toThrow(Error);
    expect(() => cache.read(-1, 1)).toThrow(Error);
    expect(() => cache.read(0, -1)).toThrow(Error);
    expect(() => cache.read(1, 2)).toThrow(Error);

    const empty = cache.read(0, 0);
    expect(empty.keys.length).toBe(0);
    expect(empty.values.length).toBe(0);

    // OOM during grow() leaves capacity unchanged
    env.failOnce();
    expect(() => cache.grow(4)).toThrow("Simulated OOM");
    expect(cache.capacity).toBe(2);
  });
});

describe("keyValueCache float16 unfinite tracking, putHalves, and memory bounds", () => {
  it("tracks and clears unfinite positions in float16 mode without false positives at Infinity", () => {
    const env = createTestRoom();
    const { k } = createTestKernels(env.room);
    const srcK = env.room.alloc(64);
    const srcV = env.room.alloc(64);

    const cache = keyValueCache({ room: env.room, k, kvDim: 2, half: true, start: 4, seqLen: 8 });
    cache.hold(1);
    cache.place();

    expect(cache.unfiniteBy(0)).toBe(false);
    expect(cache.unfiniteBy(Number.POSITIVE_INFINITY)).toBe(false);

    // Write finite values at pos 0
    env.room.F[srcK / 4] = 1.0;
    env.room.F[srcK / 4 + 1] = 2.0;
    env.room.F[srcV / 4] = 1.0;
    env.room.F[srcV / 4 + 1] = 2.0;
    cache.put(0, cache.keys, cache.values, srcK, srcV, 2);
    expect(cache.unfiniteBy(0)).toBe(false);

    // Write NaN at pos 2 -> unfinite becomes 2
    env.room.F[srcK / 4] = Number.NaN;
    cache.put(2, cache.keys + 2 * cache.KV, cache.values + 2 * cache.KV, srcK, srcV, 2);
    expect(cache.unfiniteBy(1)).toBe(false);
    expect(cache.unfiniteBy(2)).toBe(true);
    expect(cache.unfiniteBy(5)).toBe(true);

    // Overwriting from pos 3 does not clear unfinite at pos 2; overwriting from pos 2 clears it
    cache.written(3);
    expect(cache.unfiniteBy(2)).toBe(true);
    cache.written(2);
    expect(cache.unfiniteBy(2)).toBe(false);
    expect(cache.unfiniteBy(Number.POSITIVE_INFINITY)).toBe(false);
  });

  it("handles putHalves in both float16 and float32 modes and rejects out-of-bounds spans", () => {
    const envHalf = createTestRoom(4096, 4096);
    const { k: kHalf } = createTestKernels(envHalf.room);
    const srcH1 = envHalf.room.alloc(32);
    const srcH2 = envHalf.room.alloc(32);
    const cacheHalf = keyValueCache({ room: envHalf.room, k: kHalf, kvDim: 2, half: true, start: 2, seqLen: 4 });
    cacheHalf.hold(1);
    cacheHalf.place();

    envHalf.room.H[srcH1 / 2] = 0x3c00; // 1.0
    envHalf.room.H[srcH1 / 2 + 1] = 0x4000; // 2.0
    envHalf.room.H[srcH2 / 2] = 0x4000; // 2.0
    envHalf.room.H[srcH2 / 2 + 1] = 0x3c00; // 1.0
    cacheHalf.putHalves(cacheHalf.keys, cacheHalf.values, srcH1, srcH2, 2);
    const outHalf = cacheHalf.read(0, 1);
    expect(Array.from(outHalf.keys)).toEqual([1.0, 2.0]);
    expect(Array.from(outHalf.values)).toEqual([2.0, 1.0]);

    // Zero-width put/putHalves are safe no-ops
    expect(() => cacheHalf.put(0, 0, 0, 0, 0, 0)).not.toThrow();
    expect(() => cacheHalf.putHalves(0, 0, 0, 0, 0)).not.toThrow();

    // Out-of-bounds memory offsets and excessive widths throw RangeError
    expect(() => cacheHalf.put(0, 4096, 0, 0, 0, 2)).toThrow(Error);
    expect(() => cacheHalf.put(-1, 0, 0, 0, 0, 2)).toThrow(Error);
    expect(() => cacheHalf.put(0, 0, 0, 0, 0, 3)).toThrow(Error);
    expect(() => cacheHalf.putHalves(4096, 0, 0, 0, 2)).toThrow(Error);
    expect(() => cacheHalf.putHalves(0, 0, 0, 0, 3)).toThrow(Error);

    // Float32 cache widens via k.from_f16
    const envF32 = createTestRoom(4096, 4096);
    const { k: kF32, calls } = createTestKernels(envF32.room);
    const srcF1 = envF32.room.alloc(32);
    const srcF2 = envF32.room.alloc(32);
    const cacheF32 = keyValueCache({ room: envF32.room, k: kF32, kvDim: 2, half: false, start: 2, seqLen: 4 });
    cacheF32.hold(1);
    cacheF32.place();
    envF32.room.H[srcF1 / 2] = 0x3c00;
    envF32.room.H[srcF1 / 2 + 1] = 0x4000;
    envF32.room.H[srcF2 / 2] = 0x4000;
    envF32.room.H[srcF2 / 2 + 1] = 0x3c00;
    cacheF32.putHalves(cacheF32.keys, cacheF32.values, srcF1, srcF2, 2);
    expect(calls.filter((c) => c.op === "from_f16").length).toBe(2);
    const outF32 = cacheF32.read(0, 1);
    expect(Array.from(outF32.keys)).toEqual([1.0, 2.0]);
    expect(Array.from(outF32.values)).toEqual([2.0, 1.0]);
  });
});
