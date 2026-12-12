import { describe, expect, it } from "vitest";
import { type CacheKernels, keyValueCache } from "../../src/runtime/forward/cache.ts";
import { GPU_BLOCK } from "../../src/runtime/forward/choice.ts";
import type { Room } from "../../src/runtime/forward/kinds.ts";
import { halfToFloat } from "../../src/runtime/forward/memory.ts";
import { type StagingCache, type StagingKernels, stagingReader } from "../../src/runtime/forward/staging.ts";

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

function floatToHalf(val: number): number {
  f32Scratch[0] = val;
  const x = u32Scratch[0];
  const sign = (x >> 16) & 0x8000;
  const exp = ((x >> 23) & 0xff) - 127;
  const mant = x & 0x7fffff;
  if (exp === 128) return sign | 0x7c00 | (mant ? 0x0200 : 0);
  if (exp > 15) return sign | 0x7c00;
  if (exp < -14) return sign;
  return sign | ((exp + 15) << 10) | (mant >> 13);
}

function makeTestRoom(initialBytes: number): Room {
  let buf = new ArrayBuffer(initialBytes);
  let cursor = 64;
  const room: Room = {
    U: new Uint8Array(buf),
    F: new Float32Array(buf),
    H: new Uint16Array(buf),
    I: new Int32Array(buf),
    alloc(bytes: number) {
      const aligned = (cursor + 15) & ~15;
      if (aligned + bytes > buf.byteLength) {
        throw new Error(`Test room out of memory: need ${aligned + bytes}, have ${buf.byteLength}`);
      }
      cursor = aligned;
      const offset = cursor;
      cursor += bytes;
      return offset;
    },
    grow(bytes: number) {
      const next = new ArrayBuffer(bytes);
      new Uint8Array(next).set(new Uint8Array(buf));
      buf = next;
      room.U = new Uint8Array(buf);
      room.F = new Float32Array(buf);
      room.H = new Uint16Array(buf);
      room.I = new Int32Array(buf);
    },
  };
  return room;
}

function makeKernels(room: Room): CacheKernels & StagingKernels {
  return {
    to_f16(dst: number, src: number, n: number) {
      for (let i = 0; i < n; i++) {
        room.H[dst / 2 + i] = floatToHalf(room.F[src / 4 + i]);
      }
    },
    from_f16(dst: number, src: number, n: number) {
      for (let i = 0; i < n; i++) {
        room.F[dst / 4 + i] = halfToFloat(room.H[src / 2 + i]);
      }
    },
    finite_f16(src: number, n: number) {
      for (let i = 0; i < n; i++) {
        const bits = room.H[src / 2 + i];
        if ((bits & 0x7c00) === 0x7c00) return 0;
      }
      return 1;
    },
  };
}

describe("stagingReader with real keyValueCache", () => {
  it("copies staged float16 keys/values across full, ring, narrow, and zero-width layers", () => {
    const room = makeTestRoom(512 * 1024);
    const k = makeKernels(room);
    const kvDim = 4;
    const attending = 4;

    const cache = keyValueCache({ room, k, kvDim, half: true, start: 16, seqLen: 64 });
    // Layer 0: full block width=4
    // Layer 1: ring window=4 (ringPositions(4, 64) > 0) width=2
    // Layer 2: shared/zero-width layer (skipped)
    // Layer 3: full block narrow width=2
    cache.hold(attending, [0, 4, 0, 0], [4, 2, 0, 2]);
    const staging = room.alloc(2 * attending * GPU_BLOCK * kvDim * 2);
    cache.place();

    const { fromStaging, stagingFinite } = stagingReader({ k, cache, staging, attending, kvDim });
    const stride = GPU_BLOCK * kvDim * 2;

    // Populate 3 positions in staging for layers 0, 1, 3 (leave layer 2 with NaN bits to verify width=0 is skipped).
    const writeHalf = (byteOff: number, val: number) => {
      room.H[byteOff / 2] = floatToHalf(val);
    };
    for (let t = 0; t < 3; t++) {
      // Layer 0 (width 4)
      for (let i = 0; i < 4; i++) {
        writeHalf(staging + 0 * stride + (t * 4 + i) * 2, 1 + t + i * 0.25);
        writeHalf(staging + (attending + 0) * stride + (t * 4 + i) * 2, -(1 + t + i * 0.25));
      }
      // Layer 1 (ring, width 2)
      for (let i = 0; i < 2; i++) {
        writeHalf(staging + 1 * stride + (t * 2 + i) * 2, 10 + t + i * 0.5);
        writeHalf(staging + (attending + 1) * stride + (t * 2 + i) * 2, -(10 + t + i * 0.5));
      }
      // Layer 2 (width 0): intentionally put NaN bits; must be ignored by both stagingFinite and fromStaging.
      room.H[(staging + 2 * stride + t * 2) / 2] = 0x7e00;
      room.H[(staging + (attending + 2) * stride + t * 2) / 2] = 0x7c00;
      // Layer 3 (full, width 2)
      for (let i = 0; i < 2; i++) {
        writeHalf(staging + 3 * stride + (t * 2 + i) * 2, 20 + t + i);
        writeHalf(staging + (attending + 3) * stride + (t * 2 + i) * 2, -(20 + t + i));
      }
    }

    expect(stagingFinite(3)).toBe(true);
    fromStaging(0, 3);

    const ring1 = cache.ring(1);
    expect(ring1).not.toBeNull();
    if (ring1) {
      expect(ring1.latest).toBe(2);
      // Verify ring dual-slot mirror write (slot and slot + size * row match identically).
      const twice = ring1.size * ring1.row;
      for (let t = 0; t < 3; t++) {
        const slot = (t % ring1.size) * ring1.row;
        for (let b = 0; b < ring1.row; b++) {
          expect(room.U[ring1.keys + slot + b]).toBe(room.U[ring1.keys + slot + twice + b]);
          expect(room.U[ring1.values + slot + b]).toBe(room.U[ring1.values + slot + twice + b]);
        }
      }
    }

    const read = cache.read(0, 3);
    // Layer 0 (3 * 4 = 12 values) + Layer 1 (3 * 2 = 6 values) + Layer 3 (3 * 2 = 6 values) = 24 values
    expect(read.keys.length).toBe(24);
    expect(read.keys[0]).toBeCloseTo(1.0, 2);
    expect(read.values[0]).toBeCloseTo(-1.0, 2);
    // Layer 1 pos 2, dim 1 => 10 + 2 + 0.5 = 12.5
    expect(read.keys[12 + 2 * 2 + 1]).toBeCloseTo(12.5, 2);
    // Layer 3 pos 2, dim 1 => 20 + 2 + 1 = 23
    expect(read.keys[18 + 2 * 2 + 1]).toBeCloseTo(23, 2);

    // Subsequent write updates ring.latest monotonically and wraps around ring.size.
    fromStaging(3, 2);
    if (ring1) {
      expect(ring1.latest).toBe(4);
    }
    // Rewriting from pos 0 resets ring.latest to count - 1.
    fromStaging(0, 2);
    if (ring1) {
      expect(ring1.latest).toBe(1);
    }
  });

  it("detects non-finite float16 values in both key and value halves via stagingFinite", () => {
    const room = makeTestRoom(128 * 1024);
    const k = makeKernels(room);
    const kvDim = 2;
    const attending = 2;

    const cache = keyValueCache({ room, k, kvDim, half: false, start: 8, seqLen: 16 });
    cache.hold(attending);
    const staging = room.alloc(2 * attending * GPU_BLOCK * kvDim * 2);
    cache.place();

    const { stagingFinite } = stagingReader({ k, cache, staging, attending, kvDim });
    const stride = GPU_BLOCK * kvDim * 2;

    // All zero bits are +0.0 (finite).
    expect(stagingFinite(4)).toBe(true);

    // Inject +Infinity into value half of layer 1 at position 2.
    const valOff = staging + (attending + 1) * stride + (2 * kvDim + 1) * 2;
    room.H[valOff / 2] = 0x7c00;
    expect(stagingFinite(2)).toBe(true); // position 2 not yet inspected
    expect(stagingFinite(3)).toBe(false); // position 2 inspected -> detects infinity

    // Clear value infinity and inject NaN into key half of layer 0 at position 0.
    room.H[valOff / 2] = 0;
    room.H[staging / 2] = 0x7e00;
    expect(stagingFinite(1)).toBe(false);
  });

  it("supports fp32 cache conversion via putHalves and clean cache.reset() reuse", () => {
    const room = makeTestRoom(128 * 1024);
    const k = makeKernels(room);
    const kvDim = 2;
    const cache = keyValueCache({ room, k, kvDim, half: false, start: 8, seqLen: 16 });
    cache.hold(1);
    const staging = room.alloc(2 * GPU_BLOCK * kvDim * 2);
    cache.place();

    const { fromStaging } = stagingReader({ k, cache, staging, attending: 1, kvDim });
    const stride = GPU_BLOCK * kvDim * 2;
    room.H[staging / 2] = floatToHalf(3.5);
    room.H[staging / 2 + 1] = floatToHalf(-2.25);
    room.H[(staging + stride) / 2] = floatToHalf(0.75);
    room.H[(staging + stride) / 2 + 1] = floatToHalf(4.0);

    fromStaging(0, 1);
    const beforeReset = cache.read(0, 1);
    expect([...beforeReset.keys]).toEqual([3.5, -2.25]);
    expect([...beforeReset.values]).toEqual([0.75, 4.0]);

    cache.reset();
    const afterReset = cache.read(0, 1);
    expect([...afterReset.keys]).toEqual([0, 0]);
    expect([...afterReset.values]).toEqual([0, 0]);
  });
});

describe("stagingReader boundary, state, and atomicity guards", () => {
  function makeMockCache(overrides: Partial<StagingCache> = {}): StagingCache & {
    writtenCalls: number[];
    putCalls: number;
  } {
    const writtenCalls: number[] = [];
    let putCalls = 0;
    const base: StagingCache & { writtenCalls: number[]; putCalls: number } = {
      capacity: 8,
      keys: 1024,
      values: 2048,
      written(pos: number) {
        writtenCalls.push(pos);
      },
      ring() {
        return null;
      },
      width() {
        return 2;
      },
      row() {
        return 4;
      },
      offset(i: number) {
        return i * 4;
      },
      index(l: number) {
        return l;
      },
      putHalves() {
        putCalls++;
      },
      writtenCalls,
      get putCalls() {
        return putCalls;
      },
      ...overrides,
    };
    return base;
  }

  const okKernels: StagingKernels = {
    finite_f16: () => 1,
  };

  it("rejects invalid constructor arguments", () => {
    const cache = makeMockCache();
    expect(() => stagingReader({ k: okKernels, cache, staging: -1, attending: 1, kvDim: 2 })).toThrow(/staging/);
    expect(() => stagingReader({ k: okKernels, cache, staging: 1.5, attending: 1, kvDim: 2 })).toThrow(/staging/);
    expect(() => stagingReader({ k: okKernels, cache, staging: 16, attending: -1, kvDim: 2 })).toThrow(/attending/);
    expect(() => stagingReader({ k: okKernels, cache, staging: 16, attending: 1, kvDim: Number.NaN })).toThrow(/kvDim/);
  });

  it("allows staging=0 at construction (CPU-only) and handles count=0 / attending=0 as no-ops", () => {
    const cache = makeMockCache();
    const cpuOnly = stagingReader({ k: okKernels, cache, staging: 0, attending: 2, kvDim: 4 });
    expect(cpuOnly.stagingFinite(0)).toBe(true);
    cpuOnly.fromStaging(0, 0);
    expect(cache.writtenCalls).toEqual([]);
    expect(cache.putCalls).toBe(0);

    // Non-zero count when staging === 0 must fail explicitly.
    expect(() => cpuOnly.fromStaging(0, 1)).toThrow(/not allocated/);
    expect(() => cpuOnly.stagingFinite(1)).toThrow(/not allocated/);

    // attending === 0 is always a safe no-op even if staging === 0.
    const noAttending = stagingReader({ k: okKernels, cache, staging: 0, attending: 0, kvDim: 0 });
    expect(noAttending.stagingFinite(4)).toBe(true);
    noAttending.fromStaging(0, 4);
    expect(cache.writtenCalls).toEqual([]);
  });

  it("rejects invalid pos, count > GPU_BLOCK, width > kvDim, and capacity overflow without mutating cache", () => {
    const cache = makeMockCache({ capacity: 4 });
    const reader = stagingReader({ k: okKernels, cache, staging: 64, attending: 2, kvDim: 2 });

    expect(() => reader.fromStaging(-1, 1)).toThrow(/pos/);
    expect(() => reader.fromStaging(0, -1)).toThrow(/count/);
    expect(() => reader.fromStaging(0, GPU_BLOCK + 1)).toThrow(/GPU_BLOCK/);
    expect(() => reader.stagingFinite(-1)).toThrow(/count/);
    expect(() => reader.stagingFinite(GPU_BLOCK + 1)).toThrow(/GPU_BLOCK/);

    // Capacity overflow on layer 0/1 must reject BEFORE calling cache.written() or putHalves().
    expect(() => reader.fromStaging(3, 2)).toThrow(/exceeds cache capacity/);
    expect(cache.writtenCalls).toEqual([]);
    expect(cache.putCalls).toBe(0);

    // Layer 1 width > kvDim must fail before layer 0 is written (atomicity).
    const badWidthCache = makeMockCache({
      capacity: 16,
      width: (l: number) => (l === 0 ? 2 : 4),
    });
    const badWidthReader = stagingReader({ k: okKernels, cache: badWidthCache, staging: 64, attending: 2, kvDim: 2 });
    expect(() => badWidthReader.fromStaging(0, 2)).toThrow(/exceeds staging kvDim/);
    expect(badWidthCache.writtenCalls).toEqual([]);
    expect(badWidthCache.putCalls).toBe(0);
    expect(() => badWidthReader.stagingFinite(2)).toThrow(/exceeds staging kvDim/);

    // Invalid ring.size (0) must fail before mutating cache.
    const badRingCache = makeMockCache({
      capacity: 16,
      ring: (l: number) => (l === 1 ? { size: 0, keys: 0, values: 0, row: 4, latest: -1 } : null),
    });
    const badRingReader = stagingReader({ k: okKernels, cache: badRingCache, staging: 64, attending: 2, kvDim: 2 });
    expect(() => badRingReader.fromStaging(0, 1)).toThrow(/ring\[1\]\.size/);
    expect(badRingCache.writtenCalls).toEqual([]);
    expect(badRingCache.putCalls).toBe(0);
  });
});
