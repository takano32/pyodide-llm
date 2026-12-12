// tests/unit/runtime-forward-ngram-ple.test.ts (T1727):
// Unit & contract tests for src/runtime/forward/ngram-ple.ts.
import { describe, expect, it } from "vitest";
import {
  DEFAULT_PLE_PRIME,
  NgramPleReader,
  dequantizePleRow,
  ngramBucket,
  pleRowStride,
} from "../../src/runtime/forward/ngram-ple.ts";

function encodeInt8Row(scale: number, values: readonly number[]): Uint8Array {
  const buf = new Uint8Array(4 + values.length);
  new DataView(buf.buffer).setFloat32(0, scale, true);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    buf[4 + i] = v < 0 ? v + 256 : v;
  }
  return buf;
}

function encodeInt4Row(scale: number, nibbles: readonly number[]): Uint8Array {
  const buf = new Uint8Array(4 + Math.ceil(nibbles.length / 2));
  new DataView(buf.buffer).setFloat32(0, scale, true);
  for (let i = 0; i < nibbles.length; i++) {
    const nib = nibbles[i] & 0xf;
    const idx = 4 + (i >> 1);
    if ((i & 1) === 0) {
      buf[idx] |= nib;
    } else {
      buf[idx] |= nib << 4;
    }
  }
  return buf;
}

describe("ngramBucket", () => {
  it("produces deterministic buckets with left-padding for short sequences", () => {
    const bEmpty = ngramBucket([], 3, 64);
    const bShort = ngramBucket([42], 3, 64);
    const bFull = ngramBucket([1, 2, 3], 3, 64);
    const bLong = ngramBucket([999, 1, 2, 3], 3, 64);

    expect(bEmpty).toBeGreaterThanOrEqual(0);
    expect(bEmpty).toBeLessThan(64);
    expect(bShort).toBeGreaterThanOrEqual(0);
    expect(bShort).toBeLessThan(64);
    // Only the last `n` tokens affect the hash
    expect(bLong).toBe(bFull);
    expect(ngramBucket([1, 2, 3], 3, 64, DEFAULT_PLE_PRIME)).toBe(bFull);
  });

  it("rejects invalid n, buckets, prime, and non-finite tokens", () => {
    expect(() => ngramBucket([1], 0, 64)).toThrow("Invalid n-gram parameters");
    expect(() => ngramBucket([1], 3, 0)).toThrow("Invalid n-gram parameters");
    expect(() => ngramBucket([1], 1.5, 64)).toThrow("Invalid n-gram parameters");
    expect(() => ngramBucket([1], 3, Number.NaN)).toThrow("Invalid n-gram parameters");
    expect(() => ngramBucket([1], 3, 64, 0)).toThrow("Invalid prime");
    expect(() => ngramBucket([1, Number.NaN], 3, 64)).toThrow("Invalid token");
    expect(() => ngramBucket([Number.POSITIVE_INFINITY], 1, 64)).toThrow("Invalid token");
  });
});

describe("pleRowStride & dequantizePleRow", () => {
  it("computes strides and decodes int8 and int4 rows accurately", () => {
    expect(pleRowStride(4, "int8")).toBe(8);
    expect(pleRowStride(5, "int4")).toBe(7);

    const row8 = encodeInt8Row(0.5, [-128, -1, 0, 127]);
    const out8 = dequantizePleRow(row8, 4, "int8");
    expect(Array.from(out8)).toEqual([-64, -0.5, 0, 63.5]);

    // int4 nibbles 0..15 map to (nib - 8) * scale; odd dim=3 tests partial last byte
    const row4 = encodeInt4Row(0.25, [0, 8, 15]);
    const out4 = dequantizePleRow(row4, 3, "int4");
    expect(Array.from(out4)).toEqual([-2, 0, 1.75]);
  });

  it("rejects invalid dim, short buffers, short out buffer, and non-finite scales", () => {
    expect(() => pleRowStride(0, "int8")).toThrow("Invalid dim");
    expect(() => pleRowStride(-4, "int4")).toThrow("Invalid dim");
    expect(() => pleRowStride(2.5, "int8")).toThrow("Invalid dim");

    const shortBuf = new Uint8Array(5);
    expect(() => dequantizePleRow(shortBuf, 4, "int8")).toThrow("PLE row buffer too small");

    const validBuf = encodeInt8Row(1.0, [1, 2, 3, 4]);
    expect(() => dequantizePleRow(validBuf, 4, "int8", new Float32Array(2))).toThrow("PLE output buffer too small");

    const nanScale = encodeInt8Row(Number.NaN, [1, 2]);
    expect(() => dequantizePleRow(nanScale, 2, "int8")).toThrow("Non-finite PLE row scale");

    const infScale = encodeInt8Row(Number.POSITIVE_INFINITY, [1, 2]);
    expect(() => dequantizePleRow(infScale, 2, "int8")).toThrow("Non-finite PLE row scale");
  });
});

describe("NgramPleReader", () => {
  function buildTable(buckets: number, dim: number): Uint8Array {
    const stride = pleRowStride(dim, "int8");
    const table = new Uint8Array(buckets * stride);
    for (let b = 0; b < buckets; b++) {
      const row = encodeInt8Row(1.0, Array.from({ length: dim }, (_, i) => ((b + i) % 10) + 1));
      table.set(row, b * stride);
    }
    return table;
  }

  it("validates constructor options and byte range bounds", () => {
    const noop = () => {};
    expect(
      () => new NgramPleReader({ n: 0, buckets: 8, dim: 4, targetLayer: 0, quant: "int8", readRow: noop }),
    ).toThrow("Invalid n");
    expect(
      () => new NgramPleReader({ n: 2, buckets: 0, dim: 4, targetLayer: 0, quant: "int8", readRow: noop }),
    ).toThrow("Invalid buckets");
    expect(
      () => new NgramPleReader({ n: 2, buckets: 8, dim: 0, targetLayer: 0, quant: "int8", readRow: noop }),
    ).toThrow("Invalid dim");
    expect(
      () => new NgramPleReader({ n: 2, buckets: 8, dim: 4, targetLayer: -1, quant: "int8", readRow: noop }),
    ).toThrow("Invalid targetLayer");
    expect(
      () => new NgramPleReader({ n: 2, buckets: 8, dim: 4, targetLayer: 0, quant: "int8", baseOffset: -1, readRow: noop }),
    ).toThrow("Invalid baseOffset");
    expect(
      () => new NgramPleReader({ n: 2, buckets: 8, dim: 4, targetLayer: 0, quant: "int8", cacheRows: 0, readRow: noop }),
    ).toThrow("Invalid cacheRows");
    expect(
      () =>
        new NgramPleReader({
          n: 2,
          buckets: 8,
          dim: 4,
          targetLayer: 0,
          quant: "int8",
          baseOffset: Number.MAX_SAFE_INTEGER - 4,
          readRow: noop,
        }),
    ).toThrow("exceeds MAX_SAFE_INTEGER");
  });

  it("enforces bounded LRU eviction, baseOffset, and target-layer residual addition", () => {
    const buckets = 16;
    const dim = 4;
    const baseOffset = 32;
    const table = buildTable(buckets, dim);
    const backing = new Uint8Array(baseOffset + table.length);
    backing.set(table, baseOffset);

    const reads: number[] = [];
    const reader = new NgramPleReader({
      n: 2,
      buckets,
      dim,
      targetLayer: 3,
      quant: "int8",
      baseOffset,
      cacheRows: 2,
      readRow: (offset, bytes, dst) => {
        reads.push(offset);
        dst.set(backing.subarray(offset, offset + bytes));
      },
    });

    // Pick three token sequences guaranteed to hash to distinct buckets
    const seqs: number[][] = [];
    const seenBuckets = new Set<number>();
    for (let t = 0; t < 100 && seqs.length < 3; t++) {
      const b = ngramBucket([t, t + 1], 2, buckets);
      if (!seenBuckets.has(b)) {
        seenBuckets.add(b);
        seqs.push([t, t + 1]);
      }
    }
    expect(seqs.length).toBe(3);

    const r0 = reader.lookup(seqs[0]);
    reader.lookup(seqs[1]);
    // Refresh seqs[0] so seqs[1] becomes oldest
    const r0Again = reader.lookup(seqs[0]);
    expect(r0Again).toBe(r0);
    expect(reader.hits).toBe(1);
    expect(reader.misses).toBe(2);
    expect(reader.cacheSize).toBe(2);

    // Inserting seqs[2] evicts seqs[1], keeping cacheSize bounded at 2
    reader.lookup(seqs[2]);
    expect(reader.cacheSize).toBe(2);
    expect(reader.misses).toBe(3);

    // seqs[0] is still a hit; seqs[1] was evicted so it misses
    reader.lookup(seqs[0]);
    expect(reader.hits).toBe(2);
    reader.lookup(seqs[1]);
    expect(reader.misses).toBe(4);
    expect(reads.length).toBe(4);

    // addToLayer skips non-target layers and adds on target layer
    const hidden = new Float32Array([10, 20, 30, 40]);
    expect(reader.addToLayer(hidden, seqs[0], 2)).toBe(false);
    expect(Array.from(hidden)).toEqual([10, 20, 30, 40]);
    expect(reader.addToLayer(hidden, seqs[0], 3)).toBe(true);
    expect(Array.from(hidden)).toEqual([10 + r0[0], 20 + r0[1], 30 + r0[2], 40 + r0[3]]);

    // Short hidden vector or invalid layer rejected
    expect(() => reader.addToLayer(new Float32Array(2), seqs[0], 3)).toThrow("hidden buffer too small");
    expect(() => reader.addToLayer(hidden, seqs[0], -1)).toThrow("Invalid layer");
  });

  it("propagates reader errors without polluting cache and enforces clearCache/dispose lifecycle", () => {
    let shouldFail = true;
    const validRow = encodeInt8Row(1.0, [1, 2, 3, 4]);
    const reader = new NgramPleReader({
      n: 2,
      buckets: 8,
      dim: 4,
      targetLayer: 1,
      quant: "int8",
      readRow: (_offset, _bytes, dst) => {
        if (shouldFail) throw new Error("OPFS read failed");
        dst.set(validRow);
      },
    });

    expect(() => reader.lookup([1, 2])).toThrow("OPFS read failed");
    expect(reader.cacheSize).toBe(0);

    shouldFail = false;
    const row = reader.lookup([1, 2]);
    expect(Array.from(row)).toEqual([1, 2, 3, 4]);
    expect(reader.cacheSize).toBe(1);

    // clearCache empties cache while keeping reader usable
    reader.clearCache();
    expect(reader.cacheSize).toBe(0);
    expect(reader.isDisposed).toBe(false);
    expect(Array.from(reader.lookup([1, 2]))).toEqual([1, 2, 3, 4]);

    // dispose is idempotent and blocks subsequent operations
    reader.dispose();
    reader.dispose();
    expect(reader.isDisposed).toBe(true);
    expect(reader.cacheSize).toBe(0);
    expect(() => reader.lookup([1, 2])).toThrow("disposed");
    expect(() => reader.addToLayer(new Float32Array(4), [1, 2], 1)).toThrow("disposed");
  });
});
