import { describe, expect, it } from "vitest";
import { planBufferShards } from "../../src/runtime/gpu/weights.ts";

const MiB = 1024 * 1024;

describe("T1067 WebGPU maxStorageBufferBindingSize / maxBufferSize automatic sharding", () => {
  it("keeps matrices fitting within min(maxStorageBufferBindingSize, maxBufferSize) as a single shard", () => {
    const shards = planBufferShards({
      rows: 32000,
      rowBytes: 2048, // ~62.5 MiB
      maxStorageBufferBindingSize: 128 * MiB,
      maxBufferSize: 256 * MiB,
    });
    expect(shards).toEqual([[0, 32000]]);
  });

  it("shards oversized Qwen/Llama classifiers across aligned row boundaries respecting both limits", () => {
    // 151,936 vocab * 4,096 bytes = 593.5 MiB > 128 MiB binding limit
    const rows = 151_936;
    const rowBytes = 4096;
    const bindingLimit = 128 * MiB;
    const shards = planBufferShards({
      rows,
      rowBytes,
      maxStorageBufferBindingSize: bindingLimit,
      maxBufferSize: 683 * MiB,
      minStorageBufferOffsetAlignment: 256,
    });

    expect(shards.length).toBeGreaterThanOrEqual(5);
    let expectedFirst = 0;
    let totalRows = 0;
    for (const [first, count] of shards) {
      expect(first).toBe(expectedFirst);
      expect(first % (256 / 4)).toBe(0);
      expect(count).toBeGreaterThan(0);
      expect(count * rowBytes).toBeLessThanOrEqual(bindingLimit);
      expectedFirst += count;
      totalRows += count;
    }
    expect(totalRows).toBe(rows);
  });

  it("uses the tighter of maxBufferSize and maxStorageBufferBindingSize and handles non-aligned remainders", () => {
    const rows = 32_001;
    const rowBytes = 4096; // 125.004 MiB
    const shards = planBufferShards({
      rows,
      rowBytes,
      maxStorageBufferBindingSize: 256 * MiB,
      maxBufferSize: 64 * MiB, // tighter than binding limit
      minStorageBufferOffsetAlignment: 512,
    });
    expect(shards.length).toBeGreaterThanOrEqual(2);
    expect(shards.reduce((acc, [, c]) => acc + c, 0)).toBe(rows);
    for (const [first, count] of shards) {
      expect(first % (512 / 4)).toBe(0);
      expect(count * rowBytes).toBeLessThanOrEqual(64 * MiB);
    }
  });

  it("throws clear diagnostics on impossible alignment/limit or invalid dimensions", () => {
    expect(() =>
      planBufferShards({
        rows: 128,
        rowBytes: 1024 * 1024,
        maxStorageBufferBindingSize: 16 * MiB, // 64 aligned rows need 64 MiB > 16 MiB
        maxBufferSize: 16 * MiB,
        minStorageBufferOffsetAlignment: 256,
      }),
    ).toThrow(/more than a buffer of this GPU/);

    expect(() =>
      planBufferShards({
        rows: 0,
        rowBytes: 1024,
        maxStorageBufferBindingSize: 128 * MiB,
        maxBufferSize: 128 * MiB,
      }),
    ).toThrow(/invalid rows/);
  });
});
