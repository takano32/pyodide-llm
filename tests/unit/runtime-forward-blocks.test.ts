import { describe, expect, it } from "vitest";
import type { Part, Plan, Tensor } from "../../src/runtime/contracts/plan.ts";
import { blockTables } from "../../src/runtime/forward/blocks.ts";
import type { BlockTablesKernels, RelaxedBlockKernels } from "../../src/runtime/forward/blocks.ts";
import { BLOCK_TABLES, SPREAD_THREADS, spreadBytes } from "../../src/runtime/jobs.ts";

function makeMemory(pages = 16): WebAssembly.Memory {
  return new WebAssembly.Memory({ initial: pages });
}

function makeAllocator(start = 64): { alloc: (bytes: number) => number; calls: number[] } {
  let cursor = start;
  const calls: number[] = [];
  return {
    calls,
    alloc(bytes: number): number {
      calls.push(bytes);
      const offset = cursor;
      cursor += Math.ceil(bytes / 64) * 64;
      return offset;
    },
  };
}

function makeTensor(kind: Tensor["kind"], shape: number[], offset = 0, layers?: Part[]): Tensor {
  return { kind, offset, shape, group: 256, scales: 0, ...(layers ? { layers } : {}) };
}

function defaultPartsOf(t: Tensor): Part[] {
  return t.layers ?? [{ kind: t.kind, offset: t.offset, group: t.group, scales: t.scales }];
}

function makeExactSignedDots(memory: WebAssembly.Memory): (out: number, a: number, b: number) => void {
  return (out: number, a: number, b: number): void => {
    const i8 = new Int8Array(memory.buffer);
    const i32 = new Int32Array(memory.buffer);
    const outWord = out / 4;
    for (let lane = 0; lane < 4; lane++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const idx = lane * 4 + k;
        sum += i8[a + idx] * i8[b + idx];
      }
      i32[outWord + lane] = sum;
    }
  };
}

function makeUnsignedSecondSignedDots(memory: WebAssembly.Memory): (out: number, a: number, b: number) => void {
  return (out: number, a: number, b: number): void => {
    const i8 = new Int8Array(memory.buffer);
    const u8 = new Uint8Array(memory.buffer);
    const i32 = new Int32Array(memory.buffer);
    const outWord = out / 4;
    for (let lane = 0; lane < 4; lane++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const idx = lane * 4 + k;
        sum += i8[a + idx] * u8[b + idx];
      }
      i32[outWord + lane] = sum;
    }
  };
}

describe("runtime/forward/blocks blockTables (T1706)", () => {
  it("builds block tables without relaxed kernels and returns spread=0", () => {
    const memory = makeMemory(4);
    const allocator = makeAllocator(128);
    const seenCalls: Array<[number, number]> = [];
    const k: BlockTablesKernels = {
      sb_tables(tables: number, codebooks: number): number {
        seenCalls.push([tables, codebooks]);
        return BLOCK_TABLES;
      },
    };
    const tensors: Plan["tensors"] = {
      codebooks: makeTensor("u8", [1024], 512),
      wq: makeTensor("Q4_K", [64, 512]),
    };

    const result = blockTables({
      k,
      relaxed: null,
      alloc: allocator.alloc,
      memory,
      base: 256,
      tensors,
      partsOf: defaultPartsOf,
      signed: undefined,
    });

    expect(result).toEqual({ tables: 128, spread: 0 });
    expect(allocator.calls).toEqual([BLOCK_TABLES]);
    expect(seenCalls).toEqual([[128, 256 + 512]]);
  });

  it("allocates spread scratch for the widest tabled tensor when signed=true", () => {
    const memory = makeMemory(16);
    const allocator = makeAllocator(64);
    const k: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };
    const relaxed: RelaxedBlockKernels = { mul_mat_sb_wide: () => undefined };
    const tensors: Plan["tensors"] = {
      codebooks: makeTensor("u8", [256], 0),
      // Non-tabled wide tensor must be ignored when computing widest tabled row.
      token_embedding_table: makeTensor("f32", [1000, 8192]),
      wq: makeTensor("Q4_K", [128, 512]),
      // Multi-layer stack where one layer is tabled (Q6_K) with width 1024.
      w1: makeTensor("layers", [2, 256, 1024], 0, [
        { kind: "int8", offset: 0, group: 32, scales: 0 },
        { kind: "Q6_K", offset: 1024, group: 256, scales: 0 },
      ]),
    };

    const result = blockTables({
      k,
      relaxed,
      alloc: allocator.alloc,
      memory,
      base: 0,
      tensors,
      partsOf: defaultPartsOf,
      signed: true,
    });

    const expectedSpreadBytes = SPREAD_THREADS * spreadBytes(1024);
    expect(allocator.calls).toEqual([BLOCK_TABLES, expectedSpreadBytes]);
    expect(result.tables).toBe(64);
    expect(result.spread).toBeGreaterThan(result.tables);
  });

  it("skips signed probe and spread allocation when signed=false", () => {
    const memory = makeMemory(4);
    const allocator = makeAllocator(64);
    let probed = false;
    const k: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };
    const relaxed: RelaxedBlockKernels = {
      mul_mat_sb_wide: () => undefined,
      signed_dots: () => {
        probed = true;
      },
    };
    const tensors: Plan["tensors"] = {
      codebooks: makeTensor("u8", [64], 0),
      wq: makeTensor("Q4_K", [64, 512]),
    };

    const result = blockTables({
      k,
      relaxed,
      alloc: allocator.alloc,
      memory,
      base: 0,
      tensors,
      partsOf: defaultPartsOf,
      signed: false,
    });

    expect(probed).toBe(false);
    expect(result.spread).toBe(0);
    expect(allocator.calls).toEqual([BLOCK_TABLES]);
  });

  it("probes signed_dots dynamically, enables spread on exact signed SIMD, and wipes scratch", () => {
    const memory = makeMemory(16);
    const allocator = makeAllocator(64);
    const scratchOffsets: number[] = [];
    const trackingAlloc = (bytes: number): number => {
      const off = allocator.alloc(bytes);
      if (bytes === 64) scratchOffsets.push(off);
      return off;
    };
    const k: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };
    const relaxed: RelaxedBlockKernels = {
      mul_mat_sb_wide: () => undefined,
      signed_dots: makeExactSignedDots(memory),
    };
    const tensors: Plan["tensors"] = {
      codebooks: makeTensor("u8", [64], 0),
      wq: makeTensor("Q4_K", [64, 256]),
    };

    const result = blockTables({
      k,
      relaxed,
      alloc: trackingAlloc,
      memory,
      base: 0,
      tensors,
      partsOf: defaultPartsOf,
      signed: undefined,
    });

    expect(result.spread).toBeGreaterThan(0);
    expect(scratchOffsets).toHaveLength(1);
    const scratchStart = scratchOffsets[0];
    const scratchBytes = new Uint8Array(memory.buffer, scratchStart, 48);
    expect(Array.from(scratchBytes).every((b) => b === 0)).toBe(true);
  });

  it("disables spread and wipes scratch when signed_dots treats second operand as unsigned", () => {
    const memory = makeMemory(4);
    const allocator = makeAllocator(64);
    const scratchOffsets: number[] = [];
    const trackingAlloc = (bytes: number): number => {
      const off = allocator.alloc(bytes);
      if (bytes === 64) scratchOffsets.push(off);
      return off;
    };
    const k: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };
    const relaxed: RelaxedBlockKernels = {
      mul_mat_sb_wide: () => undefined,
      signed_dots: makeUnsignedSecondSignedDots(memory),
    };
    const tensors: Plan["tensors"] = {
      codebooks: makeTensor("u8", [64], 0),
      wq: makeTensor("Q4_K", [64, 256]),
    };

    const result = blockTables({
      k,
      relaxed,
      alloc: trackingAlloc,
      memory,
      base: 0,
      tensors,
      partsOf: defaultPartsOf,
      signed: undefined,
    });

    expect(result.spread).toBe(0);
    expect(scratchOffsets).toHaveLength(1);
    const scratchBytes = new Uint8Array(memory.buffer, scratchOffsets[0], 48);
    expect(Array.from(scratchBytes).every((b) => b === 0)).toBe(true);
  });

  it("wipes scratch memory via finally even when signed_dots throws", () => {
    const memory = makeMemory(4);
    const allocator = makeAllocator(64);
    const scratchOffsets: number[] = [];
    const trackingAlloc = (bytes: number): number => {
      const off = allocator.alloc(bytes);
      if (bytes === 64) scratchOffsets.push(off);
      return off;
    };
    const k: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };
    const relaxed: RelaxedBlockKernels = {
      mul_mat_sb_wide: () => undefined,
      signed_dots: () => {
        throw new Error("simulated trap in signed_dots");
      },
    };
    const tensors: Plan["tensors"] = {
      codebooks: makeTensor("u8", [64], 0),
      wq: makeTensor("Q4_K", [64, 256]),
    };

    expect(() =>
      blockTables({
        k,
        relaxed,
        alloc: trackingAlloc,
        memory,
        base: 0,
        tensors,
        partsOf: defaultPartsOf,
        signed: undefined,
      }),
    ).toThrow("simulated trap in signed_dots");

    expect(scratchOffsets).toHaveLength(1);
    const scratchBytes = new Uint8Array(memory.buffer, scratchOffsets[0], 48);
    expect(Array.from(scratchBytes).every((b) => b === 0)).toBe(true);
  });

  it("falls back to spread=0 when relaxed lacks signed_dots or when no tabled tensors exist", () => {
    const memory = makeMemory(4);
    const k: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };

    // Missing signed_dots function on relaxed kernel table.
    const alloc1 = makeAllocator(64);
    const res1 = blockTables({
      k,
      relaxed: { mul_mat_sb_wide: () => undefined },
      alloc: alloc1.alloc,
      memory,
      base: 0,
      tensors: { codebooks: makeTensor("u8", [64], 0), wq: makeTensor("Q4_K", [64, 256]) },
      partsOf: defaultPartsOf,
      signed: undefined,
    });
    expect(res1.spread).toBe(0);

    // Codebooks present with signed=true, but zero tabled tensors (previously Math.max() => -Infinity).
    const alloc2 = makeAllocator(64);
    const res2 = blockTables({
      k,
      relaxed: { mul_mat_sb_wide: () => undefined },
      alloc: alloc2.alloc,
      memory,
      base: 0,
      tensors: { codebooks: makeTensor("u8", [64], 0), wq: makeTensor("int8", [64, 256]) },
      partsOf: defaultPartsOf,
      signed: true,
    });
    expect(res2.spread).toBe(0);
    expect(alloc2.calls).toEqual([BLOCK_TABLES]);
  });

  it("rejects missing/corrupted codebooks, invalid base, and sb_tables size mismatch", () => {
    const memory = makeMemory(4);
    const okKernels: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };

    // Missing codebooks does not allocate block tables.
    const allocMissing = makeAllocator(64);
    expect(() =>
      blockTables({
        k: okKernels,
        relaxed: null,
        alloc: allocMissing.alloc,
        memory,
        base: 0,
        tensors: { wq: makeTensor("Q4_K", [64, 256]) },
        partsOf: defaultPartsOf,
        signed: undefined,
      }),
    ).toThrow("did not make their tables");
    expect(allocMissing.calls).toEqual([]);

    // Negative / NaN base rejected.
    for (const badBase of [-1, Number.NaN, Number.POSITIVE_INFINITY, 1.5]) {
      expect(() =>
        blockTables({
          k: okKernels,
          relaxed: null,
          alloc: makeAllocator(64).alloc,
          memory,
          base: badBase,
          tensors: { codebooks: makeTensor("u8", [64], 0) },
          partsOf: defaultPartsOf,
          signed: undefined,
        }),
      ).toThrow("Invalid checkpoint base offset");
    }

    // Codebooks offset past memory end rejected.
    expect(() =>
      blockTables({
        k: okKernels,
        relaxed: null,
        alloc: makeAllocator(64).alloc,
        memory,
        base: memory.buffer.byteLength,
        tensors: { codebooks: makeTensor("u8", [64], 16) },
        partsOf: defaultPartsOf,
        signed: undefined,
      }),
    ).toThrow("exceeds WebAssembly memory size");

    // sb_tables returning unexpected byte count rejected.
    expect(() =>
      blockTables({
        k: { sb_tables: () => BLOCK_TABLES - 1 },
        relaxed: null,
        alloc: makeAllocator(64).alloc,
        memory,
        base: 0,
        tensors: { codebooks: makeTensor("u8", [64], 0) },
        partsOf: defaultPartsOf,
        signed: undefined,
      }),
    ).toThrow("did not make their tables");
  });

  it("rejects invalid tabled tensor widths and out-of-bounds or unaligned allocations", () => {
    const memory = makeMemory(4);
    const okKernels: BlockTablesKernels = { sb_tables: () => BLOCK_TABLES };
    const relaxed: RelaxedBlockKernels = {
      mul_mat_sb_wide: () => undefined,
      signed_dots: makeExactSignedDots(memory),
    };

    // Empty, zero, negative, and NaN widths on tabled tensors rejected.
    for (const badShape of [[], [64, 0], [64, -256], [64, Number.NaN]]) {
      expect(() =>
        blockTables({
          k: okKernels,
          relaxed,
          alloc: makeAllocator(64).alloc,
          memory,
          base: 0,
          tensors: { codebooks: makeTensor("u8", [64], 0), wq: makeTensor("Q4_K", badShape) },
          partsOf: defaultPartsOf,
          signed: true,
        }),
      ).toThrow("Invalid tabled tensor row width");
    }

    // Out-of-bounds tables allocation rejected.
    expect(() =>
      blockTables({
        k: okKernels,
        relaxed: null,
        alloc: () => memory.buffer.byteLength - 16,
        memory,
        base: 0,
        tensors: { codebooks: makeTensor("u8", [64], 0) },
        partsOf: defaultPartsOf,
        signed: undefined,
      }),
    ).toThrow("exceeds WebAssembly memory size");

    // Unaligned scratch offset for signed_dots rejected.
    let callIdx = 0;
    expect(() =>
      blockTables({
        k: okKernels,
        relaxed,
        alloc: () => (callIdx++ === 0 ? 64 : 66),
        memory,
        base: 0,
        tensors: { codebooks: makeTensor("u8", [64], 0), wq: makeTensor("Q4_K", [64, 256]) },
        partsOf: defaultPartsOf,
        signed: undefined,
      }),
    ).toThrow("4-byte aligned");

    // Out-of-bounds spread allocation rejected on small memory (1 page = 64 KiB).
    const tinyMemory = makeMemory(1);
    expect(() =>
      blockTables({
        k: okKernels,
        relaxed,
        alloc: makeAllocator(64).alloc,
        memory: tinyMemory,
        base: 0,
        tensors: { codebooks: makeTensor("u8", [64], 0), wq: makeTensor("Q4_K", [64, 1024]) },
        partsOf: defaultPartsOf,
        signed: true,
      }),
    ).toThrow("exceeds WebAssembly memory size");
  });
});
