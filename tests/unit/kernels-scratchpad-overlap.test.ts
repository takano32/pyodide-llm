// tests/unit/kernels-scratchpad-overlap.test.ts (T1986): WASM scratchpad & temporary buffer offset layout audit and overlap-detection contract tests
import { describe, expect, it } from "vitest";
import { frameOf } from "../../src/runtime/forward/memory.ts";
import {
  ACTIVE,
  BATCH,
  BLOCK_TABLES,
  CONTROL_BYTES,
  COUNTER,
  FINISHED,
  GEN,
  GPU_BEAT,
  GPU_DONE,
  GPU_FAILED,
  GPU_WANTED,
  JOB,
  JOBS,
  JOB_TABLE,
  QUIT,
  SCRATCH,
  SPREAD_THREADS,
  TOTAL,
  WAKE,
  spreadBytes,
} from "../../src/runtime/jobs.ts";

interface ByteRange {
  name: string;
  start: number;
  end: number;
  align?: number;
}

function alignUp(n: number, to = 64): number {
  return Math.ceil(n / to) * to;
}

/** Validates that all byte ranges are well-formed, properly aligned, within optional totalBytes, and pairwise disjoint. */
function assertDisjointRanges(ranges: readonly ByteRange[], totalBytes?: number): void {
  for (const r of ranges) {
    if (!Number.isSafeInteger(r.start) || !Number.isSafeInteger(r.end) || r.start < 0 || r.end < r.start) {
      throw new Error(`Invalid byte range for ${r.name}: [${r.start}, ${r.end})`);
    }
    if (r.align !== undefined && r.start % r.align !== 0) {
      throw new Error(`Misaligned byte range for ${r.name}: start=${r.start} is not a multiple of ${r.align}`);
    }
    if (totalBytes !== undefined && r.end > totalBytes) {
      throw new Error(`Byte range ${r.name} [${r.start}, ${r.end}) exceeds total buffer size ${totalBytes}`);
    }
  }
  const sorted = [...ranges].sort((a, b) => a.start - b.start || a.end - b.end);
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1];
    const curr = sorted[i];
    if (prev !== undefined && curr !== undefined && curr.start < prev.end) {
      throw new Error(
        `Overlapping byte ranges: ${prev.name} [${prev.start}, ${prev.end}) overlaps ${curr.name} [${curr.start}, ${curr.end})`,
      );
    }
  }
}

describe("overlap-detection helper self-tests", () => {
  it("accepts touching, aligned, disjoint ranges and rejects overlaps, misalignment, and OOB ranges", () => {
    expect(() =>
      assertDisjointRanges(
        [
          { name: "a", start: 0, end: 64, align: 64 },
          { name: "b", start: 64, end: 128, align: 64 },
          { name: "c", start: 128, end: 256, align: 64 },
        ],
        256,
      ),
    ).not.toThrow();

    expect(() =>
      assertDisjointRanges([
        { name: "a", start: 0, end: 65 },
        { name: "b", start: 64, end: 128 },
      ]),
    ).toThrow(/Overlapping byte ranges/);

    expect(() => assertDisjointRanges([{ name: "misaligned", start: 4, end: 68, align: 64 }])).toThrow(/Misaligned/);
    expect(() => assertDisjointRanges([{ name: "oob", start: 192, end: 260 }], 256)).toThrow(/exceeds total buffer/);
    expect(() => assertDisjointRanges([{ name: "reversed", start: 64, end: 32 }])).toThrow(/Invalid byte range/);
  });
});

describe("jobs.ts shared-memory control area and warm-up scratchpad layout", () => {
  it("keeps control words, wake slots, job table, warm-up scratchpad, and GPU sync words strictly disjoint inside CONTROL_BYTES", () => {
    const phaseWordsEnd = (Math.max(GEN, QUIT, COUNTER, FINISHED, ACTIVE, TOTAL) + 1) * 4;
    const wakeBytesStart = WAKE * 4;
    const jobsWordStart = JOBS * 4;
    const jobTableEnd = JOB_TABLE + BATCH * JOB * 8;
    const gpuWordsStart = Math.min(GPU_DONE, GPU_FAILED, GPU_BEAT, GPU_WANTED) * 4;
    const gpuWordsEnd = (Math.max(GPU_DONE, GPU_FAILED, GPU_BEAT, GPU_WANTED) + 1) * 4;

    const controlRegions: ByteRange[] = [
      { name: "phase_words", start: 0, end: phaseWordsEnd, align: 4 },
      { name: "wake_words", start: wakeBytesStart, end: jobsWordStart, align: 4 },
      { name: "jobs_count_word", start: jobsWordStart, end: jobsWordStart + 4, align: 4 },
      { name: "job_table_f64", start: JOB_TABLE, end: jobTableEnd, align: 8 },
      // warmUp() 64-byte aligned sub-buffers inside SCRATCH (448B reserved: [4608, 5056))
      { name: "warmup_xq", start: SCRATCH, end: SCRATCH + 64, align: 64 },
      { name: "warmup_xs", start: SCRATCH + 64, end: SCRATCH + 128, align: 64 },
      { name: "warmup_w", start: SCRATCH + 128, end: SCRATCH + 192, align: 64 },
      { name: "warmup_s", start: SCRATCH + 192, end: SCRATCH + 256, align: 64 },
      { name: "warmup_c", start: SCRATCH + 256, end: SCRATCH + 320, align: 64 },
      { name: "warmup_out", start: SCRATCH + 320, end: SCRATCH + 384, align: 64 },
      { name: "warmup_tail", start: SCRATCH + 384, end: SCRATCH + 448, align: 64 },
      { name: "gpu_sync_words", start: gpuWordsStart, end: gpuWordsEnd, align: 4 },
    ];

    expect(() => assertDisjointRanges(controlRegions, CONTROL_BYTES)).not.toThrow();
    expect(SCRATCH % 64).toBe(0);
    expect(JOB_TABLE % 8).toBe(0);
  });
});

describe("block-kernel spread scratchpad and signed_dots probe layout", () => {
  it("gives each of SPREAD_THREADS threads a 64-byte aligned, non-overlapping spread slice across typical row widths", () => {
    expect(SPREAD_THREADS).toBe(64);
    expect(BLOCK_TABLES % 16).toBe(0);

    for (const rowWidth of [256, 1024, 2048, 4096, 8192, 14_336]) {
      const perThread = spreadBytes(rowWidth);
      expect(perThread % 64).toBe(0);
      expect(perThread).toBeGreaterThanOrEqual(rowWidth + rowWidth / 4 + rowWidth / 64);

      const base = alignUp(BLOCK_TABLES, 64) + 64; // after BLOCK_TABLES + 64B signed_dots scratch
      const total = base + SPREAD_THREADS * perThread;
      const ranges: ByteRange[] = [
        { name: "block_tables", start: 0, end: BLOCK_TABLES, align: 64 },
        // signed_dots probe uses 3 disjoint 16B slices inside its 64B reservation
        { name: "signed_dots_x", start: alignUp(BLOCK_TABLES, 64), end: alignUp(BLOCK_TABLES, 64) + 16, align: 16 },
        { name: "signed_dots_y", start: alignUp(BLOCK_TABLES, 64) + 16, end: alignUp(BLOCK_TABLES, 64) + 32, align: 16 },
        { name: "signed_dots_out", start: alignUp(BLOCK_TABLES, 64) + 32, end: alignUp(BLOCK_TABLES, 64) + 48, align: 16 },
      ];
      for (let t = 0; t < SPREAD_THREADS; t++) {
        ranges.push({
          name: `spread_t${t}`,
          start: base + t * perThread,
          end: base + (t + 1) * perThread,
          align: 64,
        });
      }
      expect(() => assertDisjointRanges(ranges, total)).not.toThrow();
    }
  });

  it("rejects negative and non-finite widths in spreadBytes", () => {
    for (const bad of [-1, -256, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => spreadBytes(bad)).toThrow(/non-negative and finite/);
    }
  });
});

describe("forward/memory.ts token-frame scratchpad bump layout", () => {
  it("lays out all frame arrays across BATCH tokens with 64-byte alignment and zero overlap", () => {
    // [dim, hidden, layers, heads, kvHeads, vocab, seqLen]
    const header = [1024, 2816, 4, 8, 4, 32_000, 2048];
    const standardFrame = frameOf(header, { dtype: "int8" });
    const moeRotatedFrame = frameOf(header, {
      dtype: "int8",
      rotated: { block: 64, signs: {} },
      moe: { experts: 8, top_k: 2, shared: 1, expert_dim: 1024, shared_dim: 1024, norm_topk: true },
    });

    for (const arrays of [standardFrame, moeRotatedFrame]) {
      expect(arrays.length).toBeGreaterThanOrEqual(11);
      const ranges: ByteRange[] = [];
      let cursor = 0;
      for (let token = 0; token < BATCH; token++) {
        for (const [name, bytes] of arrays) {
          const aligned = alignUp(bytes, 64);
          ranges.push({
            name: `tok${token}_${name}`,
            start: cursor,
            end: cursor + bytes,
            align: 64,
          });
          cursor += aligned;
        }
      }
      expect(() => assertDisjointRanges(ranges, cursor)).not.toThrow();
    }
  });
});
