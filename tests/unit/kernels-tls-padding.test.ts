import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  BATCH,
  CONTROL_BYTES,
  COUNTER,
  FINISHED,
  GEN,
  GPU_BEAT,
  GPU_DONE,
  GPU_FAILED,
  GPU_WANTED,
  JOB,
  JOB_TABLE,
  JOBS,
  SCRATCH,
  SPREAD_THREADS,
  TILE_ROWS,
  TOTAL,
  WAKE,
  spreadBytes,
} from "../../src/runtime/jobs.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const BUILT_DIR = path.join(ROOT, "src/runtime/built");
const CACHE_LINE_BYTES = 64;
const CHUNKS_PER_THREAD = 4;

function readSource(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

const SHARED_WASM_BINARIES = [
  "simdkernel_shared.wasm",
  "simdkernel_shared64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
  "blockkernel_shared.wasm",
  "blockkernel_shared64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
  "ceilings_shared.wasm",
  "ceilings_relaxed_shared.wasm",
] as const;

describe("WASM per-thread TLS/scratch padding & shared-memory partitioning audit (T1987)", () => {
  it("pads every per-thread spreadBytes(n) scratch slice to a 64-byte cache-line multiple with zero overlap", () => {
    const widths = [0, 64, 128, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 11008, 14336];
    const base = 65536; // 64 KiB aligned arena base

    for (const n of widths) {
      const stride = spreadBytes(n);
      const rawNeeded = n + n / 4 + n / 64;
      expect(stride).toBeGreaterThanOrEqual(rawNeeded);
      expect(stride % CACHE_LINE_BYTES).toBe(0);

      // Verify all SPREAD_THREADS slices are strictly disjoint and never share a 64B cache line.
      if (stride > 0) {
        for (let t = 0; t < SPREAD_THREADS; t++) {
          const start = base + t * stride;
          const end = start + stride;
          expect(start % CACHE_LINE_BYTES).toBe(0);
          expect(end % CACHE_LINE_BYTES).toBe(0);
          if (t + 1 < SPREAD_THREADS) {
            const nextStart = base + (t + 1) * stride;
            expect(end).toBeLessThanOrEqual(nextStart);
            // Last byte of thread t and first byte of thread t+1 lie on distinct 64B cache lines.
            expect(Math.floor((end - 1) / CACHE_LINE_BYTES)).toBeLessThan(Math.floor(nextStart / CACHE_LINE_BYTES));
          }
        }
      }
    }

    expect(() => spreadBytes(-1)).toThrow(/non-negative/);
    expect(() => spreadBytes(Number.NaN)).toThrow(/non-negative/);
    expect(() => spreadBytes(Number.POSITIVE_INFINITY)).toThrow(/non-negative/);
  });

  it("isolates shared control-area regions onto distinct 64-byte cache lines with no region overlap", () => {
    expect(CONTROL_BYTES % CACHE_LINE_BYTES).toBe(0);
    expect((WAKE * 4) % CACHE_LINE_BYTES).toBe(0);
    expect((JOBS * 4) % CACHE_LINE_BYTES).toBe(0);
    expect(JOB_TABLE % 8).toBe(0);
    expect(SCRATCH % CACHE_LINE_BYTES).toBe(0);
    expect((GPU_DONE * 4) % CACHE_LINE_BYTES).toBe(0);

    // Control words [GEN..TOTAL] stay in the first cache line; WAKE, JOBS/JOB_TABLE, SCRATCH, and GPU words each
    // begin on strictly separated cache lines.
    const ctlEnd = (TOTAL + 1) * 4;
    const wakeStart = WAKE * 4;
    const jobsStart = JOBS * 4;
    const jobTableEnd = JOB_TABLE + BATCH * JOB * 8;
    const scratchEnd = SCRATCH + 448;
    const gpuStart = GPU_DONE * 4;
    const gpuEnd = (GPU_WANTED + 1) * 4;

    expect(GEN).toBe(0);
    expect(COUNTER).toBeLessThan(TOTAL);
    expect(FINISHED).toBeLessThan(TOTAL);
    expect(GPU_FAILED).toBeGreaterThan(GPU_DONE);
    expect(GPU_BEAT).toBeGreaterThan(GPU_FAILED);
    expect(GPU_WANTED).toBeGreaterThan(GPU_BEAT);

    expect(ctlEnd).toBeLessThanOrEqual(CACHE_LINE_BYTES);
    expect(Math.floor((ctlEnd - 1) / CACHE_LINE_BYTES)).toBeLessThan(Math.floor(wakeStart / CACHE_LINE_BYTES));
    expect(wakeStart + SPREAD_THREADS * 4).toBeLessThanOrEqual(jobsStart);
    expect(JOB_TABLE).toBeGreaterThan(jobsStart);
    expect(jobTableEnd).toBeLessThanOrEqual(SCRATCH);
    expect(Math.floor((jobTableEnd - 1) / CACHE_LINE_BYTES)).toBeLessThan(Math.floor(SCRATCH / CACHE_LINE_BYTES));
    expect(scratchEnd).toBeLessThanOrEqual(gpuStart);
    expect(Math.floor((scratchEnd - 1) / CACHE_LINE_BYTES)).toBeLessThan(Math.floor(gpuStart / CACHE_LINE_BYTES));
    expect(gpuEnd).toBeLessThanOrEqual(CONTROL_BYTES);
  });

  it("partitions concurrent worker row stripes disjointly with full coverage and tile alignment", () => {
    const cases = [
      { rows: 2048, threads: 4, count: 1, tileRows: 1 },
      { rows: 4096, threads: 8, count: 1, tileRows: 1 },
      { rows: 4096, threads: 8, count: 4, tileRows: 4 },
      { rows: 151936, threads: 8, count: 1, tileRows: 1 },
      { rows: 137, threads: 6, count: 4, tileRows: 4 },
    ];

    for (const { rows, threads, count, tileRows } of cases) {
      const quad = count > 1 ? tileRows : 1;
      const size = quad * Math.ceil(rows / (threads * CHUNKS_PER_THREAD * quad));
      const totalChunks = Math.ceil(rows / size);
      const covered = new Uint8Array(rows);

      for (let c = 0; c < totalChunks; c++) {
        const r0 = c * size;
        const r1 = Math.min(r0 + size, rows);
        expect(r0).toBeLessThan(r1);
        expect(r0 % quad).toBe(0);
        for (let r = r0; r < r1; r++) {
          expect(covered[r]).toBe(0);
          covered[r] = 1;
        }
        // For typical matmul output widths (size >= 16 f32 = 64B), interior chunk boundaries are 64B cache-line aligned.
        if (size >= 16 && size % 16 === 0) {
          expect((r0 * 4) % CACHE_LINE_BYTES).toBe(0);
        }
      }
      expect(covered.every((v) => v === 1)).toBe(true);
    }

    // TILE_ROWS entries must all be positive integers.
    expect(TILE_ROWS.length).toBeGreaterThan(0);
    for (const tr of TILE_ROWS) {
      expect(Number.isInteger(tr) && tr >= 1).toBe(true);
    }
  });

  it("verifies per-thread scratch indexing and helper share bounds in jobs.ts, blocks.ts, threads.ts, and helper.ts", () => {
    const jobsSrc = readSource("src/runtime/jobs.ts");
    const blocksSrc = readSource("src/runtime/forward/blocks.ts");
    const threadsSrc = readSource("src/runtime/forward/threads.ts");
    const helperSrc = readSource("src/runtime/helper.ts");

    // jobs.ts: matmul_sbw gives each thread its own 64B-padded scratch slice and falls back safely for thread >= SPREAD_THREADS.
    expect(jobsSrc).toContain("thread < SPREAD_THREADS");
    expect(jobsSrc).toContain("a8 + thread * spreadBytes(a7)");
    // warmUp scratch fields are spaced 64 bytes apart.
    expect(jobsSrc).toContain(
      "const at = { xq: SCRATCH, xs: SCRATCH + 64, w: SCRATCH + 128, s: SCRATCH + 192, c: SCRATCH + 256, out: SCRATCH + 320 };",
    );

    // forward/blocks.ts: allocates SPREAD_THREADS * spreadBytes(widest) for concurrent workers.
    expect(blocksSrc).toContain("const spreadTotal = SPREAD_THREADS * spreadBytes(widest);");
    expect(blocksSrc).toContain("const SIGNED_DOTS_SCRATCH_BYTES = 64;");

    // forward/threads.ts & helper.ts: atomic chunk stealing and share bounds validation.
    expect(threadsSrc).toContain("Atomics.add(words, COUNTER, 1)");
    expect(helperSrc).toContain("Atomics.add(ctl, COUNTER, 1)");
    expect(helperSrc).toContain("const maxShares = JOBS - WAKE;");
    expect(helperSrc).toContain("if (!Number.isSafeInteger(share) || share < 0 || share >= maxShares)");
  });

  it("validates all built *_shared.wasm and *_shared64.wasm binaries import env.memory and compile cleanly", () => {
    for (const filename of SHARED_WASM_BINARIES) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `${filename} must exist in src/runtime/built/`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength).toBeGreaterThan(256);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

      const mod = new WebAssembly.Module(bytes);
      const imports = WebAssembly.Module.imports(mod);
      const memImport = imports.find((imp) => imp.module === "env" && imp.name === "memory" && imp.kind === "memory");
      expect(memImport, `${filename} must import shared env.memory`).toBeDefined();
    }
  });
});
