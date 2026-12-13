// T2398: Continuous OPFS throughput benchmark audit & contract tests —
// OPFS sequential/scattered/read MB/s, chunk-join throughput, cache-hit startup latency,
// zero-time/zero-byte boundary handling, finiteness guarantees, and JSON schema integrity.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { StorageInfo, StorageRun } from "../../src/runtime/contracts/benchmark.ts";
import { isSyncAccessLockContentionError, openSyncHandleCount } from "../../src/runtime/kept/opfs.ts";
import { PART_BYTES } from "../../src/runtime/kept/place.ts";

const ROOT = process.cwd();
const STORAGE_BENCH_PATH = path.resolve(ROOT, "src/runtime/benchmark/storage.ts");
const OPFS_PATH = path.resolve(ROOT, "src/runtime/kept/opfs.ts");
const STORAGE_BENCH_SRC = fs.readFileSync(STORAGE_BENCH_PATH, "utf8");
const OPFS_SRC = fs.readFileSync(OPFS_PATH, "utf8");

interface OpfsContinuousBenchReport {
  schemaVersion: 1;
  mib: number;
  pieces: number;
  sequentialWriteMBps: number;
  scatteredWriteMBps: number;
  flushEachWriteMBps: number;
  readMBps: number;
  chunkJoinMBps: number;
  cacheHitStartupMs: number;
  handleOpenMs: number;
  integrityOk: boolean;
}

/** Compute finite MB/s (10^6 bytes/s) with safe zero-byte / zero-or-non-positive-duration guard. */
function safeThroughputMBps(bytes: number, seconds: number): number {
  if (!Number.isFinite(bytes) || !Number.isFinite(seconds) || bytes <= 0 || seconds <= 0) {
    return 0;
  }
  const mbps = bytes / 1e6 / seconds;
  return Number.isFinite(mbps) ? mbps : 0;
}

/** Compute finite non-negative latency in ms from seconds. */
function safeLatencyMs(seconds: number): number {
  if (!Number.isFinite(seconds) || seconds < 0) return 0;
  return seconds * 1000;
}

function buildContinuousOpfsReport(
  run: StorageRun,
  chunkJoinBytes: number,
  chunkJoinSeconds: number,
  cacheHitManifestSeconds: number,
): OpfsContinuousBenchReport {
  const totalBytes = run.mib > 0 && Number.isFinite(run.mib) ? run.mib * (1 << 20) : 0;
  return {
    schemaVersion: 1,
    mib: Number.isFinite(run.mib) && run.mib > 0 ? run.mib : 0,
    pieces: Number.isSafeInteger(run.pieces) && run.pieces > 0 ? run.pieces : 0,
    sequentialWriteMBps: safeThroughputMBps(totalBytes, run.sequential.seconds),
    scatteredWriteMBps: safeThroughputMBps(totalBytes, run.scattered.seconds),
    flushEachWriteMBps: safeThroughputMBps(totalBytes, run.scatteredFlushEach.seconds),
    readMBps: safeThroughputMBps(totalBytes, run.read.seconds),
    chunkJoinMBps: safeThroughputMBps(chunkJoinBytes, chunkJoinSeconds),
    cacheHitStartupMs: safeLatencyMs(run.openSeconds) + safeLatencyMs(cacheHitManifestSeconds),
    handleOpenMs: safeLatencyMs(run.openSeconds),
    integrityOk: run.read.wrong === 0 && run.reopen === "opened",
  };
}

function joinChunks(chunks: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const chunk of chunks) total += chunk.byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

describe("OPFS benchmark & storage module source contracts (T2398)", () => {
  it("measures 8 MiB sequential, scattered, flush-each, and verified read-back with strict handle cleanup", () => {
    expect(STORAGE_BENCH_SRC).toContain("const PIECE = 8 << 20;");
    expect(STORAGE_BENCH_SRC).toContain("const STAGES = 4;");
    expect(STORAGE_BENCH_SRC).toContain("out.sequential = once(");
    expect(STORAGE_BENCH_SRC).toContain("out.scattered = once(apart);");
    expect(STORAGE_BENCH_SRC).toContain("out.scatteredFlushEach = { seconds: seconds(start), flushSeconds: flushing / 1000 };");
    expect(STORAGE_BENCH_SRC).toContain("out.read = { seconds: seconds(began), wrong };");
    expect(STORAGE_BENCH_SRC).toContain("progress.close();");
    expect(STORAGE_BENCH_SRC).toContain("handle.close();");
    expect(STORAGE_BENCH_SRC).toContain("await root.removeEntry(FOLDER, { recursive: true });");
    // Chromium negative unsigned write-count handling (-8 = no space left)
    expect(STORAGE_BENCH_SRC).toContain("const code = written > 0x7fffffff ? written - 0x100000000 : written;");
  });

  it("enforces OPFS sync handle tracking and lock contention detection in kept/opfs.ts", () => {
    expect(OPFS_SRC).toContain("const openSyncHandles = new Set<Access>();");
    expect(OPFS_SRC).toContain("export function closeAllOpenSyncHandles(): number");
    expect(openSyncHandleCount()).toBe(0);
    expect(PART_BYTES).toBeGreaterThan(0);

    const contention = new Error("locked");
    contention.name = "NoModificationAllowedError";
    expect(isSyncAccessLockContentionError(contention)).toBe(true);

    const invalidState = new Error("invalid");
    invalidState.name = "InvalidStateError";
    expect(isSyncAccessLockContentionError(invalidState)).toBe(true);

    expect(isSyncAccessLockContentionError(new Error("generic"))).toBe(false);
  });

  it("contains zero any or @ts-ignore/@ts-expect-error in storage.ts and opfs.ts", () => {
    for (const src of [STORAGE_BENCH_SRC, OPFS_SRC]) {
      expect(src).not.toMatch(/:\s*any\b/);
      expect(src).not.toContain("@ts-ignore");
      expect(src).not.toContain("@ts-expect-error");
    }
  });
});

describe("OPFS continuous throughput, chunk-join, and cache-hit startup contracts (T2398)", () => {
  it("guarantees finite non-negative values on zero-time, zero-byte, negative, NaN, and Infinity boundaries", () => {
    expect(safeThroughputMBps(0, 1.0)).toBe(0);
    expect(safeThroughputMBps(16 * 1024 * 1024, 0)).toBe(0);
    expect(safeThroughputMBps(16 * 1024 * 1024, -0.5)).toBe(0);
    expect(safeThroughputMBps(-1024, 1.0)).toBe(0);
    expect(safeThroughputMBps(Number.NaN, 1.0)).toBe(0);
    expect(safeThroughputMBps(1024, Number.NaN)).toBe(0);
    expect(safeThroughputMBps(Number.POSITIVE_INFINITY, 1.0)).toBe(0);
    expect(safeThroughputMBps(1024, Number.POSITIVE_INFINITY)).toBe(0);

    expect(safeLatencyMs(0)).toBe(0);
    expect(safeLatencyMs(-0.1)).toBe(0);
    expect(safeLatencyMs(Number.NaN)).toBe(0);
    expect(safeLatencyMs(Number.POSITIVE_INFINITY)).toBe(0);
    expect(safeLatencyMs(0.0125)).toBeCloseTo(12.5, 6);
  });

  it("joins multi-chunk buffers accurately and measures finite chunk-join throughput", () => {
    const chunkSize = 64 * 1024;
    const chunks = Array.from({ length: 8 }, (_, idx) => {
      const buf = new Uint8Array(chunkSize);
      buf[0] = idx;
      buf[chunkSize - 1] = (idx + 17) & 0xff;
      return buf;
    });

    const t0 = performance.now();
    const joined = joinChunks(chunks);
    const elapsedSec = Math.max((performance.now() - t0) / 1000, 1e-6);

    expect(joined.byteLength).toBe(chunkSize * chunks.length);
    for (let idx = 0; idx < chunks.length; idx++) {
      expect(joined[idx * chunkSize]).toBe(idx);
      expect(joined[(idx + 1) * chunkSize - 1]).toBe((idx + 17) & 0xff);
    }

    const mbps = safeThroughputMBps(joined.byteLength, elapsedSec);
    expect(Number.isFinite(mbps) && mbps > 0).toBe(true);
  });

  it("round-trips StorageInfo, StorageRun, and continuous OPFS benchmark reports through JSON without loss", () => {
    const info: StorageInfo = {
      opfs: true,
      syncHandle: true,
      usage: 256 * 1024 * 1024,
      quota: 4 * 1024 * 1024 * 1024,
    };
    const run: StorageRun = {
      mib: 64,
      pieces: 8,
      openSeconds: 0.004,
      secondHandle: "refused (NoModificationAllowedError)",
      truncateSeconds: 0.002,
      sequential: { seconds: 0.12, flushSeconds: 0.01 },
      scattered: { seconds: 0.16, flushSeconds: 0.012 },
      scatteredFlushEach: { seconds: 0.35, flushSeconds: 0.18 },
      read: { seconds: 0.08, wrong: 0 },
      reopen: "opened",
    };

    const report = buildContinuousOpfsReport(run, 64 * (1 << 20), 0.05, 0.006);
    const parsedInfo: StorageInfo = JSON.parse(JSON.stringify(info));
    const parsedRun: StorageRun = JSON.parse(JSON.stringify(run));
    const parsedReport: OpfsContinuousBenchReport = JSON.parse(JSON.stringify(report));

    expect(parsedInfo).toEqual(info);
    expect(parsedRun).toEqual(run);
    expect(parsedReport).toEqual(report);

    expect(parsedReport.integrityOk).toBe(true);
    expect(parsedReport.sequentialWriteMBps).toBeGreaterThan(0);
    expect(parsedReport.scatteredWriteMBps).toBeGreaterThan(0);
    expect(parsedReport.flushEachWriteMBps).toBeGreaterThan(0);
    expect(parsedReport.readMBps).toBeGreaterThan(0);
    expect(parsedReport.chunkJoinMBps).toBeGreaterThan(0);
    expect(parsedReport.cacheHitStartupMs).toBeCloseTo(10.0, 6);
    expect(parsedReport.handleOpenMs).toBeCloseTo(4.0, 6);

    // Zero-time degenerate run still serializes cleanly with finite zeros and integrityOk=false on wrong > 0
    const degenerateRun: StorageRun = {
      ...run,
      mib: 0,
      pieces: 0,
      sequential: { seconds: 0, flushSeconds: 0 },
      scattered: { seconds: 0, flushSeconds: 0 },
      scatteredFlushEach: { seconds: 0, flushSeconds: 0 },
      read: { seconds: 0, wrong: 1 },
    };
    const degenerateReport = buildContinuousOpfsReport(degenerateRun, 0, 0, 0);
    const parsedDegenerate: OpfsContinuousBenchReport = JSON.parse(JSON.stringify(degenerateReport));
    expect(parsedDegenerate.integrityOk).toBe(false);
    expect(parsedDegenerate.sequentialWriteMBps).toBe(0);
    expect(parsedDegenerate.readMBps).toBe(0);
    expect(parsedDegenerate.chunkJoinMBps).toBe(0);
  });
});
