// T2386: Audit & regression contract tests for src/runtime/benchmark/reader.ts —
// control-word contract alignment with sections-ceilings.ts, measurement accuracy & work-stealing,
// timeout/stop race resilience, boundary error handling, mobile low-memory bounds, and JSON schema integrity.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { READER_CTL, type ReaderLoopResult, runReaderLoop } from "../../src/runtime/benchmark/reader.ts";

const ROOT = process.cwd();
const READER_PATH = path.resolve(ROOT, "src/runtime/benchmark/reader.ts");
const SECTIONS_CEILINGS_PATH = path.resolve(ROOT, "src/runtime/benchmark/sections-ceilings.ts");
const READER_SOURCE = fs.readFileSync(READER_PATH, "utf8");
const SECTIONS_CEILINGS_SOURCE = fs.readFileSync(SECTIONS_CEILINGS_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/reader.ts strict TypeScript & contract alignment (T2386)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, non-null assertions, or non-ambient Error subclasses", () => {
    const clean = stripComments(READER_SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(READER_SOURCE).not.toContain("@ts-ignore");
    expect(READER_SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toContain("RangeError");
    expect(clean).not.toContain("TypeError");
  });

  it("matches READER_CTL indices with sections-ceilings.ts and preserves spin-free Atomics.wait + T109 handler cleanup", () => {
    expect(READER_CTL).toEqual({ GO: 0, DONE: 1, COUNT: 2, TOTAL: 3, STOP: 4, NEXT: 5 });
    const values = Object.values(READER_CTL);
    expect(new Set(values).size).toBe(6);
    expect(SECTIONS_CEILINGS_SOURCE).toContain("const GO = 0, DONE = 1, COUNT = 2, TOTAL = 3, STOP = 4, NEXT = 5");
    expect(READER_SOURCE).toContain("Atomics.wait(arr, idx, val, ms)");
    expect(READER_SOURCE).toContain("self.onmessage = null;");
  });
});

describe("measurement accuracy, lost-wakeup safety, and work-stealing (T2386)", () => {
  it("handles not-equal wakeups without dropping rounds and tracks multi-round work-stealing accurately", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const { GO, DONE, COUNT, TOTAL, STOP, NEXT } = READER_CTL;
    const reads: Array<[number, number, number]> = [];
    const seenValues: number[] = [];
    let step = 0;

    // Pre-bump GO before the loop starts to simulate a wakeup that arrived before Atomics.wait
    Atomics.store(ctl, GO, 0);

    const result = runReaderLoop(
      ctl,
      (at, bytes, passes) => {
        reads.push([at, bytes, passes]);
        return 0;
      },
      {
        base: 4096,
        chunk: 512,
        chunks: 3,
        share: 1,
        wait: (arr, idx, expected) => {
          expect(idx).toBe(GO);
          seenValues.push(expected);
          step += 1;
          if (step === 1) {
            // Simulate GO already advanced -> Atomics.wait returns "not-equal", and peer thread already claimed k=0
            Atomics.store(arr, COUNT, 3);
            Atomics.store(arr, TOTAL, 4);
            Atomics.store(arr, NEXT, 1);
            Atomics.store(arr, DONE, 0);
            Atomics.store(arr, GO, 1);
            return "not-equal";
          }
          if (step === 2) {
            // Second round: zero-work round (total = 0) must still complete and increment DONE
            Atomics.store(arr, COUNT, 2);
            Atomics.store(arr, TOTAL, 0);
            Atomics.store(arr, NEXT, 0);
            Atomics.store(arr, DONE, 0);
            Atomics.store(arr, GO, 2);
            return "ok";
          }
          Atomics.store(arr, STOP, 1);
          Atomics.store(arr, GO, 3);
          return "ok";
        },
      },
    );

    expect(seenValues).toEqual([0, 1, 2]);
    expect(result).toEqual({ rounds: 2, chunksRead: 3, timedOut: false });
    // k = 1, 2, 3 with chunks = 3 -> offsets base + 1*512, base + 2*512, base + 0*512
    expect(reads).toEqual([
      [4096 + 512, 512, 1],
      [4096 + 1024, 512, 1],
      [4096, 512, 1],
    ]);
    // Round 2 had count=2, so this single reader incremented DONE from 0 -> 1
    expect(Atomics.load(ctl, DONE)).toBe(1);
  });

  it("does not read or increment DONE when share >= count", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const { GO, DONE, COUNT, TOTAL, STOP, NEXT } = READER_CTL;
    let readCalls = 0;
    let step = 0;

    const result = runReaderLoop(
      ctl,
      () => {
        readCalls += 1;
        return 0;
      },
      {
        base: 0,
        chunk: 128,
        chunks: 2,
        share: 2,
        wait: (arr) => {
          step += 1;
          if (step === 1) {
            Atomics.store(arr, COUNT, 2);
            Atomics.store(arr, TOTAL, 4);
            Atomics.store(arr, NEXT, 0);
            Atomics.store(arr, DONE, 0);
            Atomics.store(arr, GO, 1);
            return "ok";
          }
          Atomics.store(arr, STOP, 1);
          Atomics.store(arr, GO, 2);
          return "ok";
        },
      },
    );

    expect(readCalls).toBe(0);
    expect(result).toEqual({ rounds: 0, chunksRead: 0, timedOut: false });
    expect(Atomics.load(ctl, DONE)).toBe(0);
  });
});

describe("timeout resilience and stop-race handling (T2386)", () => {
  it("propagates timeoutMs to waitFn and preserves completed round counts when a later wait times out", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const { GO, DONE, COUNT, TOTAL, NEXT } = READER_CTL;
    const timeouts: Array<number | undefined> = [];
    let step = 0;

    const result = runReaderLoop(ctl, () => 0, {
      base: 0,
      chunk: 256,
      chunks: 2,
      share: 1,
      timeoutMs: 25,
      wait: (arr, _idx, _val, ms) => {
        timeouts.push(ms);
        step += 1;
        if (step === 1) {
          Atomics.store(arr, COUNT, 2);
          Atomics.store(arr, TOTAL, 2);
          Atomics.store(arr, NEXT, 0);
          Atomics.store(arr, DONE, 0);
          Atomics.store(arr, GO, 1);
          return "ok";
        }
        return "timed-out";
      },
    });

    expect(timeouts).toEqual([25, 25]);
    expect(result).toEqual({ rounds: 1, chunksRead: 2, timedOut: true });
  });

  it("treats a timeout concurrent with STOP=1 as a clean stop (timedOut=false)", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const result = runReaderLoop(ctl, () => 0, {
      base: 0,
      chunk: 256,
      chunks: 2,
      share: 1,
      timeoutMs: 10,
      wait: (arr) => {
        Atomics.store(arr, READER_CTL.STOP, 1);
        return "timed-out";
      },
    });

    expect(result).toEqual({ rounds: 0, chunksRead: 0, timedOut: false });
  });
});

describe("boundary validation, mobile low-memory bounds, and JSON schema integrity (T2386)", () => {
  it("throws Error when control buffer has fewer than 6 Int32 words", () => {
    const tiny = new Int32Array(new SharedArrayBuffer(20)); // 5 words
    expect(() => runReaderLoop(tiny, () => 0, { base: 0, chunk: 64, chunks: 2, share: 1 })).toThrow(
      /at least 6 Int32 words/,
    );
  });

  it("exits immediately without calling read on negative, zero, NaN, or Infinity geometry", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const invalidConfigs = [
      { base: -1, chunk: 64, chunks: 2 },
      { base: Number.NaN, chunk: 64, chunks: 2 },
      { base: Number.POSITIVE_INFINITY, chunk: 64, chunks: 2 },
      { base: 0, chunk: 0, chunks: 2 },
      { base: 0, chunk: -64, chunks: 2 },
      { base: 0, chunk: Number.NaN, chunks: 2 },
      { base: 0, chunk: Number.POSITIVE_INFINITY, chunks: 2 },
      { base: 0, chunk: 64, chunks: 0 },
      { base: 0, chunk: 64, chunks: -4 },
      { base: 0, chunk: 64, chunks: Number.NaN },
      { base: 0, chunk: 64, chunks: Number.POSITIVE_INFINITY },
    ];

    for (const cfg of invalidConfigs) {
      let ready = false;
      let reads = 0;
      const res = runReaderLoop(
        ctl,
        () => {
          reads += 1;
          return 0;
        },
        {
          ...cfg,
          share: 1,
          onReady: () => {
            ready = true;
          },
          wait: () => {
            throw new Error("wait must not be called for invalid geometry");
          },
        },
      );
      expect(ready).toBe(true);
      expect(reads).toBe(0);
      expect(res).toEqual({ rounds: 0, chunksRead: 0, timedOut: false });
    }
  });

  it("stays strictly within mobile-sized 64 MiB weight window with a 24-byte control buffer and round-trips JSON schema", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const { GO, DONE, COUNT, TOTAL, STOP, NEXT } = READER_CTL;
    const base = 1 << 16; // 64 KiB header offset
    const chunk = 1 << 20; // 1 MiB chunk (matches sections-ceilings.ts CHUNK)
    const chunks = 64; // 64 MiB mobile working set
    const total = chunks * 2; // 2 passes
    let minOffset = Number.POSITIVE_INFINITY;
    let maxEnd = 0;
    let step = 0;

    const result: ReaderLoopResult = runReaderLoop(
      ctl,
      (at, bytes, passes) => {
        expect(bytes).toBe(chunk);
        expect(passes).toBe(1);
        if (at < minOffset) minOffset = at;
        if (at + bytes > maxEnd) maxEnd = at + bytes;
        return 0;
      },
      {
        base,
        chunk,
        chunks,
        share: 1,
        wait: (arr) => {
          step += 1;
          if (step === 1) {
            Atomics.store(arr, COUNT, 2);
            Atomics.store(arr, TOTAL, total);
            Atomics.store(arr, NEXT, 0);
            Atomics.store(arr, DONE, 0);
            Atomics.store(arr, GO, 1);
            return "ok";
          }
          Atomics.store(arr, STOP, 1);
          Atomics.store(arr, GO, 2);
          return "ok";
        },
      },
    );

    expect(minOffset).toBe(base);
    expect(maxEnd).toBe(base + chunks * chunk);
    expect(result).toEqual({ rounds: 1, chunksRead: 128, timedOut: false });

    // JSON schema round-trip integrity
    const roundTripped: ReaderLoopResult = JSON.parse(JSON.stringify(result));
    expect(roundTripped).toEqual(result);
    expect(Number.isInteger(roundTripped.rounds) && roundTripped.rounds >= 0).toBe(true);
    expect(Number.isInteger(roundTripped.chunksRead) && roundTripped.chunksRead >= 0).toBe(true);
    expect(typeof roundTripped.timedOut).toBe("boolean");
  });
});
