import { describe, expect, it } from "vitest";
import { READER_CTL, runReaderLoop } from "../../src/runtime/benchmark/reader.ts";
import { runWaiterRoundTrips } from "../../src/runtime/benchmark/waiter.ts";

describe("T1455 benchmark reader.ts timeout & progress handling", () => {
  it("reads assigned chunks, reports progress, increments DONE, and stops cleanly", () => {
    const sab = new SharedArrayBuffer(24);
    const ctl = new Int32Array(sab);
    const { GO, DONE, COUNT, TOTAL, STOP, NEXT } = READER_CTL;

    let readyCalled = false;
    const reads: Array<[number, number, number]> = [];
    const progress: Array<[number, number]> = [];
    let step = 0;

    const result = runReaderLoop(
      ctl,
      (at, bytes, passes) => {
        reads.push([at, bytes, passes]);
        return 0;
      },
      {
        base: 1024,
        chunk: 256,
        chunks: 2,
        share: 1,
        onReady: () => {
          readyCalled = true;
        },
        onProgress: (done, total) => {
          progress.push([done, total]);
        },
        wait: (arr) => {
          step += 1;
          if (step === 1) {
            Atomics.store(arr, COUNT, 2);
            Atomics.store(arr, TOTAL, 3);
            Atomics.store(arr, NEXT, 0);
            Atomics.store(arr, DONE, 0);
            Atomics.store(arr, GO, 1);
            return "ok";
          }
          // Second round: share >= count -> skipped without reading
          if (step === 2) {
            Atomics.store(arr, COUNT, 1);
            Atomics.store(arr, TOTAL, 2);
            Atomics.store(arr, NEXT, 0);
            Atomics.store(arr, GO, 2);
            return "ok";
          }
          Atomics.store(arr, STOP, 1);
          Atomics.store(arr, GO, 3);
          return "ok";
        },
      },
    );

    expect(readyCalled).toBe(true);
    expect(result).toEqual({ rounds: 1, chunksRead: 3, timedOut: false });
    expect(reads).toEqual([
      [1024, 256, 1],
      [1280, 256, 1],
      [1024, 256, 1],
    ]);
    expect(progress).toEqual([
      [1, 3],
      [2, 3],
      [3, 3],
    ]);
    expect(Atomics.load(ctl, DONE)).toBe(1);
  });

  it("exits with timedOut=true when Atomics.wait times out without STOP", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    const result = runReaderLoop(ctl, () => 0, {
      base: 0,
      chunk: 64,
      chunks: 4,
      share: 1,
      timeoutMs: 5,
      wait: () => "timed-out",
    });
    expect(result).toEqual({ rounds: 0, chunksRead: 0, timedOut: true });
  });

  it("guards against non-positive chunk or chunks without hanging", () => {
    const ctl = new Int32Array(new SharedArrayBuffer(24));
    expect(runReaderLoop(ctl, () => 0, { base: 0, chunk: 0, chunks: 4, share: 1 })).toEqual({
      rounds: 0,
      chunksRead: 0,
      timedOut: false,
    });
    expect(runReaderLoop(ctl, () => 0, { base: 0, chunk: 64, chunks: 0, share: 1 })).toEqual({
      rounds: 0,
      chunksRead: 0,
      timedOut: false,
    });
  });
});

describe("T1455 benchmark waiter.ts timeout & progress handling", () => {
  it("completes N round trips, reports progress, and computes microseconds per round", () => {
    const words = new Int32Array(new SharedArrayBuffer(8));
    let clock = 100;
    const progress: Array<[number, number]> = [];

    const result = runWaiterRoundTrips(words, 4, {
      now: () => clock,
      onProgress: (completed, total) => progress.push([completed, total]),
      wait: (arr, idx) => {
        // Simulate GPU worker answering each request counter
        const req = Atomics.load(arr, 0);
        clock += 0.25; // 250 µs per round
        Atomics.store(arr, idx, req);
        return "ok";
      },
    });

    expect(result.timedOut).toBeUndefined();
    expect(result.completedRounds).toBe(4);
    expect(result.microseconds).toBeCloseTo(250, 5);
    expect(progress).toEqual([
      [1, 4],
      [2, 4],
      [3, 4],
      [4, 4],
    ]);
  });

  it("stops cleanly on wait timeout and reports completed rounds", () => {
    const words = new Int32Array(new SharedArrayBuffer(8));
    let clock = 0;

    const result = runWaiterRoundTrips(words, 5, {
      timeoutMs: 10,
      now: () => clock,
      wait: (arr, idx) => {
        const req = Atomics.load(arr, 0);
        if (req <= 2) {
          clock += 0.5;
          Atomics.store(arr, idx, req);
          return "ok";
        }
        clock += 10;
        return "timed-out";
      },
    });

    expect(result.timedOut).toBe(true);
    expect(result.completedRounds).toBe(2);
    expect(result.microseconds).toBeCloseTo(5500, 5);
  });

  it("returns zero microseconds for non-positive rounds without dividing by zero", () => {
    const words = new Int32Array(new SharedArrayBuffer(8));
    expect(runWaiterRoundTrips(words, 0)).toEqual({ microseconds: 0, completedRounds: 0 });
    expect(runWaiterRoundTrips(words, -3)).toEqual({ microseconds: 0, completedRounds: 0 });
    expect(runWaiterRoundTrips(words, Number.NaN)).toEqual({ microseconds: 0, completedRounds: 0 });
  });
});
