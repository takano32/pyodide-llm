import { Worker } from "node:worker_threads";
import { describe, expect, it } from "vitest";
import { controlArea } from "../../src/runtime/forward/control.ts";
import { ACTIVE, CONTROL_BYTES, FINISHED, GPU_BEAT, GPU_DONE } from "../../src/runtime/jobs.ts";

function makeSharedMemory(): WebAssembly.Memory {
  return new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
}

function makeUnsharedMemory(): WebAssembly.Memory {
  return new WebAssembly.Memory({ initial: 1, maximum: 1 });
}

describe("T1709 forward/control.ts hardening and contract tests", () => {
  it("returns null ctl for unshared memory and rejects waitUntil cleanly", () => {
    const area = controlArea({ memory: makeUnsharedMemory(), sharedMemory: false, stalledMs: 50 });
    expect(area.ctl).toBeNull();
    expect(() => area.reset()).not.toThrow();
    expect(() => area.waitUntil(FINISHED, (seen) => seen >= 1)).toThrow("control buffer not initialized");
  });

  it("zeroes stale control words on creation and on explicit reset()", () => {
    const memory = makeSharedMemory();
    const dirty = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
    dirty.fill(42);
    dirty[ACTIVE] = 7;

    const area = controlArea({ memory, sharedMemory: true, stalledMs: 50 });
    expect(area.ctl).not.toBeNull();
    expect(area.ctl?.length).toBe(CONTROL_BYTES / 4);
    expect(Array.from(area.ctl ?? [])).toEqual(new Array(CONTROL_BYTES / 4).fill(0));

    if (area.ctl) {
      Atomics.store(area.ctl, FINISHED, 9);
      Atomics.store(area.ctl, GPU_BEAT, 3);
    }
    area.reset();
    expect(Array.from(area.ctl ?? [])).toEqual(new Array(CONTROL_BYTES / 4).fill(0));
  });

  it("returns immediately when done(seen) is already satisfied", () => {
    const memory = makeSharedMemory();
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 50 });
    if (area.ctl) Atomics.store(area.ctl, FINISHED, 5);
    expect(area.waitUntil(FINISHED, (seen) => seen >= 5)).toBe(true);
  });

  it("rejects invalid stalledMs values (0, negative, NaN, Infinity)", () => {
    const memory = makeSharedMemory();
    for (const bad of [0, -1, -100, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => controlArea({ memory, sharedMemory: true, stalledMs: bad })).toThrow(
        "stalledMs must be a positive finite number",
      );
    }
  });

  it("rejects out-of-range or non-integer index and alive word indices", () => {
    const memory = makeSharedMemory();
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 50 });
    const wordCount = CONTROL_BYTES / 4;

    for (const badIndex of [-1, wordCount, wordCount + 5, 1.5, Number.NaN]) {
      expect(() => area.waitUntil(badIndex, () => true)).toThrow("control word index out of range");
      expect(() => area.waitUntil(0, () => true, badIndex)).toThrow("control alive index out of range");
    }
  });

  it("times out and returns false when a waited word stalls with no progress", () => {
    const memory = makeSharedMemory();
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 25 });
    const started = performance.now();
    const ok = area.waitUntil(FINISHED, (seen) => seen >= 1);
    const elapsed = performance.now() - started;

    expect(ok).toBe(false);
    expect(elapsed).toBeGreaterThanOrEqual(20);
  });

  it("wakes and returns true when another thread notifies the waited word", async () => {
    const memory = makeSharedMemory();
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 500 });

    const worker = new Worker(
      `
      const { workerData } = require("node:worker_threads");
      const ctl = new Int32Array(workerData.memory.buffer, 0, workerData.words);
      setTimeout(() => {
        Atomics.store(ctl, workerData.index, 1);
        Atomics.notify(ctl, workerData.index, 1);
      }, 15);
      `,
      { eval: true, workerData: { memory, words: CONTROL_BYTES / 4, index: FINISHED } },
    );

    try {
      const ok = area.waitUntil(FINISHED, (seen) => seen >= 1);
      expect(ok).toBe(true);
    } finally {
      await worker.terminate();
    }
  });

  it("treats alive heartbeat increments as progress until done word is set", async () => {
    const memory = makeSharedMemory();
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 250 });

    const worker = new Worker(
      `
      const { workerData } = require("node:worker_threads");
      const ctl = new Int32Array(workerData.memory.buffer, 0, workerData.words);
      let beats = 0;
      const timer = setInterval(() => {
        beats += 1;
        Atomics.store(ctl, workerData.alive, beats);
        Atomics.notify(ctl, workerData.done, 1);
        if (beats >= 4) {
          clearInterval(timer);
          Atomics.store(ctl, workerData.done, 1);
          Atomics.notify(ctl, workerData.done, 1);
        }
      }, 20);
      `,
      { eval: true, workerData: { memory, words: CONTROL_BYTES / 4, done: GPU_DONE, alive: GPU_BEAT } },
    );

    try {
      const ok = area.waitUntil(GPU_DONE, (seen) => seen === 1, GPU_BEAT);
      expect(ok).toBe(true);
    } finally {
      await worker.terminate();
    }
  });

  it("propagates exceptions thrown by the done predicate without corrupting ctl", () => {
    const memory = makeSharedMemory();
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 50 });
    if (area.ctl) Atomics.store(area.ctl, FINISHED, 3);
    expect(() =>
      area.waitUntil(FINISHED, () => {
        throw new Error("predicate failure");
      }),
    ).toThrow("predicate failure");
    expect(area.ctl ? Atomics.load(area.ctl, FINISHED) : -1).toBe(3);
  });
});
