// forward/control.ts (T378.2, T1709): the control area of one engine: the words at the start of a shared memory (jobs.ts has
// their layout) through which this thread and the others meet: the software threads (threads.ts, helper.ts) and the
// GPU's worker (gpuside.ts, gpu.ts). It belongs to neither of them: createForward() makes it and hands it to both.
// A module of src/runtime/forward.ts; it reads jobs.ts by a static import.

import { CONTROL_BYTES } from "../jobs.ts";

const CONTROL_WORDS = CONTROL_BYTES / 4;

/** T378.2: the control area of memory, and the wait on a word of it. ctl is null on a memory that is not shared (no
 * other thread is there to meet). stalledMs: how long a wait may see no progress before it gives up (T120). */
export function controlArea({
  memory,
  sharedMemory,
  stalledMs,
}: {
  memory: WebAssembly.Memory;
  sharedMemory: boolean;
  stalledMs: number;
}) {
  if (typeof stalledMs !== "number" || !Number.isFinite(stalledMs) || stalledMs <= 0) {
    throw new Error(`stalledMs must be a positive finite number, got ${stalledMs}`);
  }
  if (sharedMemory && memory.buffer.byteLength < CONTROL_BYTES) {
    throw new Error(
      `shared memory buffer too small for control area (${memory.buffer.byteLength} < ${CONTROL_BYTES})`,
    );
  }
  // the control area of a shared memory: the helpers' words, and the GPU's (T135: with or without helpers)
  const ctl = sharedMemory ? new Int32Array(memory.buffer, 0, CONTROL_WORDS) : null;
  // the memory is kept from model to model (T96), and the control area with it: what the last engine's phases left
  // there (a helper counted in ACTIVE when it was ended, a generation) would hold this one's first phase for ever
  const reset = (): void => {
    ctl?.fill(0);
  };
  reset();
  // stopThreads() runs on this thread too, never in the middle of a phase: a wait here ends when the helpers have done
  // their part. A helper the browser itself stopped (iOS may end a worker for its memory) never counts the chunk it
  // took: T120, the wait gives up when its count has not moved for stalledMs, and says false. (A check of a flag that
  // stopThreads() raised and lowered again stood here and could never be seen, the review of T96 found.)
  // A wait that took far longer than it asked for means this thread did not run either (a frozen tab, a phone that
  // suspended the page): the helpers were stopped with it, and the time from before does not count (the review of
  // T120: a stop of 10 s gave a thread up now and then as the page came back)
  // alive (T135): the word whose change counts as progress, where it is not the one waited on (the GPU's worker counts
  // one up while it works, and answers only at the end)
  const waitUntil = (index: number, done: (seen: number) => boolean, alive = index): boolean => {
    const words = ctl;
    if (!words) throw new Error("control buffer not initialized");
    if (!Number.isInteger(index) || index < 0 || index >= words.length) {
      throw new Error(`control word index out of range: ${index}`);
    }
    if (!Number.isInteger(alive) || alive < 0 || alive >= words.length) {
      throw new Error(`control alive index out of range: ${alive}`);
    }
    if (typeof done !== "function") {
      throw new Error("waitUntil done predicate must be a function");
    }
    const tick = Math.min(1000, stalledMs);
    let moved = performance.now();
    let last = moved;
    let beat = Atomics.load(words, alive);
    for (let seen = Atomics.load(words, index); !done(seen); ) {
      Atomics.wait(words, index, seen, tick);
      const now = Atomics.load(words, index);
      const beatNow = Atomics.load(words, alive);
      const at = performance.now();
      if (at - last > 2 * tick) moved = at;
      last = at;
      if (now !== seen || beatNow !== beat) {
        seen = now;
        beat = beatNow;
        moved = at;
      } else if (at - moved > stalledMs) {
        return false;
      }
    }
    return true;
  };
  return { ctl, waitUntil, reset };
}
// (T368.4) what both of an engine's parts are handed of it
export type Control = ReturnType<typeof controlArea>;
