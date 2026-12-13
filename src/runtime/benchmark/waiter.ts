// The GPU section of /benchmark/ (T134; T94's stage 0; T1455): the model's worker as a GPU forward pass would have it:
// it cannot return to its event loop while Python calls forward(), so it hands the token to the GPU's worker and blocks
// in Atomics.wait until the answer is there. Here the answer is nothing but a counter: this measures the round trip alone.
// words[0]: the requests, words[1]: the answers.
// (T368.7: what it is told and what it answers: contracts/benchmark.ts)
import type { ToWaiter, Waited } from "../contracts/benchmark.ts";

export type WaiterWaitFn = (typedArray: Int32Array, index: number, value: number, timeout?: number) => "ok" | "not-equal" | "timed-out";
export type WaiterOptions = {
  timeoutMs?: number;
  now?: () => number;
  wait?: WaiterWaitFn;
  onProgress?: (completed: number, total: number) => void;
};

/** T1455: Pure, testable bridge round-trip loop with timeout guard and progress reporting. */
export function runWaiterRoundTrips(words: Int32Array, rounds: number, options: WaiterOptions = {}): Waited {
  if (words.length < 2) {
    throw new Error("waiter requires at least 2 Int32 slots (8 bytes)");
  }
  const total = Number.isFinite(rounds) ? Math.floor(rounds) : 0;
  if (total <= 0) {
    return { microseconds: 0, completedRounds: 0 };
  }
  const now = options.now ?? (() => performance.now());
  const waitFn: WaiterWaitFn = options.wait ?? ((arr, idx, val, ms) => Atomics.wait(arr, idx, val, ms));
  const { timeoutMs, onProgress } = options;
  const safeTimeout = timeoutMs === undefined ? undefined : Number.isFinite(timeoutMs) ? Math.max(0, timeoutMs) : 0;
  const began = now();
  for (let i = 1; i <= total; i++) {
    Atomics.store(words, 0, i);
    Atomics.notify(words, 0);
    for (let seen = Atomics.load(words, 1); seen !== i; seen = Atomics.load(words, 1)) {
      const status = waitFn(words, 1, seen, safeTimeout);
      if (status === "timed-out") {
        const completed = i - 1;
        const elapsedMs = Math.max(0, now() - began);
        return {
          microseconds: completed > 0 ? (elapsedMs * 1000) / completed : 0,
          timedOut: true,
          completedRounds: completed,
        };
      }
    }
    onProgress?.(i, total);
  }
  return { microseconds: (Math.max(0, now() - began) * 1000) / total, completedRounds: total };
}

if (typeof self !== "undefined") {
  self.onmessage = ({ data: { memory, rounds, timeoutMs } }: MessageEvent<ToWaiter>) => {
    const result = runWaiterRoundTrips(new Int32Array(memory), rounds, { timeoutMs });
    postMessage(result satisfies Waited);
  };
}
