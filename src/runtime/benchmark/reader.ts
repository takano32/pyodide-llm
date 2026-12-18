// T163 / T1455: a reading thread of the CPU section's ceilings (sections.ts): each time the section says go, it takes chunks
// of the made-up model's weights in turn with the section (NEXT, until TOTAL) and reads each with the loop of
// kernels/ceilings.ts, on the section's shared memory, then counts itself done. It sleeps between (Atomics.wait) and
// never spins. The control words are sections.ts's; the first message is claimed before anything is awaited (T109).
export const READER_CTL = { GO: 0, DONE: 1, COUNT: 2, TOTAL: 3, STOP: 4, NEXT: 5 } as const;

export type ReaderReadFn = (at: number, bytes: number, passes: number) => number;
const isReaderReadFn = (value: unknown): value is ReaderReadFn => typeof value === "function";
export type ReaderWaitFn = (typedArray: Int32Array, index: number, value: number, timeout?: number) => "ok" | "not-equal" | "timed-out";
export type ReaderLoopOptions = {
  base: number;
  chunk: number;
  chunks: number;
  share: number;
  timeoutMs?: number;
  onReady?: () => void;
  onProgress?: (completedChunk: number, totalChunks: number) => void;
  wait?: ReaderWaitFn;
};
export type ReaderLoopResult = { rounds: number; chunksRead: number; timedOut: boolean };

/** T1455: Pure, testable reader control loop with optional wait timeout and chunk progress reporting. */
export function runReaderLoop(ctl: Int32Array, read: ReaderReadFn, options: ReaderLoopOptions): ReaderLoopResult {
  const { GO, DONE, COUNT, TOTAL, STOP, NEXT } = READER_CTL;
  if (ctl.length < 6) throw new Error("reader control buffer must hold at least 6 Int32 words");
  const { base, chunk, chunks, share, timeoutMs, onReady, onProgress } = options;
  const waitFn: ReaderWaitFn = options.wait ?? ((arr, idx, val, ms) => Atomics.wait(arr, idx, val, ms));
  let seen = Atomics.load(ctl, GO);
  let rounds = 0;
  let chunksRead = 0;
  onReady?.();
  if (!Number.isFinite(base) || base < 0 || !Number.isFinite(chunk) || !Number.isFinite(chunks) || chunk <= 0 || chunks <= 0) {
    return { rounds: 0, chunksRead: 0, timedOut: false };
  }
  for (;;) {
    const status = waitFn(ctl, GO, seen, timeoutMs);
    if (status === "timed-out") {
      if (Atomics.load(ctl, STOP)) return { rounds, chunksRead, timedOut: false };
      return { rounds, chunksRead, timedOut: true };
    }
    seen = Atomics.load(ctl, GO);
    if (Atomics.load(ctl, STOP)) return { rounds, chunksRead, timedOut: false };
    const count = Atomics.load(ctl, COUNT);
    if (share >= count) continue; // not one of this run's threads
    const total = Atomics.load(ctl, TOTAL);
    for (let k = Atomics.add(ctl, NEXT, 1); k < total; k = Atomics.add(ctl, NEXT, 1)) {
      read(base + (k % chunks) * chunk, chunk, 1);
      chunksRead += 1;
      onProgress?.(k + 1, total);
    }
    rounds += 1;
    if (Atomics.add(ctl, DONE, 1) + 1 === count - 1) Atomics.notify(ctl, DONE);
  }
}

// T368.7: what the section starts a thread with (sections.ts's started()): the ceilings' module and the section's
// memory, the control words, where the weights are and how they are cut, and which thread this is
type Started = { module: WebAssembly.Module; memory: WebAssembly.Memory; control: SharedArrayBuffer; base: number; chunk: number; chunks: number; share: number };
if (typeof self !== "undefined") {
  self.onmessage = ({ data: { module, memory, control, base, chunk, chunks, share } }: MessageEvent<Started>) => {
    self.onmessage = null;
    const read = new WebAssembly.Instance(module, { env: { memory } }).exports.read;
    if (!isReaderReadFn(read)) throw new Error("reader wasm is missing read export");
    runReaderLoop(new Int32Array(control), read, { base, chunk, chunks, share, onReady: () => postMessage("ready") });
  };
}
