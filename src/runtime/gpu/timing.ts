// The two ways the model's GPU worker times its forms at a load (T642.5: one loop each, which forms.ts,
// tokenattention.ts, block.ts and tokenforms.ts wrote out twice), read on the model's clock m.now (T642.4).
// T1069: Improves accuracy on devices without WebGPU `timestamp-query` via alternating (n, 2n)/(2n, n)
// pair order (cancelling linear thermal/boost drift) and robust non-negative IQR-aware median summarization.
// T1820: Hardened with boundary/dimension validation, `most` pass clamping, and narrow structural types.
// (a module of the model's GPU worker, gpu.ts, which a bundler links it into)

import { stopping } from "./device.ts";

export type TimingQueue<C = GPUCommandBuffer> = {
  submit(commandBuffers: Iterable<C>): void;
  onSubmittedWorkDone(): Promise<undefined>;
};

export type TimingModel<C = GPUCommandBuffer> = {
  readonly device: { readonly queue: TimingQueue<C> };
  readonly fallback: boolean;
  now(): number;
};

export type RoundsModel = {
  readonly fallback: boolean;
  now(): number;
};

export type CoarseProfileSummary = {
  readonly medianMs: number;
  readonly iqrMs: number;
  readonly jitterRatio: number;
  readonly validCount: number;
};

/** Summarize coarse onSubmittedWorkDone timing samples, rejecting negative/non-finite noise outliers. */
export function summarizeCoarseSamples(samples: readonly number[]): CoarseProfileSummary {
  const finite = samples.filter((v) => Number.isFinite(v));
  if (finite.length === 0) {
    return { medianMs: 0, iqrMs: 0, jitterRatio: 0, validCount: 0 };
  }
  const positive = finite.filter((v) => v >= 0);
  const pool = (positive.length > 0 ? positive : finite.map((v) => Math.max(0, v))).sort((a, b) => a - b);
  const mid = pool.length >> 1;
  const medianMs = pool.length % 2 === 1 ? (pool[mid] ?? 0) : ((pool[mid - 1] ?? 0) + (pool[mid] ?? 0)) / 2;
  const q1 = pool[Math.floor((pool.length - 1) * 0.25)] ?? 0;
  const q3 = pool[Math.floor((pool.length - 1) * 0.75)] ?? 0;
  const iqrMs = Math.max(0, q3 - q1);
  const jitterRatio = medianMs > 0 ? iqrMs / medianMs : 0;
  return { medianMs, iqrMs, jitterRatio, validCount: pool.length };
}

// pairedMs: what a submission costs besides its work drops out of the difference of a submission of n passes and one
// of 2n (2.6 to 8.4 ms waited for on the owner's Android, T134, where llm-jp-3 150M's gate by 64 tokens is 0.6 ms of
// work). Each item warmed by a submission of one, n doubled from 1 until a submission of n takes TIMED_MS (at most
// most(MOST_PASSES)), then PAIRS rounds of a pair an item, the items in turn within each round (a device that warms up
// or is loaded meanwhile falls on all of them alike: T168's review), alternating (n, 2n) and (2n, n) order across
// rounds (T1069) so monotonic clock/thermal drift cancels out.
const TIMED_MS = 20, MOST_PASSES = 256, PAIRS = 5;
async function pairedMs<T, C = GPUCommandBuffer>(
  m: TimingModel<C>,
  items: readonly T[],
  record: (item: T, passes: number) => C,
  most = MOST_PASSES,
): Promise<number[]> {
  if (!Number.isSafeInteger(most) || most < 1) {
    throw new Error(`Invalid most passes: expected integer >= 1, got ${most}`);
  }
  if (typeof record !== "function") {
    throw new Error("record must be a function");
  }
  if (items.length === 0) return [];
  const { device } = m;
  if (!device?.queue) {
    throw new Error("GPU device queue is unavailable");
  }
  const submission = async (item: T, passes: number) => {
    const commands = record(item, passes);
    if (commands === undefined || commands === null) {
      throw new Error(`record returned empty command buffer for passes=${passes}`);
    }
    const began = m.now();
    device.queue.submit([commands]);
    await device.queue.onSubmittedWorkDone();
    return m.now() - began;
  };
  const counts: number[] = [], differences: number[][] = items.map(() => []);
  for (const item of items) {
    if (stopping) break;
    await submission(item, 1);  // warm
    let n = 1;
    while (!m.fallback && !stopping && n < most && (await submission(item, n)) < TIMED_MS) {
      n = Math.min(most, n * 2);
    }
    counts.push(n);
  }
  for (let round = 0; round < (m.fallback ? 1 : PAIRS); round++) {
    if (stopping) break;
    const reversed = round % 2 === 1;
    for (const [i, item] of items.entries()) {
      const n = counts[i] ?? 1;
      let once: number;
      let twice: number;
      if (reversed) {
        twice = await submission(item, 2 * n);
        once = await submission(item, n);
      } else {
        once = await submission(item, n);
        twice = await submission(item, 2 * n);
      }
      differences[i]?.push((twice - once) / n);
    }
    if (stopping) break;
  }
  return differences.map((list) => summarizeCoarseSamples(list).medianMs);
}

// roundsMs: ms of run(item), each item run once to warm up (the pipelines' first dispatches, the weights' first
// reads), then ROUNDS rounds of the items in turn (one on a fallback adapter), the median of each. A stop ends the
// rounds after the one under way.
const ROUNDS = 3;
async function roundsMs<T>(m: RoundsModel, items: readonly T[], run: (item: T) => Promise<unknown>): Promise<number[]> {
  if (typeof run !== "function") {
    throw new Error("run must be a function");
  }
  if (items.length === 0) return [];
  const timed = async (item: T) => {
    const began = m.now();
    await run(item);
    return m.now() - began;
  };
  for (const item of items) {
    if (stopping) break;
    await timed(item);
  }
  const times: number[][] = items.map(() => []);
  for (let round = 0; round < (m.fallback ? 1 : ROUNDS); round++) {
    if (stopping) break;
    for (const [i, item] of items.entries()) times[i]?.push(await timed(item));
    if (stopping) break;
  }
  return times.map((list) => summarizeCoarseSamples(list).medianMs);
}

export { TIMED_MS, MOST_PASSES, PAIRS, ROUNDS, pairedMs, roundsMs };
