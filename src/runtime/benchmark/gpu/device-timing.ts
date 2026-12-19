// device-timing.ts (T3162.2.3): WebGPU benchmark timing harness (ceiling constants, median, paired, interleaved)
// split out of src/runtime/benchmark/gpu/device.ts. Leaf module: imports only contract types (zero cycles).

import type { Alive } from "../../contracts/benchmark.ts";

// a submission of n of something, timed: its ms
export type Submission = (n: number) => Promise<number>;
// paired()'s answer, and (strict) that the most never took SUBMISSION_MS; interleaved()'s of each
export type Paired = { ms: number; dispatches: number; ratio?: number; unsteady?: boolean; short?: undefined };
export type Short = { short: true };
export type Timed =
  | { ms: number; dispatches: number; ratio?: number; unsteady?: boolean; error?: undefined }
  | { error: string; ms?: undefined; dispatches?: undefined; ratio?: undefined; unsteady?: undefined };

// ---- the ceilings (T168): each loop of shaders.ts alone. First its loop count doubles until one dispatch takes
// DISPATCH_MS, then the dispatches of a submission until it takes SUBMISSION_MS. The time of n dispatches is that of
// a submission of 2n less one of n, taken PAIRS times in turn.
export const DISPATCH_MS = 2, SUBMISSION_MS = 40, PAIRS = 5, STEADY = [1.6, 2.2];
// MOST_LOOPS: a dispatch of 65536 threads that many loops is 4 TFLOP of multiply-adds, 2 s at 2 TFLOPS
export const CEILING_GROUPS = 256, FIRST_LOOPS = 4, MOST_LOOPS = 1 << 14, MOST_DISPATCHES = 4096;
// the storage buffer the global read streams through: 128 MiB, WebGPU's default largest binding
export const GLOBAL_BYTES = 128 << 20;
export const middle = (values: number[]) => [...values].sort((x, y) => x - y)[values.length >> 1];

export interface TimingHelpers {
  median(measure: () => Promise<unknown>, times?: number, warm?: number): Promise<number>;
  paired(submission: Submission, most: number): Promise<Paired>;
  paired(submission: Submission, most: number, strict: boolean): Promise<Paired | Short>;
  interleaved(submissions: Submission[], most: number): Promise<Timed[]>;
}

/** Build fallback-aware timing helpers bound to the benchmark GPU worker's fallback state. */
export function createTiming(isFallback: () => boolean): TimingHelpers {
  // the median of runs of a measurement, in ms, after warm-up runs (one run and no warm-up on a fallback adapter)
  async function median(measure: () => Promise<unknown>, times = 10, warm = 3) {
    if (isFallback()) [times, warm] = [1, 0];
    for (let i = 0; i < warm; i++) await measure();
    const ms: number[] = [];
    for (let i = 0; i < times; i++) {
      const began = performance.now();
      await measure();
      ms.push(performance.now() - began);
    }
    return ms.sort((a, b) => a - b)[ms.length >> 1];
  }

  async function paired(submission: Submission, most: number): Promise<Paired>;
  async function paired(submission: Submission, most: number, strict: boolean): Promise<Paired | Short>;
  async function paired(submission: Submission, most: number, strict = false): Promise<Paired | Short> {
    let n = 1, ms: number;
    while ((ms = await submission(n)) < SUBMISSION_MS && n < most) n *= 2;
    if (strict && ms < SUBMISSION_MS) return { short: true };
    for (let tries = 0; ; tries++) {
      const differences: number[] = [], ratios: number[] = [];
      for (let i = 0; i < PAIRS; i++) {
        const once = await submission(n), twice = await submission(2 * n);
        differences.push(twice - once);
        ratios.push(twice / once);
        postMessage({ alive: true } satisfies Alive);
      }
      // a median difference of 0 or less (2n no longer than n: the load moved) is no time at all, never steady
      const ratio = middle(ratios), took = middle(differences), steady = took > 0 && ratio >= STEADY[0] && ratio <= STEADY[1];
      if (steady) return { ms: took, dispatches: n, ratio };
      if (tries) {
        if (!(took > 0)) throw new Error(`a submission of ${2 * n} took no longer than one of ${n}: the device's load moved`);
        return { ms: took, dispatches: n, ratio, unsteady: true };
      }
    }
  }

  async function interleaved(submissions: Submission[], most: number): Promise<Timed[]> {
    if (isFallback()) {
      const results: Timed[] = [];
      for (const submission of submissions) results.push({ ms: await submission(1), dispatches: 1 });
      return results;
    }
    const counts: number[] = [];
    for (const submission of submissions) {
      await submission(2);
      let n = 1;
      while ((await submission(n)) < SUBMISSION_MS && n < most) n *= 2;
      counts.push(n);
      postMessage({ alive: true } satisfies Alive);
    }
    for (let tries = 0; ; tries++) {
      const differences = submissions.map((): number[] => []), ratios = submissions.map((): number[] => []);
      for (let round = 0; round < PAIRS; round++) {
        for (let i = 0; i < submissions.length; i++) {
          const once = await submissions[i](counts[i]), twice = await submissions[i](2 * counts[i]);
          differences[i].push(twice - once);
          ratios[i].push(twice / once);
        }
        postMessage({ alive: true } satisfies Alive);
      }
      const results = submissions.map((_, i) => {
        const ratio = middle(ratios[i]), took = middle(differences[i]);
        return { ms: took, dispatches: counts[i], ratio, steady: took > 0 && ratio >= STEADY[0] && ratio <= STEADY[1] };
      });
      if (tries || results.every((r) => r.steady)) {
        return results.map(({ steady, ...r }) => (r.ms > 0 ? { ...r, ...(steady ? {} : { unsteady: true }) }
          : { error: `a submission of ${2 * r.dispatches} took no longer than one of ${r.dispatches}: the device's load moved` }));
      }
    }
  }

  return { median, paired, interleaved };
}
