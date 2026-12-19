// The two ways the model's GPU worker times its forms at a load (T642.5: one loop each, which forms.ts,
// tokenattention.ts, block.ts and tokenforms.ts wrote out twice), read on the model's clock m.now (T642.4).
// T1069: Improves accuracy on devices without WebGPU `timestamp-query` via alternating (n, 2n)/(2n, n)
// pair order (cancelling linear thermal/boost drift) and robust non-negative IQR-aware median summarization.
// T1820: Hardened with boundary/dimension validation, `most` pass clamping, and narrow structural types.
// T3160.1.3: Native WebGPU `timestamp-query` timing with overflow/disjoint guard, `finally` resource cleanup,
// and explicit `timingSource` metadata (`"timestamp-query"` vs `"wall-clock"`).
// (a module of the model's GPU worker, gpu.ts, which a bundler links it into)

let isStopping: () => boolean = () => false;

/** Register the GPU worker stop-flag reader (called by `gpu/device.ts`) so `timing.ts` stays a leaf module. */
export function registerStoppingReader(reader: () => boolean): void {
  isStopping = reader;
}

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
    if (isStopping()) break;
    await submission(item, 1);  // warm
    let n = 1;
    while (!m.fallback && !isStopping() && n < most && (await submission(item, n)) < TIMED_MS) {
      n = Math.min(most, n * 2);
    }
    counts.push(n);
  }
  for (let round = 0; round < (m.fallback ? 1 : PAIRS); round++) {
    if (isStopping()) break;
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
    if (isStopping()) break;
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
    if (isStopping()) break;
    await timed(item);
  }
  const times: number[][] = items.map(() => []);
  for (let round = 0; round < (m.fallback ? 1 : ROUNDS); round++) {
    if (isStopping()) break;
    for (const [i, item] of items.entries()) times[i]?.push(await timed(item));
    if (isStopping()) break;
  }
  return times.map((list) => summarizeCoarseSamples(list).medianMs);
}

const QUERY_RESOLVE = 0x200;
const TIMESTAMP_COPY_SRC = 0x4;
const TIMESTAMP_COPY_DST = 0x8;
const TIMESTAMP_MAP_READ = 0x1;

/** Upper bound (60s in ns) for a single valid GPU timestamp delta before treating it as overflow/disjoint. */
export const MAX_TIMESTAMP_DELTA_NS = 60_000_000_000n;
const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

/** Timing clock source reported by GPU profiling and benchmark metadata. */
export type TimingSource = "timestamp-query" | "wall-clock";

export type TimestampDeltaResult = {
  readonly durationNs: number;
  readonly durationMs: number;
  readonly disjoint: boolean;
};

/**
 * Convert a pair of 64-bit GPU timestamp values (nanoseconds) into milliseconds while guarding against
 * disjoint/inverted clocks (`endNs < startNs`) and counter overflow/wraparound (`delta > maxDeltaNs`).
 */
export function convertTimestampDeltaNsToMs(
  startNs: bigint,
  endNs: bigint,
  maxDeltaNs: bigint = MAX_TIMESTAMP_DELTA_NS,
): TimestampDeltaResult {
  if (endNs < startNs) {
    return { durationNs: 0, durationMs: 0, disjoint: true };
  }
  const diff = endNs - startNs;
  const cap = maxDeltaNs > 0n && maxDeltaNs < MAX_SAFE_BIGINT ? maxDeltaNs : MAX_SAFE_BIGINT;
  if (diff > cap) {
    return { durationNs: 0, durationMs: 0, disjoint: true };
  }
  const durationNs = Number(diff);
  return {
    durationNs,
    durationMs: durationNs / 1e6,
    disjoint: false,
  };
}

export type TimestampQueryBufferLike = {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
};

export type TimestampQuerySetLike = {
  destroy(): void;
};

export type TimestampQueryDeviceLike<
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
> = {
  readonly features?: { has(name: string): boolean };
  createQuerySet?(descriptor: { type: "timestamp"; count: number }): Q;
  createBuffer?(descriptor: { size: number; usage: number }): B;
};

export type TimestampResolveEncoderLike<
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
> = {
  resolveQuerySet(
    querySet: Q,
    firstQuery: number,
    queryCount: number,
    destination: B,
    destinationOffset: number,
  ): void;
  copyBufferToBuffer(
    source: B,
    sourceOffset: number,
    destination: B,
    destinationOffset: number,
    size: number,
  ): void;
};

export type TimestampPassWrites<Q extends TimestampQuerySetLike = TimestampQuerySetLike> = {
  readonly querySet: Q;
  readonly beginningOfPassWriteIndex: number;
  readonly endOfPassWriteIndex: number;
};

export type TimestampPassEntry = {
  readonly label: string;
  readonly startNs: number;
  readonly endNs: number;
  readonly durationNs: number;
  readonly durationMs: number;
  readonly disjoint?: boolean;
};

export type TimestampProfileReport = {
  readonly supported: boolean;
  readonly mode: "timestamp-query" | "fallback";
  readonly timingSource: TimingSource;
  readonly passes: readonly TimestampPassEntry[];
  readonly totalMs: number;
  readonly spanMs: number;
  readonly disjoint: boolean;
};

export type TimestampQueryCollector<
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
> = {
  readonly supported: boolean;
  readonly mode: "timestamp-query" | "fallback";
  readonly timingSource: TimingSource;
  readonly maxPasses: number;
  timestampWritesFor(label: string): TimestampPassWrites<Q> | undefined;
  recordFallbackPass(label: string, durationMs: number): void;
  resolve(encoder: TimestampResolveEncoderLike<Q, B>): void;
  readResults(): Promise<TimestampProfileReport>;
  reset(): void;
  destroy(): void;
};

/** Return true when the WebGPU device exposes `timestamp-query` and `createQuerySet`/`createBuffer`. */
export function supportsTimestampQuery<
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
>(device?: TimestampQueryDeviceLike<Q, B> | null): boolean {
  if (!device || !device.features || typeof device.features.has !== "function") {
    return false;
  }
  return (
    Boolean(device.features.has("timestamp-query")) &&
    typeof device.createQuerySet === "function" &&
    typeof device.createBuffer === "function"
  );
}

/** Return `"timestamp-query"` when the device exposes WebGPU timestamp queries, else `"wall-clock"`. */
export function resolveTimingSource<
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
>(device?: TimestampQueryDeviceLike<Q, B> | null): TimingSource {
  return supportsTimestampQuery(device) ? "timestamp-query" : "wall-clock";
}

/**
 * T3139.3.2 / T3160.1.3: Create a native WebGPU `timestamp-query` pass-timing collector with graceful
 * `"wall-clock"` fallback when `timestamp-query` is unsupported or query-set allocation fails.
 */
export function createTimestampQueryCollector<
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
>(
  device?: TimestampQueryDeviceLike<Q, B> | null,
  maxPasses = 64,
): TimestampQueryCollector<Q, B> {
  if (!Number.isSafeInteger(maxPasses) || maxPasses < 1 || maxPasses > 4096) {
    throw new Error(`Invalid timestamp-query maxPasses: expected integer in [1, 4096], got ${String(maxPasses)}.`);
  }

  let querySet: Q | null = null;
  let resolveBuffer: B | null = null;
  let readbackBuffer: B | null = null;
  let supported = false;

  if (supportsTimestampQuery(device) && device?.createQuerySet && device?.createBuffer) {
    try {
      querySet = device.createQuerySet({ type: "timestamp", count: maxPasses * 2 });
      const byteSize = maxPasses * 16;
      resolveBuffer = device.createBuffer({ size: byteSize, usage: QUERY_RESOLVE | TIMESTAMP_COPY_SRC });
      readbackBuffer = device.createBuffer({ size: byteSize, usage: TIMESTAMP_COPY_DST | TIMESTAMP_MAP_READ });
      supported = true;
    } catch (err) {
      console.warn(`timestamp-query setup failed (${String(err)}): falling back to CPU timing`);
      try { querySet?.destroy(); } catch (cleanupErr) { console.warn(`timestamp-query cleanup failed (${String(cleanupErr)})`); }
      try { resolveBuffer?.destroy(); } catch (cleanupErr) { console.warn(`timestamp-query cleanup failed (${String(cleanupErr)})`); }
      try { readbackBuffer?.destroy(); } catch (cleanupErr) { console.warn(`timestamp-query cleanup failed (${String(cleanupErr)})`); }
      querySet = null;
      resolveBuffer = null;
      readbackBuffer = null;
      supported = false;
    }
  }

  const mode: "timestamp-query" | "fallback" = supported ? "timestamp-query" : "fallback";
  const timingSource: TimingSource = supported ? "timestamp-query" : "wall-clock";
  const labels: string[] = [];
  const fallbackEntries: TimestampPassEntry[] = [];
  let destroyed = false;

  return {
    supported,
    mode,
    timingSource,
    maxPasses,
    timestampWritesFor(label: string): TimestampPassWrites<Q> | undefined {
      if (destroyed || !supported || !querySet || labels.length >= maxPasses) {
        return undefined;
      }
      const idx = labels.length;
      labels.push(label);
      return {
        querySet,
        beginningOfPassWriteIndex: idx * 2,
        endOfPassWriteIndex: idx * 2 + 1,
      };
    },
    recordFallbackPass(label: string, durationMs: number): void {
      const safeMs = Number.isFinite(durationMs) && durationMs >= 0 ? durationMs : 0;
      const durationNs = Math.round(safeMs * 1e6);
      fallbackEntries.push({
        label,
        startNs: 0,
        endNs: durationNs,
        durationNs,
        durationMs: safeMs,
      });
    },
    resolve(encoder: TimestampResolveEncoderLike<Q, B>): void {
      if (destroyed || !supported || !querySet || !resolveBuffer || !readbackBuffer || labels.length === 0) {
        return;
      }
      const queryCount = labels.length * 2;
      const byteLength = queryCount * 8;
      encoder.resolveQuerySet(querySet, 0, queryCount, resolveBuffer, 0);
      encoder.copyBufferToBuffer(resolveBuffer, 0, readbackBuffer, 0, byteLength);
    },
    async readResults(): Promise<TimestampProfileReport> {
      if (destroyed || !supported || !readbackBuffer) {
        const totalMs = fallbackEntries.reduce((sum, entry) => sum + entry.durationMs, 0);
        return {
          supported: false,
          mode: "fallback",
          timingSource: "wall-clock",
          passes: [...fallbackEntries],
          totalMs,
          spanMs: totalMs,
          disjoint: false,
        };
      }
      if (labels.length === 0) {
        return {
          supported: true,
          mode: "timestamp-query",
          timingSource: "timestamp-query",
          passes: [],
          totalMs: 0,
          spanMs: 0,
          disjoint: false,
        };
      }
      const byteLength = labels.length * 16;
      await readbackBuffer.mapAsync(TIMESTAMP_MAP_READ);
      try {
        const mapped = readbackBuffer.getMappedRange(0, byteLength);
        const view = new DataView(mapped);
        const passes: TimestampPassEntry[] = [];
        let totalMs = 0;
        let anyDisjoint = false;
        let firstStartBig = 0n;
        let lastEndBig = 0n;
        for (let i = 0; i < labels.length; i++) {
          const startBig = view.getBigUint64(i * 16, true);
          const endBig = view.getBigUint64(i * 16 + 8, true);
          if (i === 0) firstStartBig = startBig;
          if (i === labels.length - 1) lastEndBig = endBig;
          const delta = convertTimestampDeltaNsToMs(startBig, endBig);
          if (delta.disjoint) {
            anyDisjoint = true;
          } else {
            totalMs += delta.durationMs;
          }
          passes.push({
            label: labels[i] ?? `pass_${i}`,
            startNs: Number(startBig),
            endNs: Number(endBig),
            durationNs: delta.durationNs,
            durationMs: delta.durationMs,
            ...(delta.disjoint ? { disjoint: true } : {}),
          });
        }
        const spanDelta = convertTimestampDeltaNsToMs(firstStartBig, lastEndBig);
        if (spanDelta.disjoint) anyDisjoint = true;
        return {
          supported: true,
          mode: "timestamp-query",
          timingSource: "timestamp-query",
          passes,
          totalMs,
          spanMs: spanDelta.durationMs,
          disjoint: anyDisjoint,
        };
      } finally {
        readbackBuffer.unmap();
      }
    },
    reset(): void {
      labels.length = 0;
      fallbackEntries.length = 0;
    },
    destroy(): void {
      if (destroyed) return;
      destroyed = true;
      labels.length = 0;
      fallbackEntries.length = 0;
      try { querySet?.destroy(); } catch (cleanupErr) { console.warn(`timestamp-query destroy failed (${String(cleanupErr)})`); }
      try { resolveBuffer?.destroy(); } catch (cleanupErr) { console.warn(`timestamp-query destroy failed (${String(cleanupErr)})`); }
      try { readbackBuffer?.destroy(); } catch (cleanupErr) { console.warn(`timestamp-query destroy failed (${String(cleanupErr)})`); }
      querySet = null;
      resolveBuffer = null;
      readbackBuffer = null;
    },
  };
}

/**
 * Run an async GPU timing scope with a `TimestampQueryCollector` and guarantee
 * `collector.destroy()` in `finally` regardless of whether `fn` succeeds or throws.
 */
export async function withTimestampQueryCollector<
  T,
  Q extends TimestampQuerySetLike = TimestampQuerySetLike,
  B extends TimestampQueryBufferLike = TimestampQueryBufferLike,
>(
  device: TimestampQueryDeviceLike<Q, B> | null | undefined,
  fn: (collector: TimestampQueryCollector<Q, B>) => Promise<T>,
  maxPasses = 64,
): Promise<T> {
  const collector = createTimestampQueryCollector(device, maxPasses);
  try {
    return await fn(collector);
  } finally {
    collector.destroy();
  }
}

export { TIMED_MS, MOST_PASSES, PAIRS, ROUNDS, pairedMs, roundsMs };
