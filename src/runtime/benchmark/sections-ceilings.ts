// T1436: CPU ceiling microbenchmark definitions & runner split from src/runtime/benchmark/sections.ts.
import { built } from "../built.ts";
import { unstarted } from "../updated.ts";
import { Failure } from "../failure.ts";
import type { Built } from "../built.ts";
import type { CpuCeiling, CpuCeilings } from "../contracts/benchmark.ts";

export type Loop = (...numbers: number[]) => number;
export type Rated = { rate: number; passes: number; ratio: number; unsteady?: boolean };
export type Attempted<Measured> = Measured | { error: string; cutShort?: boolean };
export type Ceilings = { relaxed: boolean; read: NonNullable<CpuCeilings["read"]>; reading(count: number): Promise<{ GBps: number } & Omit<Rated, "rate">>;
  dotting(): { GMACs: number } & Omit<Rated, "rate">; dottingRegisters(): { GMACs: number } & Omit<Rated, "rate">; fmaing(): { GMACs: number } & Omit<Rated, "rate">; stop(): void;
  dot?: CpuCeiling<"GMACs">; dotRegisters?: CpuCeiling<"GMACs">; fma?: CpuCeiling<"GMACs"> };

// ---- T163: the CPU's ceilings, loops of one kind of instruction (kernels/ceilings.ts, kernels/ceilings_relaxed.ts,
// the forms of T158's audit): reading alone (GB/s) at each count of software threads, over the made-up model's weights
// (the bytes a token reads); relaxed_dot with its two loads from L1 and f32 multiply + add on registers (G MAC/s), one
// thread. Timed as the GPU section's ceilings are (T168): passes doubled until one run takes PAIR_MS, then PAIRS runs of
// n and of 2n passes, the median of the differences; a ratio of 2n to n past STEADY takes the pairs once more, then is
// unsteady. The watch on a loop the compiler cut short: its checksum of n passes must be the one computed here, it
// must take PAIR_MS by MOST_PASSES, and 2n passes must take at least SHORT times n (a loop whose passes were dropped
// takes the same time for any count: T163's review). cutShort: the section is then wrong, as for logits not finite.
const PAIR_MS = 20, PAIRS = 5, STEADY = [1.6, 2.2], SHORT = 1.3, MOST_PASSES = 2 ** 30;
const cutShort = (message: string) => new Failure("cut-short", message);
const middle = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1];
// run(n): the ms of n passes; right(n): whether the loop's checksum of n passes is the one computed here
export function paired(run: (n: number) => number, right: (n: number) => boolean) {
  run(1);
  let n = 1, ms: number;
  while ((ms = run(n)) < PAIR_MS && n < MOST_PASSES) n *= 2;
  if (!Number.isFinite(ms) || ms < PAIR_MS) throw cutShort(`${n} passes took ${ms.toFixed(3)} ms: the loop was compiled away`);
  if (!right(n)) throw cutShort(`the checksum of ${n} passes is not the loop's work: the compiler cut it short`);
  for (let tries = 0; ; tries++) {
    const differences: number[] = [], ratios: number[] = [];
    for (let i = 0; i < PAIRS; i++) {
      const once = run(n), twice = run(2 * n);
      if (!Number.isFinite(once) || !Number.isFinite(twice)) continue;
      differences.push(twice - once);
      ratios.push(once > 0 ? twice / once : (twice > 0 ? Infinity : 0));
    }
    const ratio = ratios.length ? middle(ratios) : 0;
    const took = differences.length ? middle(differences) : 0;
    const steady = Number.isFinite(took) && took > 0 && Number.isFinite(ratio) && ratio >= STEADY[0] && ratio <= STEADY[1];
    if (steady) return { ms: took, passes: n, ratio };
    if (tries) {
      if (!Number.isFinite(took) || !(took > 0) || !Number.isFinite(ratio) || ratio < SHORT) {
        throw cutShort(`${2 * n} passes took ${ratio.toFixed(2)} times as long as ${n}: the loop does not do its passes`);
      }
      return { ms: took, passes: n, ratio, unsteady: true };
    }
    // T1106: under coarse-grained timers (e.g. non-COOP/COEP 1-2ms clamping), double the pass window on retry
    if (n * 2 <= MOST_PASSES) {
      n *= 2;
      if (!right(n)) throw cutShort(`the checksum of ${n} passes is not the loop's work: the compiler cut it short`);
    }
  }
}
export const timed = (loop: (n: number) => unknown) => (n: number) => {
  const began = performance.now();
  loop(n);
  return performance.now() - began;
};
export const rate = (work: number, r: ReturnType<typeof paired>): Rated => ({ rate: (work * r.passes) / (r.ms / 1000) / 1e9, passes: r.passes, ratio: r.ratio, ...(r.unsteady ? { unsteady: true } : {}) });
// the checksum of the int loops: the lane j of their sum is n times one pass's (lanes[j]), wrapped to 32 bits
const xorOf = (lanes: number[], n: number) => lanes.reduce((x, lane) => x ^ Math.imul(n, lane), 0);

// the control words of the reading threads, on a SharedArrayBuffer of their own (not a WebAssembly memory: T96): as
// forward.ts cuts a matrix's rows (T93), the weights are read a CHUNK at a time, each thread taking the next one from
// NEXT until TOTAL (passes × chunks), so that a slow core (a little one of a big.LITTLE phone) takes fewer instead of
// holding the others back (T163's review: equal parts read at the slowest thread's speed)
const GO = 0, DONE = 1, COUNT = 2, TOTAL = 3, STOP = 4, NEXT = 5, CHUNK = 1 << 20, STARTING_MS = 30_000;

// The loops on the memory of the made-up model, its weights at base (size bytes): nothing new is reserved (T96).
// dotting() makes 4 KB of them 7-bit for its loop (see ceilings_relaxed.ts) and puts them back after.
export async function ceilingsOf(memory: WebAssembly.Memory, base: number, size: number, shared: boolean): Promise<Ceilings> {
  const kind = shared ? "shared" : "plain";
  // (T440: a file that did not come is thrown as it is, in built()'s words)
  const [plain, relaxed] = await Promise.all(([`ceilings_${kind}.wasm`, `ceilings_relaxed_${kind}.wasm`] satisfies Built[]).map((name) =>
    built(name).then((res) => res.arrayBuffer())));
  const module = new WebAssembly.Module(plain);
  const loopFn = (exp: WebAssembly.Exports, name: string): Loop => {
    const fn = exp[name];
    if (typeof fn !== "function") throw new Error(`missing ceiling loop ${name}`);
    return (...args: number[]) => Number(fn(...args));
  };
  const plainExp = new WebAssembly.Instance(module, { env: { memory } }).exports;
  const loops = { read: loopFn(plainExp, "read"), fma: loopFn(plainExp, "fma") };
  let dot: Loop | null = null, dotRegisters: Loop | null = null;
  try {
    if (relaxed) {
      const relaxedExp = new WebAssembly.Instance(new WebAssembly.Module(relaxed), { env: { memory } }).exports;
      dot = loopFn(relaxedExp, "dot");
      dotRegisters = loopFn(relaxedExp, "dotRegisters");
    }
  } catch {
    // no relaxed SIMD here (Safari): the row says so
  }
  const chunks = Math.floor(size / CHUNK), bytes = chunks * CHUNK;
  const control = shared ? new Int32Array(new SharedArrayBuffer(8 * 4)) : null;
  const readers: Worker[] = [];
  let neverStarted: unknown;  // a reading thread that did not start: no count past it can be read
  const started = async (count: number) => {
    if (neverStarted && count > readers.length) throw neverStarted;
    while (readers.length < count - 1) {
      const worker = new Worker(new URL("../benchmark/reader.ts", import.meta.url), { type: "module" });
      readers.push(worker);  // stop() ends it even where it never answers
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([new Promise((resolve, reject) => {
        worker.onmessage = resolve;
        worker.onerror = async (event) => reject(await unstarted(event, import.meta.url, event.message ?? "a reading thread did not start"));
        if (!control) throw new Error("missing shared control buffer");
        worker.postMessage({ module, memory, control: control.buffer, base, chunk: CHUNK, chunks, share: readers.length });
      }), new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(`a reading thread did not start in ${STARTING_MS / 1000} seconds`)), STARTING_MS);
      })]).catch((error) => {
        neverStarted = error;
        throw error;
      }).finally(() => clearTimeout(timer));
    }
  };
  // one pass's sums of the int32 lanes of the weights read, for the checksum of the reading loop
  const lanes = [0, 0, 0, 0];
  const ints = new Int32Array(memory.buffer, base, bytes / 4);
  for (let i = 0; i < ints.length; i++) lanes[i & 3] = (lanes[i & 3] + ints[i]) | 0;
  return {
    relaxed: Boolean(dot),
    read: [],
    // reading alone with count threads, CHUNKs taken in turn (this worker and the reading threads); the checksum is of
    // this worker's loop over all of them (the reading threads run the same loop)
    async reading(count: number) {
      await started(count);
      const r = paired((n) => {
        const began = performance.now();
        if (count === 1) {
          loops.read(base, bytes, n);
        } else {
          const ctl = control;
          if (!ctl) throw new Error("missing shared control buffer");
          Atomics.store(ctl, DONE, 0);
          Atomics.store(ctl, NEXT, 0);
          Atomics.store(ctl, TOTAL, n * chunks);
          Atomics.store(ctl, COUNT, count);
          Atomics.add(ctl, GO, 1);
          Atomics.notify(ctl, GO);
          for (let k; (k = Atomics.add(ctl, NEXT, 1)) < n * chunks;) loops.read(base + (k % chunks) * CHUNK, CHUNK, 1);
          for (let done; (done = Atomics.load(ctl, DONE)) < count - 1;) Atomics.wait(ctl, DONE, done);
        }
        return performance.now() - began;
      }, (n) => loops.read(base, bytes, n) === xorOf(lanes, n));
      const { rate: GBps, ...rest } = rate(bytes, r);
      return { GBps, ...rest };
    },
    dotting() {
      const w = new Int8Array(memory.buffer, base, 4096), x = new Uint8Array(memory.buffer, base + 4096, 4096);
      const kept = x.slice();
      try {
        for (let i = 0; i < x.length; i++) x[i] &= 0x7f;
        const sums = [0, 0, 0, 0];
        for (let i = 0; i < w.length; i++) sums[(i >> 2) & 3] += w[i] * x[i];
        const dotFn = dot; if (!dotFn) throw new Error("dot kernel missing");
  const { rate: GMACs, ...rest } = rate(4096, paired(timed((n) => dotFn(base, n)), (n) => dotFn(base, n) === xorOf(sums, n)));
        return { GMACs, ...rest };
      } finally {
        x.set(kept);
      }
    },
    dottingRegisters() {
      const dotReg = dotRegisters; if (!dotReg) throw new Error("dotRegisters kernel missing");
  const loop = (n: number) => dotReg(n, 3, 5, 1);
      const { rate: GMACs, ...rest } = rate(128, paired(timed(loop), (n) => loop(n) === dotRegistersSum(n)));
      return { GMACs, ...rest };
    },
    fmaing() {
      const loop = (n: number) => loops.fma(n, 1, 0.9999, 1e-7);
      const { rate: GMACs, ...rest } = rate(32, paired(timed(loop), (n) => loop(n) === fmaSum(n)));
      return { GMACs, ...rest };
    },
    stop() {
      if (control) {
        Atomics.store(control, STOP, 1);
        Atomics.add(control, GO, 1);
        Atomics.notify(control, GO);
      }
      readers.forEach((worker) => worker.terminate());
    },
  };
}

// ceilings.ts's fma(n, 1, 0.9999, 1e-7) in float32, one lane (the four are alike) of the 8 accumulators, which start at
// 0 to 7, rounded as WebAssembly rounds each step
function fmaSum(n: number) {
  const f = Math.fround, d = f(1e-7), w = [1, 1.0009765625, 1.001953125, 1.0029296875];
  let x = f(0.9999), y = f(x + 0.25);
  const a = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 4; k++) {
      a[k] = f(a[k] + f(w[k] * x));
      a[4 + k] = f(a[4 + k] + f(w[k] * y));
    }
    x = f(x - d);
    y = f(y - d);
  }
  const lane = f(f(f(a[0] + a[1]) + f(a[2] + a[3])) + f(f(a[4] + a[5]) + f(a[6] + a[7])));  // as the loop sums them
  return f(f(f(lane + lane) + lane) + lane);
}

// ceilings_relaxed.ts's dotRegisters(n, 3, 5, 1): a lane of each dot adds 4 × a × 5, a running 3, 4, 5, … as int8
// (wrapping at 127); the 8 accumulators start at lanes 1000k + j, and the checksum sums the 4 lanes of all 8
function dotRegistersSum(n: number) {
  const int8 = (v: number) => ((v + 128) % 256 + 256) % 256 - 128;
  // the sum of a over n passes: whole turns of 256 values add -128 each
  let sum = Math.floor(n / 256) * -128;
  for (let i = 0; i < n % 256; i++) sum += int8(3 + i);
  const start = 4 * 28000 + 8 * 6;  // the accumulators' lanes: 1000k + j, k 0 to 7, j 0 to 3
  return (start + Math.imul(32 * 20, sum | 0)) | 0;
}

