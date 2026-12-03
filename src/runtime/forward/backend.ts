// forward/backend.ts (T171): the forward-level boundary between the CPU WASM backend and the GPU backend.
// Both backends expose the same entry points (forward, forwardMany, bind, release, keysAndValues, places) at the
// granularity of one token and a prompt block — never per-op (matmul/attention) — so the CPU backend carries no GPU
// branching and runtime CPU-vs-GPU selection sits cleanly above that interface.
import { BATCH } from "../jobs.ts";
import type { CachePlace } from "../contracts/gpu/protocol.ts";

// The array forward() fills with the logits: a Float32Array, or Python's (a PyProxy of a NumPy array: copy() keeps
// it past the call, getBuffer() gives its floats, destroy() lets it go)
export type Bound = Float32Array & { copy?(): Bound; getBuffer?(type: string): { data: Float32Array; release(): void }; destroy?(): void };
// ids as Python hands them (a PyProxy of a list, which toJs() copies) or as JavaScript does
export type Ids = Iterable<number> & { toJs?(): number[] };
export type CacheView = { keys: Float32Array; values: Float32Array };

export type ForwardBackend = {
  readonly kind: "cpu" | "gpu";
  forward(token: number, pos: number, needLogits?: boolean): number | undefined;
  forwardMany(tokens: Ids, pos: number): void;
  bind(array: Bound): void;
  release(): Promise<boolean>;
  keysAndValues(from: number, count: number): CacheView;
  places(): CachePlace[];
};

export type StepTimer = {
  began(needLogits: boolean): boolean;
  ended(milliseconds: number): void;
};

export type CpuBackendArgs = {
  run(tokens: number[], pos0: number, needLogits: boolean): void;
  logits(): Float32Array;
  keysAndValues(from: number, count: number): CacheView;
  places(): CachePlace[];
  stopThreads(): void;
  clock(): number;
  timer?: StepTimer;
};

export type GpuSideAdapter = {
  prompt(list: number[], pos: number): void;
  tokenBlock(): number;
  keysAndValues(from: number, count: number): CacheView;
  release(): Promise<boolean>;
};

export function toIds(tokens: Ids): number[] {
  return tokens.toJs ? tokens.toJs() : [...tokens];
}

/** Runs the first timer whose began() returns true, matching engine's thread-search-before-GPU-step precedence. */
export function firstTimer(...timers: StepTimer[]): StepTimer {
  let active: StepTimer | null = null;
  return {
    began(needLogits: boolean) {
      active = timers.find((timer) => timer.began(needLogits)) ?? null;
      return active !== null;
    },
    ended(milliseconds: number) {
      const current = active;
      active = null;
      current?.ended(milliseconds);
    },
  };
}

/** Pure CPU WASM forward backend with no GPU branching. */
export function cpuBackend({ run, logits, keysAndValues, places, stopThreads, clock, timer }: CpuBackendArgs): ForwardBackend {
  let bound: Bound | null = null;
  function copyLogits() {
    if (!bound) return false;
    const view = bound.getBuffer ? bound.getBuffer("f32") : { data: bound, release() {} };
    try {
      view.data.set(logits());
    } finally {
      view.release();
    }
    return true;
  }
  return {
    kind: "cpu",
    bind(array: Bound) {
      bound = array.copy ? array.copy() : array;
    },
    forward(token: number, pos: number, needLogits = true): number | undefined {
      if (timer?.began(needLogits)) {
        const began = clock();
        run([token], pos, needLogits);
        timer.ended(clock() - began);
      } else {
        run([token], pos, needLogits);
      }
      if (!needLogits || !copyLogits()) return;
      return 0;
    },
    forwardMany(tokens: Ids, pos: number) {
      const ids = toIds(tokens);
      for (let at = 0; at < ids.length; at += BATCH) {
        run(ids.slice(at, at + BATCH), pos + at, false);
      }
    },
    keysAndValues,
    places,
    release() {
      bound?.destroy?.();
      bound = null;
      stopThreads();
      return Promise.resolve(true);
    },
  };
}

/** GPU-capable forward backend wrapping the CPU backend and the GPU side behind the same ForwardBackend interface. */
export function gpuBackend({ cpu, gpu, direct }: {
  cpu: ForwardBackend;
  gpu: GpuSideAdapter;
  direct: boolean;
}): ForwardBackend {
  return {
    kind: "gpu",
    bind(array: Bound) {
      cpu.bind(array);
    },
    forward(token: number, pos: number, needLogits = true): number | undefined {
      const wrote = cpu.forward(token, pos, needLogits);
      if (wrote === undefined) return;
      return gpu.tokenBlock();
    },
    forwardMany(tokens: Ids, pos: number) {
      gpu.prompt(toIds(tokens), pos);
    },
    keysAndValues(from: number, count: number) {
      return direct ? gpu.keysAndValues(from, count) : cpu.keysAndValues(from, count);
    },
    places() {
      return cpu.places();
    },
    release() {
      cpu.release();
      return gpu.release();
    },
  };
}
