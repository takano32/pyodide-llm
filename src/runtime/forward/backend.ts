// forward/backend.ts (T171): the forward-level boundary between the CPU WASM backend and the GPU backend.
// Both backends expose the same entry points (forward, forwardMany, bind, release, keysAndValues, places) at the
// granularity of one token and a prompt block — never per-op (matmul/attention) — so the CPU backend carries no GPU
// branching and runtime CPU-vs-GPU selection sits cleanly above that interface.
import type { CachePlace } from "../contracts/gpu/protocol.ts";
import { BATCH } from "../jobs.ts";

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

function assertNonNegativeInt(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`ForwardBackend: ${name} must be a non-negative safe integer, got ${String(value)}`);
  }
}

export function toIds(tokens: Ids): number[] {
  const list = tokens.toJs ? tokens.toJs() : [...tokens];
  for (let i = 0; i < list.length; i++) {
    const id = list[i];
    if (id === undefined || !Number.isSafeInteger(id) || id < 0) {
      throw new Error(`ForwardBackend: tokens[${i}] must be a non-negative safe integer, got ${String(id)}`);
    }
  }
  return list;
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
      if (current) {
        const ms = Number.isFinite(milliseconds) && milliseconds > 0 ? milliseconds : 0;
        current.ended(ms);
      }
    },
  };
}

/** Pure CPU WASM forward backend with no GPU branching. */
export function cpuBackend({ run, logits, keysAndValues, places, stopThreads, clock, timer }: CpuBackendArgs): ForwardBackend {
  let bound: Bound | null = null;
  let released = false;

  function ensureActive(op: string): void {
    if (released) {
      throw new Error(`ForwardBackend: cannot call ${op}() after release()`);
    }
  }

  function copyLogits(): boolean {
    if (!bound) return false;
    const view = bound.getBuffer ? bound.getBuffer("f32") : { data: bound, release() {} };
    try {
      const src = logits();
      if (src.length > view.data.length) {
        throw new Error(`ForwardBackend: logits length (${src.length}) exceeds bound buffer length (${view.data.length})`);
      }
      view.data.set(src);
    } finally {
      view.release();
    }
    return true;
  }

  return {
    kind: "cpu",
    bind(array: Bound) {
      ensureActive("bind");
      const next = array.copy ? array.copy() : array;
      if (bound && bound !== next) {
        bound.destroy?.();
      }
      bound = next;
    },
    forward(token: number, pos: number, needLogits = true): number | undefined {
      ensureActive("forward");
      assertNonNegativeInt(token, "token");
      assertNonNegativeInt(pos, "pos");
      if (timer?.began(needLogits)) {
        const began = clock();
        run([token], pos, needLogits);
        const raw = clock() - began;
        timer.ended(Number.isFinite(raw) && raw > 0 ? raw : 0);
      } else {
        run([token], pos, needLogits);
      }
      if (!needLogits || !copyLogits()) return;
      return 0;
    },
    forwardMany(tokens: Ids, pos: number) {
      ensureActive("forwardMany");
      assertNonNegativeInt(pos, "pos");
      const ids = toIds(tokens);
      for (let at = 0; at < ids.length; at += BATCH) {
        run(ids.slice(at, at + BATCH), pos + at, false);
      }
    },
    keysAndValues(from: number, count: number): CacheView {
      ensureActive("keysAndValues");
      assertNonNegativeInt(from, "from");
      assertNonNegativeInt(count, "count");
      return keysAndValues(from, count);
    },
    places,
    release() {
      if (released) return Promise.resolve(true);
      released = true;
      const prev = bound;
      bound = null;
      try {
        prev?.destroy?.();
      } finally {
        stopThreads();
      }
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
  let released = false;

  function ensureActive(op: string): void {
    if (released) {
      throw new Error(`ForwardBackend: cannot call ${op}() after release()`);
    }
  }

  return {
    kind: "gpu",
    bind(array: Bound) {
      ensureActive("bind");
      cpu.bind(array);
    },
    forward(token: number, pos: number, needLogits = true): number | undefined {
      ensureActive("forward");
      const wrote = cpu.forward(token, pos, needLogits);
      if (wrote === undefined) return;
      return gpu.tokenBlock();
    },
    forwardMany(tokens: Ids, pos: number) {
      ensureActive("forwardMany");
      assertNonNegativeInt(pos, "pos");
      const ids = toIds(tokens);
      if (ids.length === 0) return;
      gpu.prompt(ids, pos);
    },
    keysAndValues(from: number, count: number) {
      ensureActive("keysAndValues");
      assertNonNegativeInt(from, "from");
      assertNonNegativeInt(count, "count");
      return direct ? gpu.keysAndValues(from, count) : cpu.keysAndValues(from, count);
    },
    places() {
      return cpu.places();
    },
    async release(): Promise<boolean> {
      if (released) return true;
      released = true;
      let cpuError: unknown = null;
      let hasCpuError = false;
      try {
        await cpu.release();
      } catch (err: unknown) {
        cpuError = err;
        hasCpuError = true;
      }
      const gpuResult = await gpu.release();
      if (hasCpuError) {
        throw cpuError;
      }
      return gpuResult;
    },
  };
}
