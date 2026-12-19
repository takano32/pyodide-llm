// forward/threads.ts (T349): the software threads of one engine: a phase's rows shared out among them on the control
// area of a shared memory (jobs.ts has its layout; helper.ts is a thread), a thread that stopped given up (T120), and
// the search for how many of them to use (T93's stage 2b, T199, T223, T239).
// A module of src/runtime/forward.ts; it reads jobs.ts and its neighbours by static imports.

import { GEN, QUIT, COUNTER, FINISHED, ACTIVE, TOTAL, WAKE, JOBS, JOB, JOB_TABLE, BATCH, ROWS, COUNT, SIZE,
  FIRST, TILE_ROWS } from "../jobs.ts";
import { lowerMedian, BETTER } from "./choice.ts";
import { REASONS } from "./reasons.ts";
import type { Job } from "../jobs.ts";
import type { Control } from "./control.ts";
import type { ThreadsCompared } from "../contracts/messages.ts";

// (T368.4, the types) a software thread, started and warm, and what starts one (the worker's spawn(): share is the
// thread's own word of the control area)
export type Thread = { terminate?(): void };
// (blocks, T363.5: the modules of the kernels of llama.cpp's blocks, for a model with such rows; else null)
export type Spawn = (start: { memory: WebAssembly.Memory; wide: boolean; plain: WebAssembly.Module; relaxed: WebAssembly.Module | null; blocks: Blocks | null; share: number }) => Promise<Thread>;
type Blocks = { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null };
// T661: why the count last asked for (use(), find()'s start, a search's candidate) is not the count in use: the memory
// is not a shared one, the engine starts no threads (a model on the GPU alone, whose memory is shared), a thread
// stopped under this engine (T120), or its threads were let go of (stop()) while they started
export type Short = "unshared" | "alone" | "lost" | "letGo";
// ... and in words, as the worker tells the console where ?threads=N was not reached (worker/load.ts). A memory that
// is not shared is said as the GPU's side says it (gpufit.ts): the page not isolated, or else the memory not shared
const SHORT: Record<Exclude<Short, "unshared">, string> = {
  alone: "a model on the GPU alone has no software threads",
  lost: "a software thread stopped under this engine",
  letGo: "the threads were let go of while they started",
};
export const shortWords = (why: Short | null) => !why ? null
  : why === "unshared" ? (globalThis.crossOriginIsolated ? REASONS.notShared : REASONS.notIsolated) : SHORT[why];
// a comparison of two counts as the page is told it, and as the log keeps it
export type Compared = Omit<ThreadsCompared, "type" | "load" | "model">;
type Logged = { best: number; candidate: number; times: Record<number, number[]>; faster: boolean; whileGpu: boolean };
// the search under way: the best count so far and the one it is held against, each one's ms a token (null until a
// candidate is chosen), the step of the comparison, whether the candidate's helpers are still starting
type Search = { best: number; direction: "down" | "up"; moved: boolean; far: boolean; candidate: number; times: Record<number, number[]> | null; step: number;
  waiting: boolean; whileGpu: boolean };
// (the control area's words and the table of the jobs are read where threads run and nowhere else: taken once there, ctl! and table!)

// ---- the helper threads (stage 2): the control area at the start of a shared memory (jobs.ts has its layout)
// how many chunks per thread the rows of a matmul are cut into: whoever is free takes the next one, so a slow core
// (a little core of a big.LITTLE phone) simply takes fewer. 2 to 16 measured the same (T93); fewer does not steal.
const CHUNKS_PER_THREAD = 4;
const BLOCK = 4;

type ThreadKernels = { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null; blocks?: Blocks | null };

type ThreadPoolState = {
  readonly memory: WebAssembly.Memory;
  readonly wide: boolean;
  readonly kernels: ThreadKernels;
  readonly spawn: Spawn | null | undefined;
  readonly ctl: Int32Array | null;
  readonly waitUntil: Control["waitUntil"];
  readonly runRows: (job: Job, r0: number, r1: number) => unknown;
  readonly gpuGettingReady: () => boolean;
  readonly shared: Spawn | null | undefined;
  readonly table: Float64Array | null;
  readonly helpers: Thread[];
  readonly searchLog: Logged[];
  threads: number;
  gen: number;
  short: Short | null;
  lost: boolean;
  search: Search | null;
  chosen: number;
  generations: number;
  recheckEvery: number;
  onChosen: ((count: number) => void) | null | undefined;
  onCompared: ((verdict: Compared) => void) | null | undefined;
  unchecked: boolean;
  stops: number;
  spawning: Promise<Short | null> | null;
  turn: [number, boolean] | null;
};

// (a count of more than one that cannot be had here at all)
function unavailableReason(n: number, lost: boolean, ctl: Int32Array | null): Short | null {
  return n <= 1 ? null : lost ? "lost" : !ctl ? "unshared" : "alone";
}

function runJobsAlone(jobs: number[][], runRows: (job: Job, r0: number, r1: number) => unknown): void {
  for (const job of jobs) runRows(job, 0, job[ROWS]);
}

function executeSharedPhase(
  words: Int32Array,
  list: Float64Array,
  jobs: number[][],
  threads: number,
  gen: number,
  waitUntil: Control["waitUntil"],
  runRows: (job: Job, r0: number, r1: number) => unknown,
): { ok: boolean; gen: number } {
  // close the previous phase (odd), let every helper still awake leave it, then rewrite the jobs
  Atomics.store(words, GEN, gen + 1);
  if (!waitUntil(ACTIVE, (seen) => seen === 0)) return { ok: false, gen };
  let total = 0;
  words[JOBS] = jobs.length;
  jobs.forEach((job, i) => {
    const at = i * JOB, rows = job[ROWS];
    // T159: a prompt's chunks in fours of rows, the tiles of matmul_q8r_tile; T620: in the rows of its kind's tile
    // (a row at a time for every other kind)
    const quad = job[COUNT] > 1 ? TILE_ROWS[job[0]] : 1;
    const size = quad * Math.ceil(rows / (threads * CHUNKS_PER_THREAD * quad));
    list.set(job, at);
    list[at + SIZE] = size;
    list[at + FIRST] = total;
    total += Math.ceil(rows / size);
  });
  words[TOTAL] = total;
  Atomics.store(words, COUNTER, 0);
  Atomics.store(words, FINISHED, 0);
  const nextGen = gen + 2;
  Atomics.store(words, GEN, nextGen);
  // wake helpers 1.. by name, no more than there are chunks for them and no more than this many threads
  for (let h = 1, wake = Math.min(threads - 1, total - 1); h <= wake; h++) {
    Atomics.store(words, WAKE + h, nextGen);
    Atomics.notify(words, WAKE + h, 1);
  }
  for (let c = Atomics.add(words, COUNTER, 1); c < total; c = Atomics.add(words, COUNTER, 1)) {
    let j = jobs.length - 1;
    while (list[j * JOB + FIRST] > c) j--;
    const at = j * JOB, size = list[at + SIZE], r0 = (c - list[at + FIRST]) * size;
    runRows(jobs[j], r0, Math.min(r0 + size, jobs[j][ROWS]));
    Atomics.add(words, FINISHED, 1);
  }
  return { ok: waitUntil(FINISHED, (seen) => seen === total), gen: nextGen };
}

function stopHelperPool(state: ThreadPoolState): void {
  // (a shared memory's: stop() asks for it there alone, and giveUp() where a helper ran)
  const words = state.ctl;
  if (!words) throw new Error("thread pool control not initialized");
  state.stops += 1;
  Atomics.store(words, QUIT, 1);
  for (let h = 1; h <= state.helpers.length; h++) {
    Atomics.add(words, WAKE + h, 2);
    Atomics.notify(words, WAKE + h);
  }
  // QUIT stays set until the next ensureHelpers(): a helper that wakes late must still see it
  state.helpers.splice(0).forEach((helper) => helper.terminate?.());
  state.threads = 1;
}

function giveUpPool(state: ThreadPoolState): void {
  state.lost = true;
  console.warn("forward.js: a software thread stopped in the middle of its work; this model goes on with one thread");
  stopHelperPool(state);
  state.search = null;
  state.chosen = 1;
}

function ensureHelpers(state: ThreadPoolState, n: number): Promise<Short | null> {
  if (state.helpers.length >= n - 1) return Promise.resolve(state.lost ? "lost" : null);
  const since = state.stops;
  const run = async (): Promise<Short | null> => {
    if (state.lost || state.stops !== since) return state.lost ? "lost" : "letGo";  // T120: none again after a helper stopped under this engine
    if (state.ctl && state.helpers.length < n - 1 && state.helpers.length === 0) Atomics.store(state.ctl, QUIT, 0);  // after stopThreads(): a fresh start
    while (state.helpers.length < n - 1) {
      if (!state.spawn) throw new Error("thread spawn callback missing");
      const helper = await state.spawn({
        memory: state.memory,
        wide: state.wide,
        plain: state.kernels.plain,
        relaxed: state.kernels.relaxed,
        blocks: state.kernels.blocks ?? null,
        share: state.helpers.length + 1,
      });
      if (state.lost || state.stops !== since) {
        helper.terminate?.();
        return state.lost ? "lost" : "letGo";
      }
      state.helpers.push(helper);
    }
    return null;
  };
  const { spawning } = state;
  const task = spawning ? spawning.catch(() => null).then(run) : run();
  state.spawning = task;
  const clear = () => { if (state.spawning === task) state.spawning = null; };
  task.then(clear, clear);
  return task;
}

function finishSearch(state: ThreadPoolState): void {
  state.chosen = state.lost ? 1 : state.search ? state.search.best : state.threads;
  state.threads = state.chosen;
  state.unchecked = !state.lost && Boolean(state.search?.whileGpu);  // T223: searched again once the GPU is ready, and remembered then
  state.search = null;
  // one thread after a give-up says nothing about the device: the page would start with it next time (the review of T120)
  if (!state.lost && !state.unchecked) state.onChosen?.(state.chosen);
}

// the candidate was not faster than the best, or there is no count there: the next one, or the end (T239: a quarter
// after half; then twice as many, where the best is still the count the search began from)
function passSearchCandidate(state: ThreadPoolState): void {
  const cur = state.search;
  if (!cur) return finishSearch(state);
  if (cur.direction === "down" && !cur.far) cur.far = true;
  else if (cur.direction === "down" && !cur.moved) cur.direction = "up";
  else return finishSearch(state);
  pickNextCandidate(state);
}

function pickNextCandidate(state: ThreadPoolState): void {
  const cur = state.search;
  if (state.lost || !cur) return finishSearch(state);
  const { best, direction, far } = cur;
  const candidate = direction === "down" ? Math.floor(best / (far ? 4 : 2)) : best * 2;
  if (candidate < 1) return passSearchCandidate(state);
  cur.candidate = candidate;
  cur.times = { [best]: [], [candidate]: [] };
  cur.step = 0;
  if (state.helpers.length < candidate - 1) {
    cur.waiting = true;
    ensureHelpers(state, candidate).then((why) => {
      if (state.search !== cur) return;
      if (!why) cur.waiting = false;
      else finishSearch(state);
    }, (error) => {
      if (state.search !== cur) return;
      // (T380.2: said. forward.ts's parts do not read failure.ts, so the caught value in its own words)
      console.warn(`threads: a software thread did not start (${String(error)}): the search ends at ${best}`);
      finishSearch(state);
    });
  }
}

function beginThreadSearch(state: ThreadPoolState, from: number): void {
  state.search = {
    best: Math.max(1, from),
    direction: from > 1 ? "down" : "up",
    moved: false,
    far: false,
    candidate: 0,
    times: null,
    step: 0,
    waiting: false,
    whileGpu: false,
  };
  pickNextCandidate(state);
}

// the count for the next token, and whether it is timed
function tokenCountForSearch(lost: boolean, search: Search | null, threads: number): [number, boolean] {
  if (lost) return [1, false];
  if (!search || search.waiting) return [search ? search.best : threads, false];
  const order = [search.best, search.candidate, search.candidate, search.best];
  const block = Math.floor(search.step / (BLOCK + 1)), inBlock = search.step % (BLOCK + 1);
  return [order[block], inBlock > 0];
}

function recordSearchToken(state: ThreadPoolState, count: number, milliseconds: number, timed: boolean): void {
  const cur = state.search;
  if (!cur || cur.waiting || !cur.times) return;
  const times = cur.times;
  if (timed) {
    times[count].push(milliseconds);
    if (state.gpuGettingReady()) cur.whileGpu = true;
  }
  cur.step += 1;
  if (cur.step < 4 * (BLOCK + 1)) return;
  const { best, candidate, whileGpu } = cur;
  const bestMs = lowerMedian(times[best]), candidateMs = lowerMedian(times[candidate]);
  const faster = candidateMs < bestMs * BETTER;
  state.searchLog.push({ best, candidate, times, faster, whileGpu });
  // T114: every verdict, so that a device's choice can be followed afterwards (the page writes it to the console)
  const onCompared = state.onCompared;
  onCompared?.({ best, candidate, bestMs, candidateMs, faster, whileGpu, tokens: times[best].length + times[candidate].length });
  if (!faster) return passSearchCandidate(state);
  Object.assign(cur, { best: candidate, moved: true, far: false });
  pickNextCandidate(state);
}

/** T349: the phases and the software threads of one engine (createForward(), which hands in what they read of it):
 * phase(jobs) shares a phase's rows out among the threads in use and waits for them (T93, T120), and the search finds
 * how many to use (T199, T223, T239, T240).
 * T378.1: the state here (the count in use, the search, what a visit remembers) has this one owner. The rest of the
 * engine tells it what happened, by functions named for that (use, find, generationBegan, tokenBegan and tokenEnded,
 * stop), and reads four things of it (count, lost, searching, short); nothing outside assigns a variable of it. The engine
 * takes the functions out by name once (phase() and tokenBegan() are a token's path: plain calls of closures).
 * spawn: left out where no software thread is ever to run (a memory that is not shared has none either; the engine
 * leaves it out where the model is on the GPU alone, T156). gpuGettingReady(): whether the GPU's side is still getting
 * ready, which is made after this.
 * T378.2: kernels: the two a thread is started with ({ plain, relaxed }, relaxed null where the model does not run on
 * it): the part knows nothing of the plan. control: the control area (control.ts), which is the engine's and the GPU's
 * side's as well. */
export function softwareThreads({ memory, wide, kernels, spawn, control, runRows, gpuGettingReady }: {
  memory: WebAssembly.Memory; wide: boolean; kernels: ThreadKernels; spawn: Spawn | null | undefined;
  control: Control; runRows: (job: Job, r0: number, r1: number) => unknown; gpuGettingReady: () => boolean }) {
  const { ctl, waitUntil } = control;
  const shared = ctl ? spawn : null;
  const state: ThreadPoolState = {
    memory,
    wide,
    kernels: { plain: kernels.plain, relaxed: kernels.relaxed, blocks: kernels.blocks },
    spawn,
    ctl,
    waitUntil,
    runRows,
    gpuGettingReady,
    shared,
    table: shared ? new Float64Array(memory.buffer, JOB_TABLE, BATCH * JOB) : null,
    helpers: [],
    searchLog: [],
    threads: 1,
    gen: 0,
    short: null,
    lost: false,
    search: null,
    chosen: 0,
    generations: 0,
    recheckEvery: 0,
    onChosen: null,
    onCompared: null,
    unchecked: false,
    stops: 0,
    spawning: null,
    turn: null,
  };
  const mayRecheck = () => !state.search && state.chosen && state.recheckEvery && !state.gpuGettingReady();

  function phase(jobs: number[][]) {
    if (state.threads <= 1) return runJobsAlone(jobs, state.runRows);
    const words = state.ctl, list = state.table;
    if (!words || !list) throw new Error("thread pool not initialized");
    const result = executeSharedPhase(words, list, jobs, state.threads, state.gen, state.waitUntil, state.runRows);
    state.gen = result.gen;
    if (!result.ok) {
      giveUpPool(state);
      runJobsAlone(jobs, state.runRows);
    }
  }

  /** n threads from the next token on, with no search: the helpers that are missing are started. Resolves to the count
   * in use: 1 where there are no software threads here, or one stopped under this engine (T120) */
  async function use(n: number) {
    state.short = null;
    if (!state.shared || state.lost) {
      state.short = unavailableReason(n, state.lost, state.ctl);
      return (state.threads = 1);
    }
    state.search = null;
    if ((state.short = await ensureHelpers(state, n))) return (state.threads = 1);
    state.threads = Math.max(1, n);
    return state.threads;
  }

  /** The count is to be found while tokens are written: from a hint, or from a count remembered from an earlier visit,
   * which is searched again from on this visit (T223) and then every recheck generations. chose(count) is told the
   * answer, compared(verdict) every comparison on the way. The helpers of the starting count are started before this
   * resolves (to the count in use), so the first tokens do not wait for them */
  async function find({ from, remembered = 0, recheck = 8, chose, compared }:
    { from: number; remembered?: number; recheck?: number; chose?: (count: number) => void; compared?: (verdict: Compared) => void }) {
    state.short = null;
    if (!state.shared || state.lost) {
      state.short = unavailableReason(Math.max(1, remembered || from), state.lost, state.ctl);
      return 1;
    }
    state.onChosen = chose;
    state.onCompared = compared;
    state.recheckEvery = recheck;
    const start = Math.max(1, remembered || from);
    if ((state.short = await ensureHelpers(state, start))) return (state.threads = 1);
    state.threads = start;
    if (remembered) {
      state.chosen = remembered;
      state.unchecked = true;  // T223: searched again from it on this visit
    } else {
      beginThreadSearch(state, start);
    }
    return state.threads;
  }

  /** the page began a generation: now and then the count in use is checked against its neighbours again (T223: and
   * first on the first generation with no GPU getting ready, where the count is remembered from an earlier visit or
   * was found while the GPU got ready) */
  function generationBegan() {
    state.generations += 1;
    if (mayRecheck() && (state.unchecked || state.generations % state.recheckEvery === 0)) beginThreadSearch(state, state.chosen);
  }

  /** A token is about to run. Whether it is the search's: it then runs on the count the search wants next, and the
   * caller times it and says tokenEnded(its milliseconds). T240: the search the count in use is owed begins here. Only
   * the tokens that make logits are the search's */
  function tokenBegan(needLogits: boolean) {
    if (state.unchecked && state.generations && mayRecheck()) beginThreadSearch(state, state.chosen);
    if (!state.search || !needLogits) return false;
    state.turn = tokenCountForSearch(state.lost, state.search, state.threads);
    state.threads = state.turn[0];
    return true;
  }

  /** the token tokenBegan() said was the search's took this long: counted, and the count in use is the best so far
   * again (or what the search ended on). Nothing where no such token began */
  function tokenEnded(milliseconds: number) {
    if (!state.turn) return;
    const [count, timed] = state.turn;
    state.turn = null;
    recordSearchToken(state, count, milliseconds, timed);
    if (state.search) state.threads = state.search.best;
  }

  /** the helper threads end; the engine runs on its own again */
  function stop() {
    if (state.shared) stopHelperPool(state);
  }

  return {
    phase, searchLog: state.searchLog, use, find, generationBegan, tokenBegan, tokenEnded, stop,
    get count() { return state.threads; },
    get lost() { return state.lost; },
    get searching() { return state.search !== null; },
    /** T661: why the count last asked for is not the count in use (Short), or null where it is, or none was asked */
    get short() { return state.short; },
  };
}
// (T368.4) what the rest of an engine has of its software threads
export type Threads = ReturnType<typeof softwareThreads>;
