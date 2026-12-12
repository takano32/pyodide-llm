// helper.ts (T93, stage 2, hardened in T1770): a thread that takes chunks of rows of the matrix multiplications that forward.ts hands
// out, on the same shared WebAssembly memory. It holds no weights of its own: they are in the shared memory. A module
// Web Worker and nothing else (T367.5: Node's tests give it a worker's `self` first, tests/lib/helper-node.ts, and run
// this file as it is, or as a build wrote it).
//
// The coordinator (forward.ts, in the model's worker) publishes a phase in the control area at the start of the
// memory (jobs.ts has its layout). A helper sleeps on its own word with Atomics.wait, takes chunks from COUNTER until
// there are none, counts them in FINISHED, and sleeps again. It never spins.
// The one message, { memory, plain, relaxed, share }, is claimed before anything else is awaited: a module worker's
// port opens at the module's first await, and a message that arrives before onmessage is set is lost (the page hung
// on it once, T109).
const started = new Promise<Started>((resolve) => (self.onmessage = (event) => resolve(event.data)));

// what a job is and how its rows are run: jobs.ts, the same file forward.ts reads (linked into both by the bundler)
import { GEN, QUIT, COUNTER, FINISHED, ACTIVE, TOTAL, WAKE, JOBS, JOB, JOB_TABLE, BATCH, ROWS, SIZE, FIRST, CONTROL_BYTES, addressed, runner, warmUp } from "./jobs.ts";

// the one message: the shared memory, the kernels' modules (relaxed: none where the browser has no relaxed SIMD), this
// thread's number among the helpers, and whether the memory is a 64-bit one (T101); blocks (T363.5): the modules of the
// kernels of llama.cpp's blocks, where the model has such rows: this thread's kernels are then the two's together, as
// the coordinator's are
type Started = { memory: WebAssembly.Memory; plain: WebAssembly.Module; relaxed?: WebAssembly.Module | null; share: number; wide?: boolean;
  blocks?: { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null } | null };

const msg = await started;
if (!msg || typeof msg !== "object") {
  throw new Error("helper: startup message must be an object");
}
const { memory, plain, relaxed, share, wide = false, blocks } = msg;
if (!(memory instanceof WebAssembly.Memory)) {
  throw new Error("helper: startup message requires a WebAssembly.Memory");
}
if (memory.buffer.byteLength < CONTROL_BYTES) {
  throw new Error(`helper: memory buffer too small (${memory.buffer.byteLength} < ${CONTROL_BYTES})`);
}
if (!(plain instanceof WebAssembly.Module)) {
  throw new Error("helper: startup message requires a plain WebAssembly.Module");
}
const maxShares = JOBS - WAKE;
if (!Number.isSafeInteger(share) || share < 0 || share >= maxShares) {
  throw new Error(`helper: invalid share index ${share} (expected 0..${maxShares - 1})`);
}
if (relaxed !== undefined && relaxed !== null && !(relaxed instanceof WebAssembly.Module)) {
  throw new Error("helper: relaxed must be a WebAssembly.Module or null");
}
if (blocks !== undefined && blocks !== null) {
  if (!(blocks.plain instanceof WebAssembly.Module)) {
    throw new Error("helper: blocks.plain must be a WebAssembly.Module");
  }
  if (blocks.relaxed !== undefined && blocks.relaxed !== null && !(blocks.relaxed instanceof WebAssembly.Module)) {
    throw new Error("helper: blocks.relaxed must be a WebAssembly.Module or null");
  }
}

const imports = { env: { memory } };
const instance = (module: WebAssembly.Module) => new WebAssembly.Instance(module, imports).exports;
const k = addressed(blocks ? { ...instance(plain), ...instance(blocks.plain) } : instance(plain), wide);
const r = relaxed ? addressed(blocks?.relaxed ? { ...instance(relaxed), ...instance(blocks.relaxed) } : instance(relaxed), wide, true) : null;
const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
const table = new Float64Array(memory.buffer, JOB_TABLE, BATCH * JOB);  // the jobs, in float64 (jobs.ts)
const runRows = runner(k, r, share);
const steal = () => {
  const total = ctl[TOTAL], count = ctl[JOBS];
  if (total <= 0 || count <= 0 || count > BATCH) return;
  for (let c = Atomics.add(ctl, COUNTER, 1); c < total; c = Atomics.add(ctl, COUNTER, 1)) {
    let j = count - 1;
    while (j > 0 && table[j * JOB + FIRST] > c) j--;
    const at = j * JOB, size = table[at + SIZE], r0 = (c - table[at + FIRST]) * size;
    try {
      if (size > 0) runRows(table.subarray(at, at + SIZE), r0, Math.min(r0 + size, table[at + ROWS]));
    } finally {
      if (Atomics.add(ctl, FINISHED, 1) + 1 === total) Atomics.notify(ctl, FINISHED);
    }
  }
};
warmUp(k, r);  // before anyone waits for this thread
self.postMessage("ready");
let gen = Atomics.load(ctl, WAKE + share);
try {
  for (;;) {
    if (Atomics.load(ctl, QUIT)) break;
    Atomics.wait(ctl, WAKE + share, gen);
    gen = Atomics.load(ctl, WAKE + share);
    if (Atomics.load(ctl, QUIT)) break;
    if (gen & 1) continue;  // the coordinator is rewriting the jobs
    Atomics.add(ctl, ACTIVE, 1);
    try {
      if (Atomics.load(ctl, GEN) === gen) steal();
    } finally {
      if (Atomics.sub(ctl, ACTIVE, 1) === 1) Atomics.notify(ctl, ACTIVE);
    }
  }
} finally {
  self.close();
}
