import type { FromGpu, Opened, Started, ToGpu } from "../contracts/gpu/protocol.ts";
import { bindLayers, grow, prepare, timeBlocks } from "./block.ts";
// The model going onto the GPU and leaving it: open() and take() (T156: a model on the GPU alone, its layers written as
// the checkpoint comes), start() (the weights, the forms chosen, "ready" or "unusable"), stop().
// (T352: a module of the model's GPU worker, gpu.ts, which a bundler links it into: T367.3; hardened in T1819)
import { clock, describe, end, handed, lost, model, openDevice, stopAsked, stopping, unusable, whyOf, within } from "./device.ts";
import { chooseAttention, chooseMatrices, formsSaid } from "./forms.ts";
import { formatGpuScopeError } from "./pipeline-cache.ts";
import { chooseTokens, tokensSaid } from "./tokenforms.ts";
import { routed, tablesOn, unwritten, upload, uploadLayers, uploadRest } from "./weights.ts";

// T368.6: a stretch of the checkpoint as it is posted (gpu.ts hands it on)
type Stretch = Extract<ToGpu, { type: "weights" }>;

const isPositiveSafeInt = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 1;

const isNonNegativeSafeInt = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

function validateStartedPlan(plan: Started): string | null {
  if (!plan || typeof plan !== "object") return "invalid GPU start plan";
  if (!isPositiveSafeInt(plan.dim)) return `invalid plan.dim (${String(plan.dim)})`;
  if (!isPositiveSafeInt(plan.hidden)) return `invalid plan.hidden (${String(plan.hidden)})`;
  if (!isPositiveSafeInt(plan.layers)) return `invalid plan.layers (${String(plan.layers)})`;
  if (!isPositiveSafeInt(plan.heads)) return `invalid plan.heads (${String(plan.heads)})`;
  if (!isPositiveSafeInt(plan.kvHeads)) return `invalid plan.kvHeads (${String(plan.kvHeads)})`;
  if (plan.kvHeads > plan.heads || plan.heads % plan.kvHeads !== 0) {
    return `incompatible plan.heads (${plan.heads}) and plan.kvHeads (${plan.kvHeads})`;
  }
  if (!isPositiveSafeInt(plan.headSize)) return `invalid plan.headSize (${String(plan.headSize)})`;
  if (!isPositiveSafeInt(plan.seqLen)) return `invalid plan.seqLen (${String(plan.seqLen)})`;
  if (!isPositiveSafeInt(plan.kvStart)) return `invalid plan.kvStart (${String(plan.kvStart)})`;
  if (!isPositiveSafeInt(plan.batch)) return `invalid plan.batch (${String(plan.batch)})`;
  if (typeof plan.eps !== "number" || !Number.isFinite(plan.eps) || plan.eps < 0) {
    return `invalid plan.eps (${String(plan.eps)})`;
  }
  return null;
}

let starting = false;

// ---- T156: a model on the GPU alone. open() makes the device and every buffer of the layers' matrices before a byte
// of them comes (plan: src/runtime/forward/alone.ts's gpuOnlyPlan(): each matrix's rows and length, and where a layer's values and scales
// start in the checkpoint; the layers are joined for a token, as a model on the GPU alone always runs its steps here),
// and take() writes each stretch of them to its buffer as the worker posts it (routes: [start, end) in the checkpoint,
// the buffer and the offset in it). flow[0] counts the bytes on the GPU (the worker waits on it: a disk read faster
// than the GPU takes it would pile up in the messages). What comes before the buffers are made waits (backlog). A
// failure (no adapter, a buffer the device refused) takes the rest as if written, and start() says it
let opening: Promise<void> | null = null;
let opened = false;
let failure: string | null = null;
let flow: BigInt64Array | null = null;
// the bytes that open() put up, for start() to say with the rest
let openedBytes = 0;
const backlog: Stretch[] = [];

function notifyFlow(count: bigint): void {
  if (!flow || flow.length < 1) return;
  Atomics.add(flow, 0, count);
  Atomics.notify(flow, 0);
}

// (T642.4: now, the clock of the record openDevice() makes here: a check's where one hands it)
function open(plan: Opened, shared: SharedArrayBuffer, now = clock) {
  opened = false;
  failure = null;
  openedBytes = 0;
  backlog.length = 0;
  if (!(shared instanceof SharedArrayBuffer) || shared.byteLength < 8 || shared.byteLength % 8 !== 0) {
    flow = null;
    failure = "invalid GPU flow SharedArrayBuffer";
    opened = true;
    opening = Promise.resolve();
    return;
  }
  flow = new BigInt64Array(shared);
  if (!plan || typeof plan !== "object" || !isPositiveSafeInt(plan.layers)) {
    failure = "invalid GPU open plan";
    opened = true;
    opening = Promise.resolve();
    return;
  }
  starting = true;
  opening = (async () => {
    try {
      if (
        !(await openDevice(
          { ...plan, tokens: true },
          (reason) => {
            failure = reason;
          },
          now,
        ))
      ) {
        failure ??= "the GPU's worker was stopped";
        return;
      }
      if (!model) {
        failure ??= "the GPU's worker was stopped";
        return;
      }
      openedBytes = await uploadLayers(model);
      // T210: the tables too, which nothing holds in the shared memory either (T626: as this plan says, which start()'s has not)
      openedBytes += tablesOn(model, plan.tables);
      if (stopping) failure ??= "the GPU's worker was stopped";
    } catch (error) {
      failure = whyOf(error);
    } finally {
      opened = true;
      starting = startAsked; // (a start() waiting on this is still starting)
      for (const data of backlog.splice(0)) take(data);
      if (stopping) end();
    }
  })();
}

// the bytes at offset of the checkpoint (bytes: a Uint8Array of their own) onto the buffers whose routes they fall in
// (weights.ts's routed()), and flow[0] counted once the GPU has them
function take(data: Stretch) {
  if (!opened) return void backlog.push(data);
  if (!data || typeof data !== "object" || !(data.bytes instanceof Uint8Array)) {
    failure ??= "invalid GPU weight stretch";
    return;
  }
  const { offset, bytes } = data;
  if (!failure) {
    if (!isNonNegativeSafeInt(offset)) {
      failure = `invalid weight stretch offset (${String(offset)})`;
    } else {
      try {
        if (!model) failure = "the GPU's worker has no model";
        else routed(model, offset, bytes);
      } catch (error) {
        failure = whyOf(error);
      }
    }
  }
  const count = BigInt(bytes.length);
  let notified = false;
  const done = () => {
    if (notified) return;
    notified = true;
    notifyFlow(count);
  };
  if (failure || !model) {
    done();
  } else {
    try {
      model.device.queue.onSubmittedWorkDone().then(done, done);
    } catch (_err) {
      done();
    }
  }
}

let startAsked = false;
// (T642.4: now, the clock of its seconds and of the record openDevice() makes here: a check's where one hands it)
async function start(memory: WebAssembly.Memory, plan: Started, now = clock) {
  const began = now();
  starting = startAsked = true;
  try {
    let bytes: number;
    if (plan.direct) {
      // T156: opened before the checkpoint came, its layers written as they came (the worker waited for the last)
      await opening;
      if (failure && !stopping) return unusable(`the layers did not go up to the GPU (${failure})`);
      if (stopping || !model) return end();
      if (unwritten(model)) return unusable("the layers' bytes did not all come to the GPU");
      const planIssue = validateStartedPlan(plan);
      if (planIssue) return unusable(`the GPU plan is invalid (${planIssue})`);
      handed(memory, plan);
      bytes = openedBytes + (await uploadRest(model));
    } else {
      if (!(await openDevice(plan, unusable, now))) return;
      const planIssue = validateStartedPlan(plan);
      if (planIssue) return unusable(`the GPU plan is invalid (${planIssue})`);
      handed(memory, plan);
      if (!model) return;
      bytes = await upload(model);
    }
    // (T479: the model's record, made by open() or openDevice() and handed its plan above: a stop in the middle of start()
    // ends it at its next step, not before (stop()), so it is the same record to the end)
    const m = model;
    if (!m) return;
    const { device, adapter, key } = m;
    if (stopping) return end();
    await prepare(m);
    await chooseAttention(m);
    if (stopping) return end();
    await chooseMatrices(m);
    if (stopping) return end();
    bindLayers(m);
    grow(m, Math.max(Math.min(plan.kvStart, plan.seqLen), Math.min(plan.batch, plan.seqLen)));
    await within(device.queue.onSubmittedWorkDone(), "the GPU's work");
    const invalid = await device.popErrorScope();
    const full = await device.popErrorScope();
    if (stopping) return end();
    const diag = formatGpuScopeError("layer upload & startup", invalid, full);
    if (diag) return unusable(`the GPU did not take the layers (${diag})`);
    // (not for the page's tests: SwiftShader took more than STEP_MS to time Llama 3.2 1B's shaders, T147 in CI)
    const blocks = plan.force.quick ? [] : await within(timeBlocks(m), "timing a block");
    if (stopping) return end();
    // T152: a token and the ones after it, where the model's layers were put up for them (tokensLayout). What fails
    // here leaves the tokens on the CPU and the prompts on the GPU
    // (why not: the layers could not be joined for a token as they went up, or no form of a token is right here)
    let tokensWhy = m.weights.unjoined;
    if (plan.tokens && !tokensWhy) {
      try {
        await chooseTokens(m);
      } catch (error) {
        tokensWhy = whyOf(error);
      }
      if (stopping) return end();
    }
    if (lost) return unusable(lost);
    const elapsedSeconds = Math.max(0, (now() - began) / 1000);
    postMessage({
      type: "ready",
      adapter: describe(adapter),
      key,
      bytes,
      seconds: elapsedSeconds,
      ...formsSaid(m),
      blocks,
      tokens: tokensSaid(m),
      tokensWhy: plan.tokens ? (tokensWhy ?? null) : undefined,
    } satisfies FromGpu);
  } catch (error) {
    if (stopping) end();
    else unusable(whyOf(error));
  } finally {
    starting = false;
    startAsked = false;
    if (stopping && model) end();
  }
}

function stop() {
  stopAsked();
  if (!starting) {
    for (const data of backlog.splice(0)) {
      if (data && data.bytes instanceof Uint8Array) {
        notifyFlow(BigInt(data.bytes.length));
      }
    }
    end(); // else start() ends at its next step
  }
}

export { open, take, start, stop };
