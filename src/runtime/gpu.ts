// gpu.ts (T135, T147, T148; hardened in T1769, T1898): the model page's GPU, in a worker of its own. forward.ts (in the model's worker) makes it
// wherever the worker has WebGPU and the model is one it takes (T148: by default, no option), and hands it the blocks
// of a prompt (up to plan.batch tokens) one at a time that it finds faster here than on the CPU, waiting in
// Atomics.wait for the answer: the model's worker cannot wait for a promise while Python calls forwardMany(), and this
// one can (T94's design; T134's bridge measured 12 to 95 µs a round trip).
//
//   { type: "start", memory, plan }  the layers of the model onto the GPU, read from the shared memory of forward.ts
//                                    (plan: what forward.ts says of them, addresses in that memory). Says
//                                    { type: "progress" } after every step (a layer's weights, a shader compiled,
//                                    checked, timed: STEP_MS each at most, T147), then { type: "ready",
//                                    adapter, key, bytes, seconds, form, attention, forms, remembered, blocks } or
//                                    { type: "unusable", reason }. T148: a fallback adapter (the CPU in the GPU's
//                                    place) is refused before anything is compiled, unless plan.force.fallback
//                                    (tests); plan.remembered ({ key, matrices, attention, tokens, tokenAttention }:
//                                    what the page kept of an earlier visit) spares the timing of the matrices', a
//                                    token's layer's and its attention's shaders where key is this adapter's and the
//                                    shader is still right here; blocks: what a whole block of 16
//                                    and of 64 tokens takes here (forward.ts weighs the GPU against the CPU by it)
//   { type: "prompt", serial, count, pos }
//                                    the rows of count tokens at positions pos, pos + 1, ... (embedded by forward.ts,
//                                    at plan.rows) through every layer, and their keys and values of every layer into
//                                    plan.staging as float16. The answer is in the control area: words.failed, then
//                                    words.done = serial, while words.beat counts up meanwhile; a failure also says
//                                    { type: "failed", reason }. Nothing is written where words.wanted is no longer
//                                    serial: forward.ts gave the request up (T147: a worker that went on late must not
//                                    write into a memory that may hold the next model by then)
//   { type: "tokens", serial, count, pos, from, token, history, length, written, cache, settings, randoms }
//                                    T152: count steps of a generation from token at pos (the forward pass and the
//                                    sampling of each, SAMPLE's), after the keys and values of positions from to pos - 1
//                                    went up from forward.ts's cache; the ids into plan.tokens.ids and the keys and
//                                    values of their positions into plan.staging (gpu/requests.ts's generate()). The answer is
//                                    in the control area as a prompt's. Where plan.tokens asks for it, "ready" says
//                                    tokens ({ form, ms, forms, remembered, attention, attentions }: the layer of a
//                                    token chosen here and its ms a step, T224: the attention of a token chosen here
//                                    and what each came to) or tokensWhy (why they stay on the CPU)
//   { type: "open", plan, flow }     T156 (a model on the GPU alone): the device and a buffer for every piece of every layer's
//                                    matrices before a byte of them has come; { type: "weights", offset, bytes } then writes
//                                    each stretch of the checkpoint to its buffer, and flow[0] counts the bytes on the GPU
//   { type: "keys", serial, count, pos }
//                                    T210: the GPU's own keys and values of count positions into plan.staging (the tests read
//                                    them so: a model on the GPU alone keeps none in the shared memory); answered as a prompt is
//   { type: "stop" }                 every buffer and the device let go, and the worker ends; T205: it says
//                                    { type: "ended" } as it does (so does a start that ends as "unusable")
//
// A block goes as one submission: per layer the RMSNorm, the matrices of q, k and v (each weight read once for the
// block's tokens, by the tiled shader chosen on this device: see chooseMatrices), T153: their biases (Qwen2) and the
// norms of every head of q and k (Qwen3) where the model has them, RoPE with the keys and values into the
// GPU's own cache (float16), the attention (llama.cpp's flash attention with tiles: every token sees the positions up to
// its own), the output matrix added to the residual, the RMSNorm, the gate and the up matrices, SwiGLU, the down matrix
// added. T154: GPT-2 and GPT-NeoX (plan.layerNorm) have LayerNorm with a bias for either norm, a bias after every
// matrix, no gate (the up matrix is w1, then GELU), GPT-2 no RoPE at all (plan.turned 0: its learned positions are in
// the rows forward.ts embeds) and GPT-NeoX RoPE on a part of every head; GPT-NeoX's parallel residual (plan.parallel)
// has the FFN's norm read the layer's input before the output matrix adds to it, into a buffer of its own (xn). The
// last layer stops at its keys and values: nothing of a prompt's token after them is used. Then the block's
// keys and values of every layer are copied out and read back. The activations are float32 (quantized to 8 bits first
// for the packed shaders, as the CPU's matmul_q8 takes them), the weights int8 widened or multiplied as int8. T155:
// int6 weights (T98) are widened to int8 once, as they go onto the GPU; a model in a 64-bit memory (T101) goes as
// one in a 32-bit memory (its addresses are Numbers); a matrix larger than a buffer the device binds, in pieces of rows.
// T232: ternary weights (T230) go up as the checkpoint holds them, two bits a weight and a scale a group of 128, and
// are multiplied by the packed shaders alone (shaders.ts's TERNARY_PACKED: the codes unpacked to int8 where the
// shader loads them); a device without the packed int8 dot keeps such a model on the CPU.
//
// T352: this file is the window of the worker: forward.ts starts it and its messages come here. What it does is the
// modules of gpu/: device.ts (the model's record and what the modules share, the device, buffers), weights.ts (the
// weights onto the GPU), packings.ts (each packing's rows on the GPU), kinds.ts with attention.ts, linear.ts and
// convolution.ts (each kind of layer's shaders, places and steps), forms.ts (the prompt's shaders checked, timed and chosen), block.ts (a block of a prompt),
// tokenattention.ts, tokens.ts and tokenforms.ts (a generated token's attention, its steps, and their forms checked,
// timed and chosen), requests.ts (what forward.ts waits for in the control area) and start.ts (the model going onto
// the GPU and leaving it). Each is a static import: a bundler links them into this worker's file (T367.3),
// and nothing is awaited before the receiver at the end of this file is set. The shaders are linked into it too
// (T367.5): each module takes the names it uses from the parts of shaders/, and the worker fetches nothing after itself.
import type { FromGpu, Opened, Started, ToGpu } from "./contracts/gpu/protocol.ts";
import { generate, keysOf, prompt } from "./gpu/requests.ts";
import { open, start, stop, take } from "./gpu/start.ts";

export type GpuHandlers = {
  open(plan: Opened, flow: SharedArrayBuffer): unknown;
  take(data: Extract<ToGpu, { type: "weights" }>): unknown;
  start(memory: WebAssembly.Memory, plan: Started): unknown;
  prompt(data: Extract<ToGpu, { type: "prompt" }>): unknown;
  generate(data: Extract<ToGpu, { type: "tokens" }>): unknown;
  keysOf(data: Extract<ToGpu, { type: "keys" }>): unknown;
  stop(): unknown;
};

export type MapAsyncGuardResult<T> =
  | { cancelled: false; value: T }
  | { cancelled: true; reason: string };

export type DestroyCancellationGuard = {
  isDestroyed(): boolean;
  pendingCount(): number;
  markDestroyed(reason?: string): void;
  guardCallback<Args extends unknown[], R>(fn: (...args: Args) => R): (...args: Args) => R | undefined;
  guardMapAsync<T>(promise: Promise<T>, onCancel?: (reason: string) => void): Promise<MapAsyncGuardResult<T>>;
};

const DEFAULT_DESTROY_REASON = "GPU device destroyed";

/**
 * T1898: Lifecycle guard that suppresses delayed callbacks and safely cancels
 * pending `mapAsync` promises without unhandled rejections once `device.destroy()` runs.
 */
export function createDestroyCancellationGuard(): DestroyCancellationGuard {
  let destroyed = false;
  let destroyReason = DEFAULT_DESTROY_REASON;
  const pendingCancels = new Set<(reason: string) => void>();

  const invokeCancel = (cb: ((reason: string) => void) | undefined, reason: string): void => {
    if (!cb) return;
    try {
      cb(reason);
    } catch (_err) {
      // Best-effort cancellation callback; never block teardown or mask other cancellations.
    }
  };

  return {
    isDestroyed(): boolean {
      return destroyed;
    },
    pendingCount(): number {
      return pendingCancels.size;
    },
    markDestroyed(reason = DEFAULT_DESTROY_REASON): void {
      if (destroyed) return;
      destroyed = true;
      destroyReason = typeof reason === "string" && reason.trim() ? reason.trim() : DEFAULT_DESTROY_REASON;
      const snapshot = Array.from(pendingCancels);
      pendingCancels.clear();
      for (const cancel of snapshot) {
        invokeCancel(cancel, destroyReason);
      }
    },
    guardCallback<Args extends unknown[], R>(fn: (...args: Args) => R): (...args: Args) => R | undefined {
      if (typeof fn !== "function") {
        throw new Error("guardCallback: expected a callback function");
      }
      return (...args: Args): R | undefined => {
        if (destroyed) return undefined;
        return fn(...args);
      };
    },
    guardMapAsync<T>(promise: Promise<T>, onCancel?: (reason: string) => void): Promise<MapAsyncGuardResult<T>> {
      if (destroyed) {
        // Attach a no-op rejection handler so late mapAsync AbortErrors never go unhandled.
        Promise.resolve(promise).then(
          () => {},
          () => {},
        );
        invokeCancel(onCancel, destroyReason);
        return Promise.resolve({ cancelled: true, reason: destroyReason });
      }
      return new Promise<MapAsyncGuardResult<T>>((resolve, reject) => {
        let settled = false;
        const cancel = (reason: string): void => {
          if (settled) return;
          settled = true;
          pendingCancels.delete(cancel);
          invokeCancel(onCancel, reason);
          resolve({ cancelled: true, reason });
        };
        pendingCancels.add(cancel);
        Promise.resolve(promise).then(
          (value) => {
            pendingCancels.delete(cancel);
            if (settled) return;
            if (destroyed) {
              cancel(destroyReason);
              return;
            }
            settled = true;
            resolve({ cancelled: false, value });
          },
          (error) => {
            pendingCancels.delete(cancel);
            if (settled) return;
            if (destroyed) {
              cancel(destroyReason);
              return;
            }
            settled = true;
            reject(error);
          },
        );
      });
    },
  };
}

/**
 * Mark `guard` destroyed before invoking `device.destroy()` so synchronous
 * callbacks and pending `mapAsync` rejections triggered during teardown are
 * cleanly suppressed without unhandled rejections.
 */
export function destroyDeviceSafely(
  device: { destroy(): void } | null | undefined,
  guard: DestroyCancellationGuard,
  reason = DEFAULT_DESTROY_REASON,
): void {
  guard.markDestroyed(reason);
  if (!device || typeof device.destroy !== "function") return;
  try {
    device.destroy();
  } catch (_err) {
    // Device may already be lost/destroyed; teardown remains idempotent.
  }
}

const formatReason = (error: unknown): string => {
  const text = error instanceof Error ? error.message : String(error);
  return text.trim() || "GPU worker dispatch error";
};

const defaultReportFailure = (reason: string): void => {
  if (typeof postMessage !== "function") return;
  try {
    postMessage({ type: "failed", reason } satisfies FromGpu);
  } catch (_err) {
    // Worker channel is already closed; nothing more to report.
  }
};

const isNonNullObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

const isNonNegativeSafeInt = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

export function createGpuDispatcher(
  handlers: GpuHandlers = { open, take, start, prompt, generate, keysOf, stop },
  reportFailure: (reason: string) => void = defaultReportFailure,
  guard?: DestroyCancellationGuard,
) {
  let stopped = false;

  const observe = (result: unknown, isStop = false): void => {
    if (isNonNullObject(result) && typeof result.catch === "function") {
      Promise.resolve(result).catch((err) => {
        if (!isStop && (stopped || guard?.isDestroyed())) return;
        reportFailure(formatReason(err));
      });
    }
  };

  return (data: ToGpu | null | undefined): boolean => {
    if (stopped || guard?.isDestroyed()) return false;
    if (!isNonNullObject(data) || typeof data.type !== "string") {
      reportFailure("Malformed GPU worker message");
      return false;
    }
    const messageType = data.type;
    try {
      if (data.type === "open") {
        if (!isNonNullObject(data.plan) || !isNonNullObject(data.flow)) {
          reportFailure("Invalid GPU 'open' message payload");
          return false;
        }
        observe(handlers.open(data.plan, data.flow));
        return true;
      }
      if (data.type === "weights") {
        if (!isNonNegativeSafeInt(data.offset) || !isNonNullObject(data.bytes)) {
          reportFailure("Invalid GPU 'weights' message payload");
          return false;
        }
        observe(handlers.take(data));
        return true;
      }
      if (data.type === "start") {
        if (!isNonNullObject(data.memory) || !isNonNullObject(data.plan)) {
          reportFailure("Invalid GPU 'start' message payload");
          return false;
        }
        observe(handlers.start(data.memory, data.plan));
        return true;
      }
      if (data.type === "prompt") {
        if (!isNonNegativeSafeInt(data.serial)) {
          reportFailure("Invalid GPU 'prompt' message payload");
          return false;
        }
        observe(handlers.prompt(data));
        return true;
      }
      if (data.type === "tokens") {
        if (!isNonNegativeSafeInt(data.serial)) {
          reportFailure("Invalid GPU 'tokens' message payload");
          return false;
        }
        observe(handlers.generate(data));
        return true;
      }
      if (data.type === "keys") {
        if (!isNonNegativeSafeInt(data.serial)) {
          reportFailure("Invalid GPU 'keys' message payload");
          return false;
        }
        observe(handlers.keysOf(data));
        return true;
      }
      if (data.type === "stop") {
        stopped = true;
        guard?.markDestroyed("GPU worker stopped");
        observe(handlers.stop(), true);
        return true;
      }
      reportFailure(`Unknown GPU worker message type: ${messageType}`);
      return false;
    } catch (err) {
      reportFailure(formatReason(err));
      return false;
    }
  };
}

const dispatch = createGpuDispatcher();

onmessage = ({ data }: MessageEvent<ToGpu>) => {
  dispatch(data);
};
