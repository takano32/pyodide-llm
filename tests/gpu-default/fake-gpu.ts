// gpu-default/fake-gpu.ts (T742): fake GPU worker split from tests/gpu/gpu-default-check.ts.
// T243: the keys and values the made-up GPU writes back where it is asked to (line.kv), as float16 bits: of part (the
// keys of every layer, then the values), of the t-th position of the request, the i-th of a position. Finite numbers
// all: of a size a key has, and every so often the largest half, of either sign, zeros, subnormals and the smallest
// normal (none of which is to be taken for a NaN or an infinity)
export const madeUpHalf = (part: number, t: number, i: number) => {
  const n = part * 131 + t * 17 + i;
  if (n % 29 === 0) return [0x7bff, 0xfbff, 0x0000, 0x8000, 0x0001, 0x83ff, 0x7800, 0x0400][(n / 29) % 8];
  return (n & 1 ? 0x8000 : 0) | ((12 + (n % 5)) << 10) | ((n * 37) & 0x3ff);
};
// the made-up GPU: ready with the times of a block of 16 and of 64 on its line (fixed + a token), then each block a
// sleep of that long and the answer
export const FAKE = `
const { parentPort, workerData: line } = require("node:worker_threads");
let ctl, words, ids, most, blocks = 0, requests = 0, asked = 0, held = null, memory, plan;
// T243: the keys and values of count positions into the staging place ([keys, values][layer][plan.batch positions], in
// float16, as gpu.js writes them back), where line.kv asks for them (zeros where it does not); and in the kv.at-th request of kv.request (a
// "prompt"'s block, or "tokens"), kv.bad: its bits in one of them (side 0 a key, 1 a value; layer, token, column: 0 the
// first, 1 the last). kv.stale: bad halves (this one, and -inf) in the positions after those of the request; kv.stopAfter:
// a request for steps that stops after that many (a stop token: fewer ids than asked for)
export const madeUpHalf = ${madeUpHalf.toString()};
const kvAsked = { prompt: 0, tokens: 0 };
const writeBack = (request, count) => {
  const row = plan.kvHeads * plan.headSize, H = new Uint16Array(memory.buffer, plan.staging, 2 * plan.layers * plan.batch * row);
  // (zeros where not asked: the staging place is in a memory the engines before this one wrote other things into,
  // which forward.js would now read as the keys and values of this request)
  for (let part = 0; part < 2 * plan.layers; part++) {
    for (let t = 0; t < count; t++) for (let i = 0; i < row; i++) H[(part * plan.batch + t) * row + i] = line.kv ? madeUpHalf(part, t, i) : 0;
  }
  if (!line.kv) return;
  // (T243's review: the positions after the request's, which the GPU's read-back buffer still holds from before, hold bad
  // halves where line.kv.stale says so: a look at them is none of forward.js's business, the request did not write them)
  if (line.kv.stale !== undefined) {
    for (let part = 0; part < 2 * plan.layers; part++) {
      for (let t = count; t < plan.batch; t++) for (let i = 0; i < row; i++) H[(part * plan.batch + t) * row + i] = (part + t + i) & 1 ? line.kv.stale : 0xfc00;
    }
  }
  const bad = line.kv.request === request && ++kvAsked[request] === line.kv.at ? line.kv.bad : null;
  if (bad) H[((bad.side * plan.layers + (bad.layer ? plan.layers - 1 : 0)) * plan.batch + (bad.token ? count - 1 : 0)) * row + (bad.column ? row - 1 : 0)] = bad.bits;
};
const nap = new Int32Array(new SharedArrayBuffer(4)), ms = (n) => line.fixed + line.perToken * n;
parentPort.on("message", (data) => {
  if (data.type === "start") {
    ctl = new Int32Array(data.memory.buffer, 0, 2048);
    ({ memory, plan } = data);
    words = data.plan.words;
    most = data.plan.tokens?.most;
    // T152: where forward.js asked for the steps and the line has a cost of a step
    ids = data.plan.tokens && line.step !== undefined ? new Int32Array(data.memory.buffer, data.plan.tokens.ids, 2 + data.plan.tokens.most) : null;
    const ready = { type: "ready", adapter: "made up", key: "k", bytes: 1, seconds: 0, form: "made up", attention: "made up",
      forms: [], remembered: false, blocks: [{ count: 16, ms: ms(16) }, { count: 64, ms: ms(64) }],
      ...(ids ? { tokens: { form: "made up", ms: line.step, forms: [] } } : {}) };
    // T223: a GPU that gets ready only when the test says so ({ type: "go" }, sent to this worker alone)
    if (line.readyOnGo) held = ready;
    else parentPort.postMessage(ready);
  } else if (data.type === "go") {
    parentPort.postMessage(held);
  } else if (data.type === "prompt") {
    Atomics.wait(nap, 0, 0, ms(data.count));
    if (Atomics.load(ctl, words.wanted) !== data.serial) return;
    const fail = Boolean(line.failAt) && ++blocks >= line.failAt;  // T184: a GPU that fails on its failAt-th block
    writeBack("prompt", data.count);
    Atomics.store(ctl, words.failed, fail ? 1 : 0);
    Atomics.store(ctl, words.done, data.serial);
    Atomics.notify(ctl, words.done);
  } else if (data.type === "tokens") {
    // T152: count steps of a made-up generation: each id the one after the token fed
    Atomics.wait(nap, 0, 0, line.step * data.count);
    if (Atomics.load(ctl, words.wanted) !== data.serial) return;
    // (T152: what Python hands over, as a step on the GPU takes it: a random number a step where sampled, the end of
    // the history and its length, the settings)
    const odd = data.randoms.length !== (data.settings.temperature ? data.count : 0) || data.history.length > 64 ||
      data.length < data.history.length || data.history.at(-1) !== data.token || !Array.isArray(data.settings.stops);
    const fail = odd || (Boolean(line.failTokensAt) && ++requests >= line.failTokensAt);
    asked++;
    // T219: a GPU whose outsideAt-th request samples outsideId (-1, SAMPLE's NONE, or one past the vocabulary) last
    const outside = Boolean(line.outsideAt) && asked === line.outsideAt;
    // T219 (2): a GPU whose refuseAt-th request's sampler refused the step after refuseAfter sampled ones (its logits
    // not finite): the State's not_finite word after the ids
    const refuse = Boolean(line.refuseAt) && asked === line.refuseAt, sampled = refuse ? line.refuseAfter : Math.min(data.count, line.kv?.stopAfter ?? data.count);
    ids[0] = sampled;
    for (let i = 0; i < sampled; i++) ids[1 + i] = outside && i === data.count - 1 ? line.outsideId : data.token + 1 + i;
    ids[1 + most] = refuse ? 1 : 0;
    writeBack("tokens", sampled);
    // T349's review: where the request says the engine's cache is (T261.4.2: each layer's place, forward/gpuside.js
    // reads them off forward/engine.js's held at the moment), and whether the halves the earlier blocks wrote back are
    // there: a cache that grew moves its values and changes its capacity, and an old address would read the wrong ones
    if (line.kv?.probe && data.cache) {
      const H = new Uint16Array(memory.buffer), row = data.cache.half ? data.cache.places[0].row / 2 : NaN, last = data.pos - 1, L = plan.layers;
      const at = (side, l, p, i) => data.cache.places[l][side] / 2 + p * row + i;
      const right = [[0, 0], [L - 1, last], [L - 1, 256]].every(([l, p]) => [0, 1, row - 1].every((i) =>
        H[at("keys", l, p, i)] === madeUpHalf(l, p % 64, i) && H[at("values", l, p, i)] === madeUpHalf(L + l, p % 64, i)));
      const places = data.cache.places, capacity = L > 1 ? (places[1].keys - places[0].keys) / places[0].row : NaN;
      parentPort.postMessage({ type: "probe", right, capacity });
    }
    Atomics.store(ctl, words.failed, fail ? 1 : 0);
    Atomics.store(ctl, words.done, data.serial);
    Atomics.notify(ctl, words.done);
  } else if (data.type === "stop") {
    // T205: as gpu.js's end(): { type: "ended" } once its device is let go (endAfter ms: a slow let-go; never: a worker
    // that hangs in a compilation), then the worker ends
    if (line.endAfter === Infinity) return;
    setTimeout(() => {
      parentPort.postMessage({ type: "ended" });
      parentPort.close();
    }, line.endAfter ?? 0);
  }
});`;
// (T495: a worker_threads Worker of the made-up GPU, with the face a browser's Worker shows createForward()'s gpu)
export const faced = (fake: { postMessage(data: unknown): void; on(event: string, listener: (arg: any) => void): void; terminate(): Promise<number> | void }) => ({ postMessage: (data: unknown) => fake.postMessage(data), set onmessage(f: (e: { data: unknown }) => void) { fake.on("message", (data: unknown) => f({ data })); },
  set onerror(f: (e: { message: string }) => void) { fake.on("error", (error: Error) => f({ message: error.message })); }, terminate: () => fake.terminate() });

