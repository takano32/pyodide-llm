// gpu-part/alone.ts (T742): split from tests/gpu/gpu-part-check.ts.
import { BATCH, CONTROL_BYTES, GPU_BEAT, GPU_BLOCK, GPU_DONE, GPU_RECHECK, GPU_TOKENS, GPU_WANTED, OUTSIDE_VOCABULARY, PROMPTS_UNTIMED, SHAPE, STAGING, STOPS_MOST, TOKEN_RECHECK, WEIGHTS, assert, controlArea, cpuStep, feed, halfToFloat, made, requests, said, sides, step, tick, tokensOf } from "./shared.ts";

export async function run_alone() {
// ---- the steps of a generation
{
  const { part, beside } = made();
  beside.ready();
  said();
  assert.equal(part.tokenBlock(), 0, "no step on the GPU before the CPU's is timed");
  assert.equal(part.cpuStepBegan(false), false, "a token without logits is no step");
  // T456: an end with no step begun (as the threads' tokenEnded()), and the end after a token without logits: not timed
  part.cpuStepEnded(5);
  part.cpuStepEnded(5);
  assert.equal(part.tokenBlock(), 0, "T456: ends of steps that did not begin are not the CPU's times");
  beside.cpuMs = 5;
  assert.deepEqual([cpuStep(part, beside), part.tokenBlock(), cpuStep(part, beside), part.tokenBlock()], [true, 0, true, GPU_TOKENS], "two steps of the CPU timed, and the GPU's are faster");
  part.generationBegan();
  assert.deepEqual([said(), part.status], [["gpu: a step of a generation: 1.00 ms on the GPU, 5.00 ms on the CPU (1 thread): answers on WebGPU"], `${PROMPTS_UNTIMED}, answers on WebGPU`]);
  part.prompt(tokensOf(BATCH), 0);
  beside.posted.length = 0;
  beside.ran.length = 0;
  beside.capacity = 16;
  assert.deepEqual(step(part, 16), [16, 17, 18, 19], "the ids the GPU sampled");
  const [asked] = beside.posted;
  assert.deepEqual([asked.type, asked.count, asked.pos, asked.from, asked.token, asked.history, asked.length, asked.written, asked.randoms], ["tokens", 4, 16, 0, 7, [1, 2, 3], 3, 2, [0.1, 0.2, 0.3, 0.4]]);
  assert.deepEqual([asked.cache, asked.settings], [{ places: [{ keys: 60000, values: 61000, ring: 21, row: 8 }, { keys: 62032, values: 63000, ring: 0, row: 8 }], half: true }, { temperature: 0.7, topp: 0.9, penalty: 1.1, topK: 20, minP: 0.05, presence: 1.5, stops: [] }],
    "the cache as it is now: after it grew for the steps");
  assert.deepEqual([beside.grown, beside.staged, part.sampled], [[19], [[16, 4]], 4]);
  assert.deepEqual(step(part, 20, { count: 2 }), [20, 21]);
  assert.equal(beside.posted[1].from, 20, "the GPU holds the positions it sampled");
  part.cpuWrote(18);
  step(part, 22);
  assert.equal(beside.posted[2].from, 18, "and after the CPU wrote one, the cache goes up from there");
  assert.deepEqual([step(part, 30, { count: 0 }), step(part, 30, { count: GPU_TOKENS + 1 })], [undefined, undefined], "no steps, or more than a submission holds: the CPU's");
  // T545.2: the state of the layers that keep one is taken from the staging after each request (the position after its
  // last step), and steps that do not go on from it are the CPU's (nothing asked of the GPU)
  assert.deepEqual(beside.stated, [20, 22, 26], "the state after each request's steps");
  beside.follows = false;
  const before = beside.posted.length;
  assert.deepEqual([step(part, 30), beside.posted.length], [undefined, before], "steps that do not go on from the CPU's state");
  beside.follows = true;
  // T244: steps that would take up keys or values of the CPU's that were no finite numbers are the CPU's (nothing asked),
  // whose logits stop on them (the steps after, below, are the GPU's)
  beside.unfinite = 30;
  assert.deepEqual([step(part, 30), beside.posted.length], [undefined, before], "steps that read keys or values that were not finite");
  beside.unfinite = Infinity;
  // a stop token sampled: the ids up to it
  beside.answer.sampled = 2;
  assert.deepEqual([step(part, 30, { stops: [31] }), part.sampled], [[30, 31], 12]);
  delete beside.answer.sampled;
  // not while the threads are searched (that times the CPU's tokens)
  beside.threads.searching = true;
  assert.deepEqual([part.tokenBlock(), step(part, 40)], [0, undefined]);
  beside.threads.searching = false;
  // GPU_RECHECK generations after the first verdict the CPU takes the first TOKEN_RECHECK steps, to be timed again
  part.generationBegan();
  assert.equal(part.sampled, 0, "a generation's count begins again");
  for (let g = 3; g < GPU_RECHECK; g++) part.generationBegan();
  assert.deepEqual([said(), part.tokenBlock()], [[], GPU_TOKENS]);
  part.generationBegan();
  assert.deepEqual([said(), part.tokenBlock()], [[`gpu: the CPU on the first ${TOKEN_RECHECK} steps of the next generation, to time it again`], 0]);
  for (let i = 1; i < TOKEN_RECHECK; i++) assert.deepEqual([cpuStep(part, beside), part.tokenBlock()], [true, 0]);
  assert.deepEqual([cpuStep(part, beside), part.tokenBlock()], [true, GPU_TOKENS], "after them the GPU's again");
  // a CPU that got faster than the GPU: the verdict of the next generation
  for (let i = 0; i < 5; i++) cpuStep(part, beside, 0.5);
  part.generationBegan();
  assert.deepEqual([said(), part.status, part.tokenBlock()], [["gpu: a step of a generation: 1.00 ms on the GPU, 0.50 ms on the CPU (1 thread): answers on the CPU"], `${PROMPTS_UNTIMED}, answers on the CPU (faster here)`, 0]);
  part.put("gpu");
  assert.equal(part.tokenBlock(), GPU_TOKENS, 'put("gpu"): the steps as well');
  part.put(null);
  // more stop tokens than the GPU's sampling holds: the steps are the CPU's from then on, said in the console
  for (let i = 0; i < 5; i++) cpuStep(part, beside, 5);
  assert.equal(part.tokenBlock(), GPU_TOKENS);
  assert.equal(step(part, 50, { stops: Array.from({ length: STOPS_MOST + 1 }, (_, i) => i) }), undefined);
  assert.deepEqual([said(), part.tokenBlock(), part.stepsWhyNot, part.cpuStepBegan(true)], [[`gpu: answers on the CPU (more than ${STOPS_MOST} stop tokens)`], 0, `more than ${STOPS_MOST} stop tokens`, false]);
  assert.equal(part.promptBlock() > 0 && part.ready !== undefined, true, "the prompts stay where they were");
}
// ---- T334.2's review: a Gemma 4's steps read the token's inputs of every layer from rows of a table the CPU keeps (a
// block's as well): a request is of one step, whose rows the CPU reads for it, and one of more is the CPU's (nothing asked)
{
  const { part, beside } = made({ shape: { perLayer: { width: 4 } } });
  beside.ready();
  await part.note;
  part.put("gpu");
  feed(part, 16);
  assert.deepEqual([part.tokenBlock(), beside.inputs], [1, [16]], "a request of one step; the block's rows were read for its 16 tokens");
  assert.deepEqual([step(part, 16, { count: 1 }), requests(beside, "tokens").map(({ count }: any) => count), beside.inputs], [[(500 + 16) % SHAPE.vocab], [1], [16, 1]],
    "the step's rows are read for its one token");
  const before = beside.posted.length;
  assert.deepEqual([step(part, 17, { count: 2 }), beside.posted.length, beside.inputs.length], [undefined, before, 2], "a request of two steps is not asked of the GPU");
  assert.deepEqual(beside.posted[0].plan.perLayer, { width: 4, inputs: undefined }, "the GPU's plan says the width");
  await part.release();
  said();
}
// T334.3: and on the GPU alone, whose table stays with the CPU too: the GPU embeds the tokens, the CPU reads their rows of
// the table, a step a request
{
  const { part, beside } = made({ direct: { onLost() {} }, shape: { perLayer: { width: 4 } } });
  beside.ready();
  assert.equal(await part.note, "prompts and answers on WebGPU");
  feed(part, 16);
  assert.deepEqual([part.tokenBlock(), beside.inputs, beside.embedded], [1, [16], []], "a request of one step; the block's rows of the table read for its 16 tokens, none of the embedding");
  assert.deepEqual([step(part, 16, { count: 1 }), requests(beside, "tokens").map(({ count }: any) => count), beside.inputs], [[(500 + 16) % SHAPE.vocab], [1], [16, 1]],
    "the step's rows are read for its one token");
  await part.release();
  said();
}
{
  // a model whose steps are not asked of the GPU, and a GPU that did not make them
  const none = made({ tokensWhyNot: "a classifier of float weights is not on the GPU's tokens", steps: false });
  assert.equal(none.beside.posted[0].plan.tokens, null);
  none.beside.ready();
  assert.deepEqual([await none.part.note, none.part.stepsWhyNot, none.part.tokenBlock(), none.part.cpuStepBegan(true)],
    [`${PROMPTS_UNTIMED}, answers on the CPU`, "a classifier of float weights is not on the GPU's tokens", 0, false]);
  const refused = made({ steps: false });
  refused.beside.ready({ tokensWhy: "no form of a token was right" });
  assert.deepEqual([await refused.part.note, refused.part.stepsWhyNot], [`${PROMPTS_UNTIMED}, answers on the CPU`, "no form of a token was right"]);
  assert.deepEqual(said().filter((line) => /answers/.test(line)), ["gpu: answers on the CPU (a classifier of float weights is not on the GPU's tokens)", "gpu: answers on the CPU (no form of a token was right)"]);
}
console.log("ok: the steps go to the GPU where they are faster, the CPU's are timed again every GPU_RECHECK generations, and a model or a GPU without them says why");

// ---- T271.2: the state of the layers that keep one goes up to the GPU's worker only where the GPU's own is not the
// one to go on from: a request at position 0, or at the position the GPU's last request left its own at, puts nothing
// up (fresh); after the CPU wrote, or steps that stopped before their last (no state of a position came back: only
// position 0 goes on), the CPU's is put where the GPU's worker takes it up
{
  const { part, beside } = made({ shape: { stateBytes: 96 } });
  beside.ready();
  await part.note;
  part.put("gpu");
  feed(part, 128);
  part.cpuWrote(128);
  part.prompt(tokensOf(64, 128), 128);
  assert.deepEqual([requests(beside, "prompt").map(({ pos, fresh }: any) => [pos, fresh]), beside.put], [[[0, true], [64, true], [128, false]], 1],
    "the blocks after the GPU's own go on from it; after the CPU wrote, the CPU's goes up");
  assert.deepEqual([step(part, 192), requests(beside, "tokens").at(-1).fresh, beside.put], [[192, 193, 194, 195].map((p) => (500 + p) % SHAPE.vocab), true, 1],
    "the steps after the GPU's block go on from its own");
  beside.answer.sampled = 2;
  step(part, 196, { stops: [(500 + 197) % SHAPE.vocab] });
  delete beside.answer.sampled;
  assert.deepEqual(beside.stated.slice(-3), [192, 196, null], "a stop before the last step: no state of a position comes back");
  step(part, 198);
  assert.deepEqual([requests(beside, "tokens").at(-1).fresh, beside.put], [false, 2], "and the next request takes the CPU's up");
}

// ---- every way a request is refused: the GPU stops, the status line says why, the CPU takes the block or the step
{
  const refusals: Array<[string, (b: any) => void, string, RegExp]> = [
    ["a block the GPU fails on", (b) => { b.answer.failed = true; }, "prompt", /^prompts on the CPU \(the GPU failed on a block of the prompt\)$/],
    ["a block the GPU never answers", (b) => { b.answer.silent = true; }, "prompt", /^prompts on the CPU \(the GPU's worker stopped answering for 0\.06 s\)$/],
    ["a block whose keys or values are not finite", (b) => { b.finite = false; }, "prompt", /^prompts on the CPU \(the GPU computed keys or values that are not finite numbers \(NaN or infinity\) in a block of the prompt at position 0\)$/],
    ["a step the GPU fails on", (b) => { b.answer.failed = true; }, "tokens", /^prompts on the CPU \(the GPU failed on a token\)$/],
    ["a step the GPU never answers", (b) => { b.answer.silent = true; }, "tokens", /^prompts on the CPU \(the GPU's worker stopped answering for 0\.06 s\)$/],
    ["a step whose logits are not finite", (b) => { b.answer.notFinite = true; b.answer.sampled = 1; }, "tokens", /^prompts on the CPU \(the GPU computed logits that are not finite numbers \(NaN or infinity\) at position 65\)$/],
    ["no step sampled", (b) => { b.answer.sampled = 0; }, "tokens", /^prompts on the CPU \(the GPU sampled 0 of 4 tokens\)$/],
    ["more steps sampled than asked", (b) => { b.answer.sampled = 5; }, "tokens", /^prompts on the CPU \(the GPU sampled 5 of 4 tokens\)$/],
    ["an id below the vocabulary", (b) => { b.answer.ids = [3, -1]; }, "tokens", /^prompts on the CPU \(the GPU sampled -1, outside the vocabulary of 100\)$/],
    ["an id past the vocabulary", (b) => { b.answer.ids = [3, 4, 5, 100]; }, "tokens", /^prompts on the CPU \(the GPU sampled 100, outside the vocabulary of 100\)$/],
    ["a step whose keys or values are not finite", (b) => { b.finite = false; }, "tokens", /^prompts on the CPU \(the GPU computed keys or values that are not finite numbers \(NaN or infinity\) in a step at position 64\)$/],
  ];
  for (const [title, breakIt, type, status] of refusals) {
    const { part, beside } = made();
    beside.ready();
    part.put("gpu");
    part.generationBegan();
    if (type === "tokens") part.prompt(tokensOf(64), 0);
    said();
    beside.posted.length = 0;
    beside.ran.length = 0;
    beside.staged.length = 0;
    beside.stated.length = 0;
    (breakIt as any)(beside);
    if (type === "prompt") {
      part.prompt(tokensOf(64), 0);
      assert.deepEqual(beside.ran, [[16, 0, false], [16, 16, false], [16, 32, false], [16, 48, false]], `${title}: the CPU takes the block`);
      assert.equal(part.promptTokens, 0, `${title}: not counted as the GPU's`);
    } else {
      assert.equal(step(part, 64), undefined, `${title}: the CPU takes the step`);
      assert.equal(part.sampled, 0, `${title}: none of its ids taken`);
    }
    assert.deepEqual(beside.staged, [], `${title}: nothing of it goes into the cache`);
    assert.deepEqual(beside.stated, [], `${title}: nor does any state of the layers that keep one (T545: the CPU goes on from its own)`);
    assert.match(part.status, status, title);
    assert.deepEqual([part.ready, part.promptBlock(), part.tokenBlock(), part.cpuStepBegan(true), requests(beside, "stop").length, Atomics.load(beside.ctl, GPU_WANTED)], [undefined, BATCH, 0, false, 1, 0], `${title}: the GPU is stopped`);
    assert.equal(said().filter((line) => /the prompts and the tokens go on on the CPU$/.test(line)).length, 1, `${title}: said once in the console`);
    sides(beside);
    beside.answer = { ended: true };
    beside.finite = true;
    feed(part, 64);
    assert.deepEqual([sides(beside), step(part, 64)], [[64, 0], undefined], `${title}: and stays stopped`);
    await part.release();
  }
}
{
  // the worker's own words: it cannot take the model, it did not start, it failed (said, and nothing more)
  const unusable = made();
  unusable.beside.worker.say({ type: "unusable", reason: "a fallback adapter" });
  assert.deepEqual([await unusable.part.note, unusable.part.whyNot, unusable.part.gettingReady()], ["prompts on the CPU (a fallback adapter)", "a fallback adapter", false]);
  const unstarted = made();
  unstarted.beside.worker.fail({ message: "no such file" });
  assert.equal(await unstarted.part.note, "prompts on the CPU (the GPU's worker did not start (no such file))");
  assert.equal(await unstarted.part.release(), true, "a worker that did not start holds nothing to wait for");
  // (T377: under a model on the GPU alone the worker is told so, once: it loads the model again on the CPU. worker/alone.ts
  // hands the engine an error its GPU's worker said before the engine was built, by this same handler)
  const gone: string[] = [], alone = made({ direct: { onLost: (why: string) => gone.push(why) } });
  alone.beside.worker.fail({ message: "no such file" });
  alone.beside.worker.fail({ message: "no such file" });
  assert.deepEqual([await alone.part.note, gone], ["prompts on the CPU (the GPU's worker did not start (no such file))", ["the GPU's worker did not start (no such file)"]]);
  await alone.part.release();
  const failed = made();
  failed.beside.worker.say({ type: "failed", reason: "a shader was refused" });
  assert.deepEqual([said(), failed.part.gettingReady()], [["gpu: a shader was refused"], true]);
}
console.log("ok: a request with no answer, a failure, an id outside the vocabulary or numbers that are not finite stops the GPU with its reason, and the CPU goes on");

// ---- T156, T210: a model on the GPU alone
{
  const lost: string[] = [];
  const { part, beside } = made({ direct: { onLost: (why: string) => lost.push(why) } });
  assert.deepEqual([beside.posted[0].plan.direct, beside.posted[0].plan.rows], [true, 0]);
  beside.ready();
  said();
  assert.equal(await part.note, "prompts and answers on WebGPU");
  assert.deepEqual([part.promptBlock(), part.tokenBlock(), part.cpuStepBegan(true)], [GPU_BLOCK, GPU_TOKENS, true]);
  feed(part, 100);
  assert.deepEqual(requests(beside, "prompt").map(({ count, pos, tokens }: any) => [count, pos, tokens.length]), [[64, 0, 64], [36, 64, 36]], "the GPU is handed the tokens: it embeds them itself");
  assert.deepEqual([beside.embedded, beside.staged, beside.grown, beside.ran], [[], [], [], []], "no rows, no cache and nothing run on the CPU");
  assert.deepEqual(step(part, 100), [0, 1, 2, 3]);
  assert.deepEqual([beside.posted.at(-1).cache, beside.posted.at(-1).from, beside.staged], [null, 100, []]);
  // T210: its keys and values are read back from the GPU, GPU_BLOCK positions a request
  const { keys, values } = part.keysAndValues(3, 70);
  assert.deepEqual(requests(beside, "keys").map(({ count, pos }: any) => [count, pos]), [[64, 3], [6, 67]]);
  assert.deepEqual([keys.length, values.length, new Set(keys), new Set(values)], [2 * 70 * 4, 2 * 70 * 4, new Set([2]), new Set([4])], "[layers][count][kvDim] in float32, the keys and the values each from their side");
  // T219: an id outside the vocabulary cannot be taken again on the CPU: it stops with words, and the model is not loaded again
  beside.answer.ids = [-1];
  assert.throws(() => step(part, 104), { message: OUTSIDE_VOCABULARY });
  delete beside.answer.ids;
  assert.deepEqual([lost, step(part, 104)], [[], [4, 5, 6, 7]], "the GPU still takes the steps");
  // something that would run on the CPU: lost, said once, and the error the engine throws
  const first = part.notHere(), second = part.notHere();
  assert.deepEqual([first.message, second.message], ["The GPU stopped (the GPU did not take a block or a step), and this model's weights were on it alone", first.message]);
  assert.deepEqual([lost, part.whyNot, requests(beside, "stop").length], [["the GPU did not take a block or a step"], "the GPU did not take a block or a step", 1]);
  assert.throws(() => part.prompt(tokensOf(16), 0), /this model's weights were on it alone/, "a block after it has nowhere to run");
  assert.throws(() => part.keysAndValues(0, 4), /The GPU stopped \(the GPU did not take a block or a step\), and this model's keys and values were on it alone/);
  assert.equal(lost.length, 1, "lost is said once");
  await part.release();
  assert.equal(lost.length, 1, "and not when the model is let go");
  said();
}
// T334.3 (T334.4's review refused them): the GPU's keys and values of a model whose layers are not all alike (a Gemma
// 4's: a layer of wider heads, or one that reads another's keys and values) are read back each of its own width and
// none of a layer that keeps none, as the CPU's cache reads its own ([layers][count][width]): in staging a layer's
// positions are of its own width, dense, in a place of the widest's (block.ts's keysOut())
for (const [what, other, widths] of ([["a layer of wider heads", { head: 8, wide: true }, [4, 8]], ["a layer that reads another's keys and values", { kept: -1 }, [4, 0]]] as any[])) {
  const kvDim = Math.max(...widths);
  const { part, beside } = made({ direct: { onLost() {} }, shape: { kvDim, layerShapes: SHAPE.layerShapes.map((shape, l) => (l === 1 ? { ...shape, ...other } : shape)) } });
  // (each half of layer l, position t and value i says so: 0x3c00 + side, layer, position and value, all finite)
  const bitsOf = (side: number, l: number, t: number, i: number) => 0x3c00 + side * 0x200 + l * 0x100 + t * 0x10 + i;
  beside.answer.keys = (halves: Uint16Array, count: number) => {
    for (let side = 0; side < 2; side++) for (let l = 0; l < 2; l++) for (let t = 0; t < count; t++) for (let i = 0; i < widths[l]; i++) {
      halves[(STAGING + (side * 2 + l) * GPU_BLOCK * kvDim * 2 + t * widths[l] * 2) / 2 + i] = bitsOf(side, l, t, i);
    }
  };
  beside.ready();
  await part.note;
  const got = part.keysAndValues(2, 3);
  for (const [side, floats] of [got.keys, got.values].entries()) {
    const want = (widths as number[]).flatMap((width, l) => [0, 1, 2].flatMap((t) => Array.from({ length: width }, (_, i) => halfToFloat(bitsOf(side, l, t, i)))));
    assert.deepEqual([...floats], want, `keysAndValues() reads ${what} by its own width (${side ? "values" : "keys"})`);
  }
  assert.deepEqual(requests(beside, "keys").map(({ count, pos }: any) => [count, pos]), [[3, 2]]);
  await part.release();
  said();
}
{
  // a GPU that does not take the steps cannot hold a model alone; nor one the CPU beats as /benchmark/ measured it
  const lost: string[] = [];
  const none = made({ direct: { onLost: (why: string) => lost.push(why) }, steps: false });
  none.beside.ready({ tokensWhy: "no form of a token was right" });
  assert.deepEqual([await none.part.note, lost], ["prompts on the CPU (no form of a token was right)", ["no form of a token was right"]]);
  const direct: any = { onLost: (why: any) => lost.push(why), size: 1e9, layerWeights: 1e9, cpu: { GBps: 1e6, promptGMACs: 1e6 }, usage: { prompt: 100, written: 100 } };
  const beaten = made({ direct });
  beaten.beside.ready();
  assert.match(await beaten.part.note, /^prompts on the CPU \(the CPU as \/benchmark\/ measured it \(1000000\.0 GB\/s\): /);
  assert.deepEqual([(direct as any).verdict, lost.length], [{ key: "the key", cpu: direct.cpu }, 2], "the page is handed the verdict to keep");
  // (T375.4, the review: a ternary model's CPU reads a quarter of an int8 model's bytes but is no faster for it, so the
  // verdict counts its weights as int8's: the same size and speed of the CPU are the CPU's win for an int8 model and
  // the GPU's for a ternary one, whatever packing the matrices say they are)
  for (const [kind, group, cpuFaster] of [["int8", 32, true], ["ternary", 128, false]] as const) {
    const packed = Object.fromEntries(["wq", "wk", "wv", "wo", "w1", "w2", "w3", "wcls"].map((name) => [name, { ...(WEIGHTS as Record<string, any>)[name], kind, group }]));
    const verdict = { onLost: () => {}, size: 1e9, layerWeights: 1e9, cpu: { GBps: 2000 }, usage: { prompt: 0, written: 100 } };
    const alone = made({ direct: verdict, weights: { ...packed, embedding: { ...WEIGHTS.embedding, kind, group } } });
    alone.beside.ready();
    await alone.part.note;
    assert.equal(Boolean((verdict as any).verdict), cpuFaster, `${kind}: the same CPU reading is ${cpuFaster ? "faster" : "slower"} than a GPU step of 1 ms`);
    await alone.part.release();
  }
  const letGo = made({ direct: { onLost: (why: string) => lost.push(why) } });
  await letGo.part.release();
  assert.equal(lost.length, 2, "a model let go before its GPU was ready is not lost");
  said();
}
console.log("ok: a model on the GPU alone runs nothing on the CPU, reads its keys and values back from the GPU, and what the GPU does not take is lost, said once");

// ---- T205: a worker that does not say it ended is not waited for for ever (the wait itself, GPU_END_MS, is
// gpu-default-check's: five seconds); and one that says so late is waited for
{
  const { part, beside } = made();
  beside.ready();
  said();
  beside.answer.ended = false;
  let settled: boolean | null = null;
  const released = part.release().then((ended: boolean) => { settled = ended; });
  await tick();
  assert.equal(settled, null, "the release waits for the worker's end");
  beside.worker.say({ type: "ended" });
  await released;
  assert.deepEqual([settled, beside.terminated], [true, 0]);
}
console.log("ok: letting go waits for the GPU's worker to say it ended");

// ---- the control area (control.js), which the part waits on: cleared for a new engine, none on a memory that is not
// shared, and a wait that sees the GPU's worker count while it works does not give it up (T135: the beat)
{
  const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
  new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4).fill(7);
  const { ctl, waitUntil } = controlArea({ memory, sharedMemory: true, stalledMs: 60 });
  assert.deepEqual([ctl.length, new Set(ctl)], [CONTROL_BYTES / 4, new Set([0])], "what the engine before left in the control area is gone");
  assert.equal(controlArea({ memory: new WebAssembly.Memory({ initial: 1 }), sharedMemory: false, stalledMs: 60 }).ctl, null);
  const { Worker } = await import("node:worker_threads");
  // another thread counts the beat every 10 ms for 240 ms, four times the wait's patience, and then answers
  const beats = new Worker(`const { workerData: [buffer, beat, done] } = require("node:worker_threads");
    const ctl = new Int32Array(buffer, 0, ${CONTROL_BYTES / 4});
    let n = 0;
    const timer = setInterval(() => {
      Atomics.add(ctl, beat, 1);
      if (++n < 24) return;
      clearInterval(timer);
      Atomics.store(ctl, done, 5);
      Atomics.notify(ctl, done);
    }, 10);`, { eval: true, workerData: [memory.buffer, GPU_BEAT, GPU_DONE] });
  await new Promise((resolve) => beats.once("online", resolve));
  const began = performance.now();
  assert.equal(waitUntil(GPU_DONE, (seen: number) => seen === 5, GPU_BEAT), true, "a worker that counts while it works is waited for past the time a silent one is given");
  assert.ok(performance.now() - began > 120, "(and it was waited for)");
  assert.equal(waitUntil(GPU_DONE, (seen: number) => seen === 6, GPU_BEAT), false, "one that neither answers nor counts is given up");
  await beats.terminate();
}
console.log("ok: the control area is cleared for a new engine, and a wait is kept up by the beat of a worker at work");


}
