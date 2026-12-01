// gpu-part/prompts.ts (T742): split from tests/gpu/gpu-part-check.ts.
import { BATCH, CONTROL_BYTES, DELTA_THREADS, GPU_BEAT, GPU_BLOCK, GPU_DONE, GPU_FAILED, GPU_RECHECK, GPU_TOKENS, GPU_WANTED, IDS, LAYER_KINDS, OUTSIDE_VOCABULARY, PAGE, PROMPTS_CPU, PROMPTS_GPU, PROMPTS_UNTIMED, ROWS, SHAPE, STAGING, STOPS_MOST, TOKEN_RECHECK, WEIGHTS, assert, runtimeUrl, controlArea, cpuStep, feed, gpuFit, gpuSide, halfToFloat, kindsOf, linearSizes, made, matrixOf, ownOf, quiet, requests, said, sides, step, tick, tokensOf } from "./shared.ts";

export async function run_prompts() {
// ---- no WebGPU in the worker: everything on the CPU, and the page is told so
{
  const { part, beside } = made({ gpu: false });
  assert.deepEqual([part.note, part.status, part.whyNot, part.stepsWhyNot, part.ready, part.chosen], [undefined, undefined, "no WebGPU in a worker here", "no WebGPU in a worker here", undefined, null]);
  assert.deepEqual([part.gettingReady(), part.promptBlock(), part.tokenBlock(), part.cpuStepBegan(true), step(part, 10)], [false, BATCH, 0, false, undefined]);
  feed(part, 40);
  assert.deepEqual(beside.ran, [[BATCH, 0, false], [BATCH, BATCH, false], [40 - 2 * BATCH, 2 * BATCH, false]], "a prompt goes through the CPU, BATCH at a time, with no logits");
  assert.deepEqual([beside.made, part.promptTokens, part.sampled], [0, 0, 0]);
  assert.equal(await part.release(), true, "nothing to wait for");
  assert.deepEqual(Object.keys(part).sort(), ["chosen", "cpuStepBegan", "cpuStepEnded", "cpuWrote", "generateMany", "generationBegan", "gettingReady", "keysAndValues", "notHere",
    "note", "prompt", "promptBlock", "promptTokens", "put", "ready", "release", "sampled", "status", "stepsWhyNot", "tokenBlock", "whyNot"], "what the part hands out");
  for (const name of Object.keys(part)) assert.equal(Object.getOwnPropertyDescriptor(part, name).set, undefined, `${name} cannot be assigned from outside`);
  assert.deepEqual(said(), []);
}
console.log("ok: with no WebGPU the part keeps everything on the CPU and says why; nothing of its state can be assigned from outside");

// ---- a model the GPU does not take: its worker is never made, and the status line says why
{
  const { part, beside } = made({ whyNot: "linear-attention layers are not on the GPU yet" });
  assert.equal(await part.note, "prompts on the CPU (linear-attention layers are not on the GPU yet)");
  assert.deepEqual([beside.made, part.status, part.whyNot, part.gettingReady(), part.promptBlock()],
    [0, "prompts on the CPU (linear-attention layers are not on the GPU yet)", "linear-attention layers are not on the GPU yet", false, BATCH]);
  feed(part, 20);
  assert.deepEqual(sides(beside), [20, 0]);
}
console.log("ok: a model the GPU does not take never starts the GPU's worker");

// ---- the GPU's worker is started with what it needs, and until it is ready the prompts are the CPU's, untimed
{
  const { part, beside } = made();
  assert.deepEqual([beside.made, beside.posted.length, part.gettingReady(), part.status], [1, 1, true, "prompts on the CPU while the GPU gets ready"]);
  const [{ type, memory, plan }] = beside.posted;
  assert.deepEqual([type, memory], ["start", beside.memory]);
  assert.deepEqual(Object.keys(plan).sort(), ["activation", "batch", "blockLayers", "codebooks", "convolution", "cos", "dim", "direct", "eps", "force", "headSize", "heads", "hidden", "kinds", "kvHeads", "kvStart",
    "layerNorm", "layers", "linear", "local", "localCos", "localSin", "matrices",
    "parallel", "perLayer", "places", "remembered", "rotated", "rows", "seqLen", "shapes", "sin", "staging", "tokens", "turned", "valueNorm", "vectors", "windows", "words"], "the plan the GPU's worker is started with");
  // (T334.1: every layer's heads and places, and every layer in a block)
  assert.deepEqual([plan.shapes, plan.blockLayers, plan.valueNorm, plan.perLayer], [SHAPE.layerShapes, 2, false, null]);
  assert.equal(plan.rotated, null, "T271.1: no rotated basis in the model's own basis");
  assert.deepEqual([plan.dim, plan.hidden, plan.layers, plan.heads, plan.kvHeads, plan.headSize, plan.turned, plan.seqLen, plan.kvStart, plan.eps, plan.batch, plan.direct, plan.rows, plan.staging],
    [8, 24, 2, 2, 1, 4, 4, 512, 256, 1e-5, GPU_BLOCK, false, ROWS, STAGING]);
  assert.deepEqual(plan.words, { done: GPU_DONE, failed: GPU_FAILED, beat: GPU_BEAT, wanted: GPU_WANTED });
  // (T545: every layer's kind and place among its kind's, and no convolution layers)
  assert.deepEqual([plan.kinds, plan.places, plan.convolution], [["attention", "attention"], [0, 1], null]);

  assert.deepEqual(Object.keys(plan.matrices), ["wq", "wk", "wv", "wo", "w1", "w2", "w3"]);
  assert.deepEqual(plan.matrices.w2, { rows: 8, n: 24, packing: "int8", layers: [[40000, 40500], [41000, 41500]] }, "a matrix: its values and scales a layer");
  assert.deepEqual(plan.vectors, { attention: { at: 50000, size: 8 }, ffn: { at: 50100, size: 8 } });
  assert.deepEqual(plan.tokens, { classifier: { rows: 100, n: 8, packing: "int8", at: [44000, 44500] }, embedding: null, final: 50200, finalBias: 0, positions: 0,
    outliers: false, channels: [], ids: IDS, most: GPU_TOKENS, softcap: 0 });
  assert.deepEqual([plan.cos, plan.sin, plan.remembered, plan.force], [51000, 52000, { key: "kept" }, {}]);
  // (T261.4: a Gemma 3's facts, none of which this model has)
  assert.deepEqual([plan.activation, plan.windows, plan.local, plan.localCos, plan.localSin], ["silu", [0, 0], [], 0, 0]);
  // T375.4: how a matrix is packed is one name with the engine (jobs.ts's PACKED); T547.1: the GPU's worker is told
  // the same name
  for (const [kind, group] of [["int6", 32], ["ternary", 128]]) {
    const packed = Object.fromEntries(["wq", "wk", "wv", "wo", "w1", "w2", "w3", "wcls"].map((name) => [name, { ...WEIGHTS[name], kind, group }]));
    const other = made({ weights: { ...packed, embedding: { ...WEIGHTS.embedding, kind, group } } });
    const [{ plan: told }] = other.beside.posted;
    assert.deepEqual((Object.values(told.matrices) as any[]).map((m) => m.packing), Array(7).fill(kind), `${kind}: every matrix`);
    assert.equal(told.tokens.classifier.packing, kind, `${kind}: the classifier`);
    await other.part.release();
  }
  // T375.2: how many values of a head RoPE turns is a fact of the layers (does it turn any) and the model's rotary: all
  // of a head, a part of it, none where no layer is turned (a GPT-2), whatever the rotary says
  const turnedOf = (shape) => made({ shape }).beside.posted[0].plan.turned;
  assert.deepEqual([turnedOf({ rotary: 2 }), turnedOf({ rotary: 4 }), turnedOf({ turning: false }), turnedOf({ turning: false, rotary: 2 })], [2, 4, 0, 0]);
  feed(part, 40);
  assert.deepEqual([sides(beside), part.promptBlock(), part.tokenBlock(), part.cpuStepBegan(true), part.ready], [[40, 0], BATCH, 0, false, undefined], "getting ready: the CPU's, and no step timed");
  beside.worker.say({ type: "progress" });
  assert.equal(part.gettingReady(), true, "a step of its getting ready is not its being ready");
  beside.ready();
  assert.equal(await part.note, "WebGPU where it is faster than the CPU");
  assert.deepEqual([part.gettingReady(), part.status, part.whyNot, part.stepsWhyNot], [false, "WebGPU where it is faster than the CPU", null, null]);
  assert.deepEqual(part.ready, { matrices: "tiles", attention: "flash", key: "the key", remembered: false, seconds: 1.5, tokens: "fused", tokenAttention: "vec", tablePieces: 1 });
  assert.equal(part.ready, part.chosen);
  assert.equal(said().length, 3, "the console says the adapter, the prompt's shaders and the token's");
  // the first prompt after it: the CPU is timed first, on the whole of it (a prompt goes to the GPU, then to the CPU, never back)
  feed(part, 200);
  assert.deepEqual(beside.ran.slice(0, 2), [[BATCH, 0, false], [BATCH, BATCH, false]], "the CPU first, to be timed");
  assert.deepEqual([sides(beside), part.promptTokens, part.promptBlock()], [[200, 0], 0, GPU_BLOCK], "the GPU holds nothing of a prompt the CPU began");
  // the next prompt: the verdict as it begins (the status line and the console), every block on the GPU
  feed(part, 200);
  const posted = requests(beside, "prompt");
  assert.deepEqual(posted.map(({ count, pos, tokens }) => [count, pos, tokens]), [[64, 0, undefined], [64, 64, undefined], [64, 128, undefined], [8, 192, undefined]], "the GPU's blocks, GPU_BLOCK at a time");
  assert.deepEqual(posted.map(({ serial }) => serial - posted[0].serial), [0, 1, 2, 3], "each request a serial of its own");
  assert.deepEqual([beside.embedded, beside.staged], [[[64, 0, ROWS, 32], [64, 64, ROWS, 32], [64, 128, ROWS, 32], [8, 192, ROWS, 32]], [[0, 64], [64, 64], [128, 64], [192, 8]]],
    "its rows are embedded for it, and its keys and values go into the cache");
  assert.deepEqual([sides(beside), part.promptTokens, part.status], [[0, 200], 200, `${PROMPTS_GPU}, answers on WebGPU where it is faster than the CPU`]);
  assert.match(said().join("\n"), /a block of 64 tokens: 8\.0 ms on the GPU, 64\.0 ms on the CPU \(1 thread\), the GPU from 5 tokens: prompts on WebGPU/);
  // T545: the state of the layers that keep one comes back after each block, with the position that comes next; and a
  // block that does not go on from the CPU's state (follows) is the CPU's, the GPU asked nothing
  assert.deepEqual(beside.stated, [64, 128, 192, 200]);
  beside.follows = false;
  feed(part, 64);
  assert.deepEqual([sides(beside), requests(beside, "prompt").length, beside.stated.length], [[64, 0], 0, 4], "a block that does not follow the CPU's state is the CPU's");
  beside.follows = true;
  part.generationBegan();
  assert.equal(part.promptTokens, 0, "a generation's count begins again");
  // a cache too small for the block is grown first
  beside.capacity = 100;
  beside.grown.length = 0;
  feed(part, 128);
  assert.deepEqual(beside.grown, [127], "the cache grows to hold a block before the GPU writes it back");
  sides(beside);
  // T135: where the CPU wrote, the GPU's keys and values end: a block that begins after it is the CPU's
  part.generationBegan();
  part.prompt(tokensOf(64), 0);
  part.cpuWrote(10);
  part.prompt(tokensOf(64), 64);
  assert.deepEqual(sides(beside), [64, 64], "after the CPU wrote position 10, a block at 64 is the CPU's");
  part.prompt(tokensOf(64), 10);
  assert.deepEqual(sides(beside), [0, 64], "and one that begins where the GPU's end is its own");
  // T205: let go: the worker is told to stop and the engine waits for its "ended"
  assert.equal(await part.release(), true);
  assert.deepEqual([requests(beside, "stop").length, part.status, part.whyNot, part.ready, part.promptBlock(), Atomics.load(beside.ctl, GPU_WANTED)],
    [1, "prompts on the CPU (the model was let go)", "the model was let go", undefined, BATCH, 0]);
  assert.equal(await part.release(), true, "let go twice: nothing more");
  assert.equal(requests(beside, "stop").length, 1);
  feed(part, 20);
  assert.deepEqual(sides(beside), [20, 0], "a prompt after it is the CPU's");
  beside.ready();
  assert.equal(part.ready, undefined, "what a worker that was stopped says is not heard");
}
console.log("ok: the GPU's worker is started with the model's plan; the CPU is timed first, then the GPU takes the blocks it is faster for, up to where the CPU wrote");

// ---- which blocks: a GPU slower than the CPU takes none, a GPU with a wait takes the long ones; the side not chosen
// is timed again every GPU_RECHECK generations, not while the threads are searched; put() overrides
{
  const { part, beside } = made();
  beside.gpuMs = (count) => 2 * count;  // twice the CPU's time for any count
  beside.ready();
  said();
  feed(part, 128);
  said();
  feed(part, 128);
  assert.deepEqual([sides(beside), part.status, part.promptBlock()], [[256, 0], `${PROMPTS_CPU}, answers on WebGPU where it is faster than the CPU`, BATCH], "a slower GPU takes no block");
  assert.match(said().join("\n"), /the GPU from no count: prompts on the CPU \(faster here than WebGPU\)/);
  // GPU_RECHECK generations after the first verdict the GPU is given the beginning of a long prompt, to be timed again
  for (let g = 2; g < GPU_RECHECK; g++) feed(part, 128);
  assert.deepEqual([sides(beside), said()], [[128 * (GPU_RECHECK - 2), 0], []]);
  beside.threads.searching = true;
  feed(part, 128);
  assert.deepEqual([sides(beside), said()], [[128, 0], []], "not while the threads are searched");
  beside.threads.searching = false;
  part.generationBegan();
  assert.deepEqual(said(), ["gpu: the GPU on the beginning of the next long prompt, to time it again"]);
  assert.equal(part.promptBlock(), GPU_BLOCK, "the first block of that prompt is asked for whole");
  // a prompt too short for a whole block leaves the timing owed, and what follows in it is not asked for whole
  part.prompt(tokensOf(16), 0);
  assert.deepEqual([part.promptBlock(), sides(beside)], [BATCH, [16, 0]], "past a prompt's beginning its blocks are the CPU's size");
  part.generationBegan();
  assert.deepEqual([said(), part.promptBlock()], [[], GPU_BLOCK], "the next prompt's first block is");
  part.prompt(tokensOf(64), 0);
  assert.equal(part.promptBlock(), BATCH);
  part.prompt(tokensOf(16), 64);
  assert.deepEqual(sides(beside), [16, 64], "the GPU on the first whole block of the prompt, once");
  feed(part, 128);
  assert.deepEqual(sides(beside), [128, 0]);
  // T184: the benchmark puts every block on a side
  part.put("gpu");
  assert.equal(part.promptBlock(), GPU_BLOCK);
  feed(part, 100);
  assert.deepEqual(sides(beside), [0, 100], 'put("gpu"): every block the GPU holds what is before');
  part.put("cpu");
  assert.deepEqual([part.promptBlock(), part.tokenBlock()], [BATCH, 0]);
  feed(part, 100);
  assert.deepEqual(sides(beside), [100, 0], 'put("cpu")');
  part.put("somewhere");
  feed(part, 128);
  assert.deepEqual(sides(beside), [128, 0], "anything else: each where it is faster again");
  // another count of threads has times of its own: the CPU is timed first again
  beside.threads.count = 4;
  beside.cpuMs = 10;
  feed(part, 128);
  assert.deepEqual(sides(beside), [128, 0], "on 4 threads the CPU is timed anew");
  feed(part, 128);
  assert.deepEqual(sides(beside), [0, 128], "and here it is the slower");
  said();
}
{
  // a GPU with a wait of 20 ms a block and nothing a token: faster from 22 tokens on (20 < 0.95 × count)
  const { part, beside } = made();
  beside.gpuMs = () => 20;
  beside.ready();
  said();
  feed(part, 96);
  said();
  feed(part, 200);
  assert.equal(part.status, "prompts of 32 tokens and more on WebGPU, answers on WebGPU where it is faster than the CPU", "the fewest tokens, rounded up to the CPU's blocks");
  assert.deepEqual(sides(beside), [96 + 8, 192], "a short last block stays on the CPU");
  // GPU_RECHECK generations on, the CPU is timed again on the end of a long prompt: the last 2 × BATCH tokens of its short block
  for (let g = 2; g < GPU_RECHECK; g++) feed(part, 64);
  sides(beside);
  said();
  feed(part, 64 + 40);
  assert.deepEqual(said(), ["gpu: the CPU on the end of the next long prompt, to time it again"]);
  assert.deepEqual(beside.ran.slice(-2), [[BATCH, 72, false], [BATCH, 88, false]], "the last 32 tokens of the short block on the CPU, in whole blocks to time");
  assert.deepEqual(sides(beside), [40, 64], "(and the 8 before them, too few for this GPU)");
  feed(part, 64 + 40);
  assert.deepEqual(sides(beside), [0, 104], "once");
  // T184: where the GPU is the faster, put("cpu") keeps every block from it, and Python is handed the CPU's size
  part.put("cpu");
  assert.equal(part.promptBlock(), BATCH);
  feed(part, 100);
  assert.deepEqual(sides(beside), [100, 0]);
  part.put(null);
  assert.equal(part.promptBlock(), GPU_BLOCK);
}
console.log("ok: a block goes where it is faster; the other side is timed again every GPU_RECHECK generations, not during a search; put() puts every block on a side");


}
