// page-parts/model.ts (T742): split from tests/page-parts-check.ts.
import { DEFAULT_INDEX_MODEL } from "../../src/models/catalog-index.ts";
import { assert, fresh, held, only, unassignable, first, second, third, addCase } from "./shared.ts";

export async function run_model() {
// ---- src/page/model.ts
{
  const m = await fresh("page/model.ts");
  assert.deepEqual(held(m), { model: DEFAULT_INDEX_MODEL, loads: 1, ready: false, longest: 256, fromTemplate: undefined, readyLine: undefined, gpuNote: undefined, benchmarking: false, outdated: false, arriving: undefined },
    "a visit starts with the default, its first load, nothing ready");
  assert.equal(m.takesPrompts(), false, "a model that is not ready takes no prompt");
  unassignable(m, "model.ts");

  // what the visit opens with, as often as it is said before a model is chosen
  assert.equal(only(m, () => m.opensWith(second), { model: second }, "opening with a model sets the model alone"), true);
  assert.equal(only(m, () => m.opensWith(third), { model: third }, "and again, while nothing was chosen"), true);

  // the worker's ready
  const ready = { type: "ready", load: 1, seq_len: 4096, template: "<|user|>{prompt}", backend: "SIMD kernels, int8", threads: 4, pyodide: "314.0.7", seconds: {}, gpu: "prompts on the CPU" };
  only(m, () => m.becameReady(ready), { ready: true, longest: 4096, fromTemplate: "<|user|>{prompt}", readyLine: { backend: "SIMD kernels, int8", threads: 4, pyodide: "314.0.7" } },
    "ready: the model takes prompts, its context, its own format and how it runs; the GPU's word is not its to set");
  assert.equal(m.takesPrompts(), true);
  assert.notEqual(m.readyLine, ready, "the status line's record is the owner's own, not the worker's message");

  // the GPU's word: news once, kept when nothing is said
  assert.equal(only(m, () => m.gpuSaid("prompts on WebGPU"), { gpuNote: "prompts on WebGPU" }, "the GPU's word"), true, "a new word is news");
  assert.equal(only(m, () => m.gpuSaid("prompts on WebGPU"), {}, "the same word again"), false, "the same word is no news");
  assert.equal(only(m, () => m.gpuSaid(undefined), {}, "nothing said keeps the word"), false);
  assert.equal(only(m, () => m.gpuSaid(), {}, "nothing said keeps the word"), false);
  assert.equal(only(m, () => m.gpuSaid("prompts on the CPU (slower here)"), { gpuNote: "prompts on the CPU (slower here)" }, "another word"), true);

  // the threads an answer's end says
  only(m, () => m.threadsNow(2), { readyLine: { backend: "SIMD kernels, int8", threads: 2, pyodide: "314.0.7" } }, "the threads in use, and nothing else of the line");

  // the benchmark: no prompt while its rounds run, whatever is ready
  only(m, () => m.benchBegan(), { benchmarking: true }, "the benchmark began");
  assert.equal(m.takesPrompts(), false, "a prompt sent during the benchmark would find no model ready");
  only(m, () => m.benchBegan(), {}, "said twice, it began once");
  only(m, () => m.benchEnded(), { benchmarking: false }, "the benchmark ended");
  assert.equal(m.takesPrompts(), true);
  only(m, () => m.benchEnded(), {}, "an end without a beginning changes nothing");

  // the worker's error
  m.benchBegan();
  only(m, () => m.failed(false), { benchmarking: false }, "an error ends the benchmark, and a model that was ready still is");
  assert.equal(m.takesPrompts(), true, "after a failed round the run button must not stay off (the review of T76)");
  only(m, () => m.failed(false), {}, "an error with nothing going on changes nothing");
  only(m, () => m.failed(true), { ready: false }, "a model the worker loads again on the CPU is not ready (T156)");
  assert.equal(m.takesPrompts(), false);
  only(m, () => m.becameReady({ ...ready, template: undefined, threads: 1, seq_len: 512 }), { ready: true, longest: 512, fromTemplate: undefined, readyLine: { backend: "SIMD kernels, int8", threads: 1, pyodide: "314.0.7" } },
    "ready again: a model that says no format has none (the one before it is gone)");
  for (const template of [null, 7, {}, ["{prompt}"]]) {
    m.becameReady({ ...ready, template });
    assert.equal(m.fromTemplate, undefined, `a template that is no text (${JSON.stringify(template)}) is none`);
  }
  m.becameReady(ready);

  // a model is chosen: nothing of the one before it holds (T470: nor its context and format, which the next ready says:
  // the first value of each till then)
  m.benchBegan();
  assert.equal(only(m, () => m.chose(first), { model: first, loads: 2, ready: false, benchmarking: false, readyLine: undefined, gpuNote: undefined, longest: 256, fromTemplate: undefined },
    "a choice: the model, its load's number, and nothing ready, measured or said of the one before"), 2, "chose() answers the load's number");
  assert.equal(m.takesPrompts(), false);
  assert.equal(only(m, () => m.chose(first), { loads: 3 }, "the same model chosen again is another load"), 3);
  // ... and from then on the visit does not open with anything else (the review of T116: a model chosen while the page
  // looked at what is kept wins)
  assert.equal(only(m, () => m.opensWith(second), {}, "opening with a model after one was chosen changes nothing"), false, "and says so");

  // out of their order: nothing here throws, and nothing is ready that was not said to be
  only(m, () => m.threadsNow(8), {}, "the threads of a model that is not ready are nobody's");
  only(m, () => m.benchEnded(), {}, "");
  only(m, () => m.failed(true), {}, "an error while loading: still not ready");
  assert.equal(only(m, () => m.gpuSaid(""), { gpuNote: "" }, "an empty word is a word (it is kept), and no news"), false);
}
{
  // every case of whether a prompt may be sent
  for (const [ready, benchmarking, takes] of [[false, false, false], [true, false, true], [true, true, false], [false, true, false]]) {
    const m = await fresh("page/model.ts");
    if (ready) m.becameReady({ seq_len: 1, backend: "", threads: 1, pyodide: "" });
    if (benchmarking) m.benchBegan();
    assert.equal(m.takesPrompts(), takes, `ready ${ready}, benchmarking ${benchmarking}`);
    addCase(1);
  }
}
{
  // T439: the worker's word that it runs slower for a file of this page's build that is gone. It is of the page, and of
  // no model: whenever it comes (before a model is ready, during a benchmark, twice), and whatever comes after it
  // (another model, its ready, an error, a model loaded again on the CPU), it holds for the rest of the visit
  const m = await fresh("page/model.ts");
  only(m, () => m.siteUpdated(), { outdated: true }, "the site was updated: that, and nothing of the model");
  only(m, () => m.siteUpdated(), {}, "said again: the same");
  m.becameReady({ seq_len: 1, backend: "NumPy", threads: 1, pyodide: "" });
  assert.equal(m.outdated, true, "a ready model's page is still an old one");
  assert.equal(m.takesPrompts(), true, "and the model takes prompts: nothing is stopped");
  m.gpuSaid("prompts on the CPU");
  m.threadsNow(2);
  m.benchBegan();
  m.benchEnded();
  m.failed(false);
  m.failed(true);
  assert.equal(m.outdated, true, "whatever the worker says next");
  m.chose(second);
  assert.equal(m.outdated, true, "another model on the same page: the page is as old as it was");
  m.becameReady({ seq_len: 1, backend: "NumPy", threads: 1, pyodide: "" });
  assert.equal(m.outdated, true);
  // ... and a page that was told nothing says nothing, whatever else happens to its model
  const quiet = await fresh("page/model.ts");
  quiet.becameReady({ seq_len: 1, backend: "NumPy", threads: 1, pyodide: "" });
  quiet.gpuSaid("prompts on the CPU (the GPU's worker did not start (an error))");
  quiet.failed(true);
  quiet.chose(third);
  assert.equal(quiet.outdated, false, "no event but the worker's word makes a page an old one");
  addCase(2);
}
{
  // T553: the reports of a load's fetch, and the time it has left (remaining.ts: the clock is the caller's)
  const m = await fresh("page/model.ts");
  const { secondsLeft, leftSaid, advanced } = await fresh("page/remaining.ts");
  // (receiver.ts says each report so)
  const report = (bytes: number, now: number) => m.arrived(advanced(m.arriving, bytes, now));
  report(1e6, 1000);
  assert.deepEqual(m.arriving, { began: 1000, first: 1e6, at: 1000, bytes: 1e6, moved: 1000 }, "a first report: when and how much, no speed yet");
  assert.equal(secondsLeft(m.arriving, 100e6, 1000), undefined, "no speed: nothing said");
  for (let t = 1250; t <= 4000; t += 250) report(1e6 + (t - 1000) * 1000, t);  // 1 MB/s
  assert.equal(m.arriving.speed, 1e6, "the plain average of the first seconds");
  assert.equal(secondsLeft(m.arriving, 100e6, 3999), undefined, "nothing in the first 3 seconds (the owner's words)");
  report(4.25e6, 4250);
  assert.equal(Math.round(secondsLeft(m.arriving, 100e6, 4250)), 96, "after them, the bytes left over the speed");
  assert.equal(leftSaid(secondsLeft(m.arriving, 100e6, 4250)), " · about 100 s left", "said in tens above a minute");
  assert.ok(secondsLeft(m.arriving, 100e6, 14249) > 0, "said until 10 seconds pass without an arrival");
  assert.equal(secondsLeft(m.arriving, 100e6, 14250), undefined, "nothing once nothing arrived for 10 seconds");
  report(4.25e6, 14000);  // a report of no more bytes (the share converted moved): still nothing arrived
  assert.equal(secondsLeft(m.arriving, 100e6, 14250), undefined, "a report without new bytes is no arrival");
  // the speed changes: after 10 seconds the weighted average follows the new one, and forgets the old one in about 10
  for (let t = 14250; t <= 44000; t += 250) report(m.arriving.bytes + 250e3 * 4, t);  // 4 MB/s from now
  const a = m.arriving;
  assert.ok(Math.abs(a.speed - 4e6) < 0.05 * 4e6, `the speed follows a faster line (${a.speed})`);
  assert.equal(secondsLeft(a, a.bytes, 44000), undefined, "nothing left: nothing said");
  assert.equal(leftSaid(secondsLeft(a, a.bytes + 1, 44000)), " · about 1 s left", "never under a second");
  assert.deepEqual([leftSaid(undefined), leftSaid(7.4), leftSaid(33), leftSaid(57.6), leftSaid(61)], ["", " · about 7 s left", " · about 35 s left", " · about 60 s left", " · about 60 s left"]);
  // a fetch begun again (fewer bytes), and a load chosen anew
  report(5, 50000);
  const again = m.arriving;
  assert.deepEqual(again, { began: 50000, first: 5, at: 50000, bytes: 5, moved: 50000 }, "fewer bytes than before: a fetch begun anew");
  report(6, 50000);
  assert.equal(m.arriving, again, "a report at the same time adds nothing to the speed");
  only(m, () => m.chose(second), { model: second, loads: 2, arriving: undefined }, "another model: nothing of the fetch before");
  report(1, 1);
  only(m, () => m.becameReady({ seq_len: 1, backend: "NumPy", threads: 1, pyodide: "" }), { ready: true, longest: 1, readyLine: { backend: "NumPy", threads: 1, pyodide: "" }, arriving: undefined }, "ready: the fetch is over");
  report(1, 1);
  only(m, () => m.failed(false), { arriving: undefined }, "an error: the fetch is over");
  addCase(6);
}
console.log(`page-parts-check: model.ts by itself: what a visit opens with, a choice, ready, the GPU's word, the threads, the benchmark, an error, the site's update; each changes what it says alone`);

// ---- src/page/answer.ts
{
  const a = await fresh("page/answer.ts");
  assert.deepEqual(held(a), { generating: false, answer: null, used: {}, written: "", undrawn: 0, drawnAt: undefined, shape: { markdown: false, thinking: false } }, "nothing is being written as the page starts");
  unassignable(a, "answer.ts");
  const drawn = [];
  const seed = () => (drawn.push(1), 4242);
  const bubble = { bubble: 1 }, settings = { steps: 0, temperature: 0.7, topp: 0.9, repetition_penalty: 1.1 };
  let how = only(a, () => a.answerBegan(bubble, settings, 4096, seed), { generating: true, answer: bubble, used: { ...settings, seed: 4242 } },
    "an answer that samples: its bubble, its settings, and a seed drawn for it");
  assert.equal(how, a.used, "what answerBegan() answers is what the worker is sent: the settings of this run");
  assert.equal(a.answer, bubble, "the bubble is the one handed over");
  assert.deepEqual([drawn.length, settings], [1, { steps: 0, temperature: 0.7, topp: 0.9, repetition_penalty: 1.1 }], "the seed is drawn once, and the page's settings are not written to");
  only(a, () => a.idle(), { generating: false }, "idle: nothing is written any more; the bubble and its settings stay for the line under it");
  only(a, () => a.idle(), {}, "idle twice");
  // T468.3: none while one is being written, and nothing of that one changes
  a.answerBegan(bubble, { ...settings, seed: 9 }, 4096, seed);  // (a fixed seed: none drawn for it)
  assert.equal(only(a, () => a.answerBegan({ bubble: "second" }, { ...settings, seed: 1 }, 4096, seed), {}, "a second answer while one is written changes nothing"),
    undefined, "and is not begun");
  assert.equal(drawn.length, 1, "nor draws a seed");
  a.idle();
  addCase(2);

  // (each answer after the worker went idle, as the page asks: T468.3)
  const begin = (...args: any[]) => (a.idle(), a.answerBegan(...args));
  // a seed the visitor fixed is the seed, and none is drawn
  how = begin(bubble, { ...settings, seed: 7 }, 4096, seed);
  assert.deepEqual([how.seed, drawn.length], [7, 1], "a fixed seed is kept");
  how = begin(bubble, { ...settings, seed: 0 }, 4096, seed);
  assert.deepEqual([how.seed, drawn.length], [0, 1], "the seed 0 is a seed");
  // greedy: no seed, not even a fixed one (showing one would suggest it mattered)
  how = begin(bubble, { ...settings, temperature: 0, seed: 7 }, 4096, seed);
  assert.deepEqual(["seed" in how, drawn.length], [false, 1], "a greedy run has no seed and draws none");
  // the steps: 0 is all of the context and stays 0; more than the context is the context; fewer stay
  for (const [steps, longest, sent] of [[0, 4096, 0], [128, 4096, 128], [4096, 4096, 4096], [5000, 4096, 4096], [300, 256, 256], [-1, 256, 0]]) {
    assert.equal(begin(bubble, { ...settings, steps }, longest, seed).steps, sent, `${steps} steps asked of a context of ${longest}`);
    addCase(1);
  }
  // settings the page has no field for go to the worker as they are (T274)
  how = begin(bubble, { ...settings, top_k: 20, min_p: 0.05, presence_penalty: 1.5 }, 4096, seed);
  assert.deepEqual([how.top_k, how.min_p, how.presence_penalty], [20, 0.05, 1.5]);
  // the next answer's bubble replaces the last one's
  const next = { bubble: 2 };
  begin(next, settings, 4096, seed);
  assert.equal(a.answer, next);
  addCase(4);
}
{
  // T554: the tokens of an answer, drawn at once, then every 8 tokens or 32 ms; a new answer begins with nothing written
  const a = await fresh("page/answer.ts");
  a.answerBegan({}, { steps: 0, temperature: 0 }, 256, () => 1);
  assert.equal(only(a, () => a.wrote("A", 1000), { written: "A", undrawn: 1 }, "the first token"), true, "is drawn at once");
  only(a, () => a.drew(1000), { undrawn: 0, drawnAt: 1000 }, "drawn: nothing undrawn, and when");
  const due = [];
  for (let i = 0; i < 9; i += 1) due.push(a.wrote(String(i), 1001 + i));
  assert.deepEqual(due, [false, false, false, false, false, false, false, true, true], "the eighth token after a draw is drawn (and each after it until one is)");
  assert.equal(a.written, "A012345678");
  a.drew(1010);
  assert.equal(a.wrote("x", 1041), false, "31 ms after a draw: not yet");
  assert.equal(a.wrote("y", 1042), true, "32 ms: drawn");
  a.drew(1042);
  a.idle();  // (T468.3: the next answer after the worker said this one's end)
  const bubble = {};
  only(a, () => a.answerBegan(bubble, { steps: 0, temperature: 0 }, 256, () => 1), { generating: true, answer: bubble, written: "", undrawn: 0, drawnAt: undefined }, "the next answer begins with nothing written or drawn");
  assert.equal(a.wrote("z", 0), true, "and its first token is drawn at once");
  // T669: a translation took characters back: the answer is the text it says now, undrawn
  a.drew(0);
  only(a, () => a.rewrote("y"), { written: "y", undrawn: 1 }, "what a translation took back");
  addCase(3);
}
{
  // T556: how an answer is drawn is said as it begins, a copy of what is handed over, and nothing of it stays to the next
  const a = await fresh("page/answer.ts");
  const drawn = { markdown: true, thinking: true }, bubble = {};
  only(a, () => a.answerBegan(bubble, { steps: 0, temperature: 0 }, 256, () => 1, drawn), { generating: true, answer: bubble, used: { steps: 0, temperature: 0 }, shape: { markdown: true, thinking: true } }, "an answer drawn as Markdown, in a thought");
  assert.notEqual(a.shape, drawn, "the shape is the owner's own");
  a.idle();
  a.answerBegan({}, { steps: 0, temperature: 0 }, 256, () => 1);
  assert.deepEqual(a.shape, { markdown: false, thinking: false }, "an answer that says nothing of it is plain text");
  addCase(2);
}
console.log("page-parts-check: answer.ts by itself: the bubble, the settings of the run (steps within the context, a seed where it samples), idle");

// ---- src/benchmark/running.ts
{
  const r = await fresh("benchmark/running.ts");
  assert.deepEqual(held(r), { current: undefined, sectionAt: 0, runNames: [], runAt: 0, results: {} }, "no run as the page starts, and nothing found");
  unassignable(r, "running.ts");
  only(r, () => r.runEnded(), {}, "an end before any run changes nothing");
  const names = ["device", "cpu", "model"];
  assert.equal(only(r, () => r.runBegan(names, 1000), { runNames: names, runAt: 1000 }, "a run begins: its sections and when; no section runs yet"), true);
  only(r, () => r.sectionBegan("device", 1010), { current: "device", sectionAt: 1010 }, "its first section");
  // one run at a time: a second one is refused and changes nothing (a Run button pressed, ?run= while one goes on)
  assert.equal(only(r, () => r.runBegan(["gpu"], 2000), {}, "a run while one is going on"), false, "is refused");
  only(r, () => r.sectionBegan("cpu", 5000), { current: "cpu", sectionAt: 5000 }, "the next section: the run's own time stays");
  only(r, () => r.runEnded(), { current: undefined }, "the run ended: no section runs; when the last ones began stays for what is written after");
  assert.equal(only(r, () => r.runBegan(["gpu"], 9000), { runNames: ["gpu"], runAt: 9000 }, "another run after it"), true);
  r.sectionBegan("gpu", 9001);
  only(r, () => r.runEnded(), { current: undefined }, "");
  only(r, () => r.runEnded(), {}, "ended twice");
  // T643.14: what the sections found, a new object each time (window.__benchmark.results reads the one there is now)
  const device = { status: "ok", markdown: "| device |" }, cpu = { status: "ok", markdown: "| cpu |" };
  const gpu = { status: "ok", markdown: "| gpu |", data: { found: {} } }, rewritten = { ...gpu, markdown: "| gpu against the CPU |" };
  const before = r.results;
  only(r, () => r.sectionEnded("device", device), { results: { device } }, "a section found this");
  assert.equal(before.device, undefined, "the results held before are as they were");
  only(r, () => r.sectionEnded("gpu", gpu), { results: { device, gpu } }, "another section");
  const held2 = r.results;
  only(r, () => r.sectionEnded("cpu", cpu), { results: { device, gpu, cpu } }, "the CPU section after the GPU's");
  only(r, () => r.gpuRewritten(rewritten), { results: { device, gpu: rewritten, cpu } }, "the GPU section's tables written again: that alone changes");
  assert.equal(held2.gpu, gpu, "the GPU section's result held before is not written over");
  assert.equal(gpu.markdown, "| gpu |", "nor is what was told");
  only(r, () => r.sectionEnded("device", cpu), { results: { device: cpu, gpu: rewritten, cpu } }, "a section run again: its last result");
  only(r, () => r.runBegan(["cpu"], 10000), { runNames: ["cpu"], runAt: 10000 }, "a run begins: what the sections found stays (the report holds them all)");
  r.runEnded();
  addCase(2);
}
console.log("page-parts-check: running.ts by itself: one run at a time, its sections and the times it is told, what the sections found");


}
