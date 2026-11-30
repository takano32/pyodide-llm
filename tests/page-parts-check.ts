// tests/page-parts-check.ts (T378.5): the parts of the two pages' scripts that hold something, each by itself.
//
// What the model page's script keeps has two owners, and /benchmark/'s one. The other parts say what happened, to a
// function of the owner, and read what it holds by the names they import. The owners read nothing of a page (no
// element, no address, no storage, no clock), so Node imports them as the modules they are (Node 26 takes the types
// off a .ts file), with no browser, no worker and no model:
//
//   src/page/model.ts         the model the page has and how far its load has come (T553: and the time its fetch has
//                             left, from the bytes said and the clock the caller hands over): each event changes what it says
//                             and nothing else (the others are compared whole, before and after); events out of their
//                             order do no harm; nothing of it can be assigned from outside
//   src/page/answer.ts        the answer being written: its bubble, the settings it is written with (the steps held to
//                             the context, the seed drawn once where the run samples and gone where it is greedy), and
//                             that it is being written
//   src/benchmark/running.ts  the run of /benchmark/ that is going on: one at a time, its sections and the times it is told,
//                             and what the sections found (T643.14)
//   src/page/opening.ts       the model a visit opens with, in a process of its own for each address and storage (it
//                             reads both as it loads, through address.ts and remembered.ts): the URL's first, then the
//                             one remembered, then the default (T511.6)
//
// What these are still bound to: model.ts to src/models.ts (its DEFAULT_MODEL is what a visit starts with);
// opening.ts to `location` and `localStorage` (stand-ins here). What the page draws of all this is the browsers' to
// see (tests/e2e.ts, tests/bench-check.ts).
//
//   node tests/page-parts-check.ts        (Node only, about a second)
import { fresh as made } from "./fresh.ts";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { DEFAULT_MODEL, MODELS, asksBefore } from "../src/models.ts";

let cases = 0;
// (T584: tests/fresh.ts, on Node and on Bun)
const fresh = (file) => made(new URL(`../src/${file}`, import.meta.url));
// every export that is no function: what the owner holds now
const held = (module) => Object.fromEntries(Object.entries(module).filter(([, value]) => typeof value !== "function").map(([name, value]) =>
  [name, value && typeof value === "object" && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype ? { ...value } : value]));
/** Run `event`, and hold that what the owner holds changed in `changes` and in nothing else. */
function only(module, event, changes, what) {
  const before = held(module);
  const answer = event();
  assert.deepEqual(held(module), { ...before, ...changes }, what);
  cases += 1;
  return answer;
}
const unassignable = (module, what) => {
  for (const name of Object.keys(module)) assert.throws(() => { module[name] = 1; }, { name: "TypeError" }, `${what}: ${name} can be assigned from outside its module`);
  cases += 1;
};
// (T511.6: the default is not the first of the list; second and third are two others)
const first = DEFAULT_MODEL, [second, third] = MODELS.filter((entry) => entry !== first);

// ---- src/page/model.ts
{
  const m = await fresh("page/model.ts");
  assert.deepEqual(held(m), { model: first, loads: 1, ready: false, longest: 256, fromTemplate: undefined, readyLine: undefined, gpuNote: undefined, benchmarking: false, outdated: false, arriving: undefined },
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
    cases += 1;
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
  cases += 2;
}
{
  // T553: the reports of a load's fetch, and the time it has left (remaining.ts: the clock is the caller's)
  const m = await fresh("page/model.ts");
  const { secondsLeft, leftSaid, advanced } = await fresh("page/remaining.ts");
  // (receiver.ts says each report so)
  const report = (bytes, now) => m.arrived(advanced(m.arriving, bytes, now));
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
  cases += 6;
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
  cases += 2;

  // (each answer after the worker went idle, as the page asks: T468.3)
  const begin = (...args) => (a.idle(), a.answerBegan(...args));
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
    cases += 1;
  }
  // settings the page has no field for go to the worker as they are (T274)
  how = begin(bubble, { ...settings, top_k: 20, min_p: 0.05, presence_penalty: 1.5 }, 4096, seed);
  assert.deepEqual([how.top_k, how.min_p, how.presence_penalty], [20, 0.05, 1.5]);
  // the next answer's bubble replaces the last one's
  const next = { bubble: 2 };
  begin(next, settings, 4096, seed);
  assert.equal(a.answer, next);
  cases += 4;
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
  cases += 3;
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
  cases += 2;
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
  cases += 2;
}
console.log("page-parts-check: running.ts by itself: one run at a time, its sections and the times it is told, what the sections found");

// ---- src/page/opening.ts: a process for each visit (address.ts and remembered.ts read the address and the storage as
// they load, and a module is made once)
{
  const large = MODELS.find(asksBefore);
  assert.ok(large && MODELS.length > 2, "the list has a model fetched from Hugging Face anew (past UNASKED_BYTES)");
  const opens = (search, stored) => {
    const script = `
      globalThis.location = { search: ${JSON.stringify(search)} };
      const stored = ${JSON.stringify(stored)};
      if (stored !== null) globalThis.localStorage = { getItem: (name) => (name === "model" ? stored : null) };
      await import(${JSON.stringify(new URL("../src/page/opening.ts", import.meta.url).href)});
      const { model, loads } = await import(${JSON.stringify(new URL("../src/page/model.ts", import.meta.url).href)});
      const { recalled } = await import(${JSON.stringify(new URL("../src/page/remembered.ts", import.meta.url).href)});
      console.log(JSON.stringify({ id: model.id, name: model.name, repo: model.hf?.repo, weights: model.hf?.repo ? model.hf.weights : undefined, note: model.hf?.repo ? model.note : undefined, loads, recalled: recalled?.id ?? null }));`;
    cases += 1;
    return JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" }));
  };
  const kept = (id, was = false) => JSON.stringify({ id, kept: was });
  assert.deepEqual((({ id, name, loads, recalled }) => ({ id, name, loads, recalled }))(opens("", null)), { id: first.id, name: first.name, loads: 1, recalled: null }, "a first visit (and a browser without storage) opens the default");
  assert.equal(opens("", kept("tiny-lm")).id, "tiny-lm", "a visitor who chose tiny-lm before the default changed keeps it (T511.6)");
  assert.deepEqual(opens("", kept(third.id)), { id: third.id, name: third.name, loads: 1, recalled: third.id }, "the model chosen on an earlier visit");
  assert.deepEqual(opens(`?model=${second.id}`, kept(third.id)), { id: second.id, name: second.name, loads: 1, recalled: null }, "the URL's model of the list before the one remembered");
  assert.deepEqual(opens("?model=no-such-model", kept(third.id)), { id: third.id, name: third.name, loads: 1, recalled: third.id }, "a name of no model: the one remembered");
  assert.deepEqual(opens("?model=no-such-model", null).id, first.id, "a name of no model and nothing remembered: the default");
  const fromLink = opens(`?hf=owner/name&model=${second.id}`, kept(third.id));
  assert.deepEqual([fromLink.id, fromLink.name, fromLink.repo, fromLink.recalled], ["local", "owner/name", "owner/name", null], "?hf= before everything");
  assert.deepEqual([fromLink.weights, fromLink.note], ["model.safetensors", "Hugging Face"], "?hf= with no file named is not opened by model.safetensors (until the page has looked at the repository)");
  // T505.3: &file= names the file that is the model, and &revision= the revision, both as names an address may hold
  const named = opens("?hf=owner/name-GGUF&file=name-Q4_K_M.gguf&revision=v1.0", null);
  assert.deepEqual([named.id, named.repo, named.weights, named.note], ["local", "owner/name-GGUF", "name-Q4_K_M.gguf", "Hugging Face · v1.0 · name-Q4_K_M.gguf"], "?hf=&file= does not open the file it names");
  assert.equal(opens("?hf=owner/name&file=", null).weights, "model.safetensors", "an empty &file= names a file");
  for (const file of ["../other/resolve/main/model.gguf", "a/../b.gguf", "name.gguf?download=true", "https://example.com/m.gguf"]) {
    assert.equal(opens(`?hf=owner/name&file=${encodeURIComponent(file)}`, null).id, first.id, `a link opened ${file} as a file of a repository: it goes into the address the worker fetches`);
  }
  assert.equal(opens("", kept(large.id, false)).id, first.id, "a large model that was not kept is not started unasked");
  assert.equal(opens("", kept(large.id, true)).id, large.id, "one that was kept is (index.astro then looks whether it still is)");
  assert.equal(opens("", "not JSON").id, first.id, "something else under the name: the default");
  // T669: an id the list had (PLaMo 3 Translate's two directions, one entry since) opens the entry it is now, from the
  // address and remembered, and one that is a large model fetched anew is as unasked as its entry
  for (const way of ["en-ja", "ja-en"]) {
    assert.equal(opens(`?model=hf-plamo-3-translate-0.8b-${way}`, kept(third.id)).id, "hf-plamo-3-translate-0.8b", `?model= of the former ${way}`);
    assert.equal(opens("", kept(`hf-plamo-3-translate-0.8b-${way}`, true)).id, "hf-plamo-3-translate-0.8b", `the former ${way} remembered`);
  }
  assert.equal(opens("", kept("hf-plamo-3-translate-2b-ja-en", false)).id, first.id, "the former 2B not kept: not started unasked, as its entry");
  // T508.3: what the page keeps of a model (its threads, its GPU's shaders) is under keptAs(): a model of the list by
  // its id, one of ?hf= by its repository, revision and file (a repository's model.safetensors as it was), a folder's
  // by its name
  const keys = JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", `
    globalThis.location = { search: "" };
    const { keptAs, gpuKey } = await import(${JSON.stringify(new URL("../src/page/remembered.ts", import.meta.url).href)});
    const hf = (weights) => ({ id: "local", name: "owner/name", hf: { repo: "owner/name", revision: "main", weights } });
    console.log(JSON.stringify([keptAs({ id: "tiny-lm" }), keptAs(hf("model.safetensors")), keptAs(hf("m-Q8_0.gguf")), keptAs(hf("m-Q4_K_M.gguf")),
      keptAs({ id: "local", name: "a folder" }), gpuKey(hf("m-Q8_0.gguf"))]));`], { encoding: "utf8" }));
  assert.deepEqual(keys, ["tiny-lm", "hf:owner/name@main", "hf:owner/name@main/m-Q8_0.gguf", "hf:owner/name@main/m-Q4_K_M.gguf", "file:a folder", "gpu:hf:owner/name@main/m-Q8_0.gguf"],
    "the GGUF files of one repository, and the models of ?hf=, are kept apart");
  cases += 1;
}
{
  // T643.3: remembered.ts's recall() and keep() are the page's only reads and writes of its storage, and the only two
  // that catch: a storage that is not there, one that throws as it is read or written, a text that is no JSON. What the
  // page keeps of a model stays under the names it had (a visitor's threads and GPU's forms are still read), and what
  // each thing stands in with where nothing is kept
  const remembered = new URL("../src/page/remembered.ts", import.meta.url).href;
  const run = (script) => (cases += 1, JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", `
    globalThis.location = { search: "" };
    // no storage of Node's own: Node 26 has a sessionStorage in memory (and a localStorage that warns)
    for (const name of ["localStorage", "sessionStorage"]) Object.defineProperty(globalThis, name, { value: undefined, configurable: true, writable: true });
    // a storage of a Map's, which says what it was asked; and one that throws at every call
    const made = (thrown) => { const items = new Map(); const asked = [];
      return { items, asked, getItem: (name) => { asked.push(["get", name]); if (thrown) throw new Error("no"); return items.has(name) ? items.get(name) : null; },
        setItem: (name, text) => { asked.push(["set", name]); if (thrown) throw new Error("no"); items.set(name, String(text)); },
        removeItem: (name) => { asked.push(["remove", name]); if (thrown) throw new Error("no"); items.delete(name); } }; };
    const m = await import(${JSON.stringify(remembered)});
    const out = {};
    ${script}
    console.log(JSON.stringify(out));`], { encoding: "utf8" })));
  // recall() and keep(), with the place handed to them
  const by = run(`
    const here = made(false), refusing = made(true);
    const gone = () => { throw new Error("SecurityError: no storage"); };
    out.kept = m.keep("a", "1", () => here);
    out.read = m.recall("a", (text) => text, "otherwise", () => here);
    out.none = m.recall("b", (text) => text, "otherwise", () => here);
    out.taken = [m.keep("a", null, () => here), m.recall("a", (text) => text, "otherwise", () => here)];
    out.refused = [m.keep("a", "1", () => refusing), m.recall("a", (text) => text, "otherwise", () => refusing)];
    out.gone = [m.keep("a", "1", gone), m.recall("a", (text) => text, "otherwise", gone)];
    here.setItem("j", "not JSON");
    out.notJson = m.recall("j", JSON.parse, "otherwise", () => here);
    // (no localStorage at all: Node's own, without a flag; sessionStorage the same)
    out.local = [m.keep("a", "1"), m.recall("a", (text) => text, "otherwise")];
    out.session = [m.keep("a", "1", m.SESSION), m.recall("a", (text) => text, "otherwise", m.SESSION)];`);
  assert.deepEqual(by, { kept: true, read: "1", none: null, taken: [true, null], refused: [false, "otherwise"], gone: [false, "otherwise"], notJson: "otherwise",
    local: [false, "otherwise"], session: [false, "otherwise"] }, "recall() and keep() over a storage, one that refuses, none, and a text that is no JSON");
  // the things the page keeps, under the names they had before T643.3
  const things = run(`
    const store = made(false);
    globalThis.localStorage = store;
    const entry = { id: "tiny-lm" }, hf = { id: "local", name: "owner/name", hf: { repo: "owner/name", revision: "main", weights: "m-Q8_0.gguf" } };
    out.before = [m.threadsFor(entry).remembered, m.gpuFor(entry)];
    m.rememberThreads(entry, "tiny-lm", 4);
    m.rememberThreads(hf, "local", 2);
    m.rememberThreads(hf, "another", 3);
    const cpu = { gbPerSecond: 9 };
    m.rememberAlone(entry, { key: "k0", cpu });
    m.rememberGpu(entry, { type: "gpu", load: 1, note: "", key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", seconds: 1 });
    out.chose = JSON.parse(store.items.get("gpu:tiny-lm"));
    m.rememberAlone(entry, { key: "k2", cpu });
    store.setItem("benchmark:cpu", JSON.stringify(cpu));
    m.rememberUsage(10, 20);
    m.rememberUsage(1, 2);
    m.remember({ id: "tiny-lm" }, true);
    // (a count of threads is kept under bench.ts's name, with this device's cores and browser: by the model's name here)
    const names = Object.fromEntries(["tiny-lm", "hf:owner/name@main/m-Q8_0.gguf", "another"].map((name) => [m.threadsKey(name), \`threads:\${name}\`]));
    out.items = Object.fromEntries([...store.items].map(([name, text]) => [names[name] ?? name, text]));
    out.threads = [m.threadsFor(entry).remembered, m.threadsFor(hf).remembered, m.threadsFor({ id: "another" }).remembered];
    out.after = m.gpuFor(entry);
    const { threadsKey } = await import(${JSON.stringify(new URL("../src/bench.ts", import.meta.url).href)});
    out.threadsKey = m.threadsKey("tiny-lm") === threadsKey("tiny-lm", navigator) && m.threadsKey("tiny-lm").startsWith("threads:tiny-lm:");
    m.remember({ id: "local" });
    out.local = store.items.has("model");
    // something else under the names: read as nothing kept, and written over
    store.setItem("gpu:tiny-lm", "not JSON"); store.setItem("gpu:usage", "{"); store.setItem(m.threadsKey("tiny-lm"), "many");
    out.otherwise = [m.gpuFor(entry), m.threadsFor(entry).remembered];
    m.rememberGpu(entry, { key: "k3", matrices: "M", attention: "A", tokens: "T" });
    m.rememberUsage(1, 1);
    out.over = [store.items.get("gpu:tiny-lm"), store.items.get("gpu:usage")];
    // T296: what a page kept before it (no attention of a token) is read as it stands, goes on with the verdict of the GPU alone, and is
    // written whole when the GPU has chosen a token's attention
    store.setItem("gpu:tiny-lm", JSON.stringify({ key: "k4", matrices: "M", attention: "A", tokens: "T" }));
    out.older = m.gpuFor(entry).remembered;
    m.rememberAlone(entry, { key: "k5", cpu });
    out.olderAlone = JSON.parse(store.items.get("gpu:tiny-lm"));
    m.rememberGpu(entry, { key: "k4", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V" });
    out.olderThen = JSON.parse(store.items.get("gpu:tiny-lm"));`);
  assert.deepEqual(things.before, [0, {}], "nothing kept: no threads, and the GPU's forms, the CPU's speed and the usage unsaid");
  const usage = JSON.parse(things.items["gpu:usage"]);
  delete things.items["gpu:usage"];
  assert.deepEqual(things.items, {
    "threads:tiny-lm": "4", "threads:hf:owner/name@main/m-Q8_0.gguf": "2", "threads:another": "3",
    "gpu:tiny-lm": JSON.stringify({ key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k2", cpu: { gbPerSecond: 9 } } }),
    "benchmark:cpu": JSON.stringify({ gbPerSecond: 9 }), model: JSON.stringify({ id: "tiny-lm", kept: true }),
  }, "the names and texts the page keeps (a model of ?hf= by its repository; the GPU's forms keep the verdict of the GPU alone, and it theirs)");
  assert.ok(things.threadsKey, "the threads' name is bench.ts's, which /benchmark/ reads (T190)");
  assert.deepEqual(usage, { prompt: 10 * 0.8 + 1, written: 20 * 0.8 + 2 }, "the usage is added up, the older decayed (bench.ts's USAGE_DECAY)");
  assert.deepEqual(things.chose, { key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k0", cpu: { gbPerSecond: 9 } } },
    "what the GPU chose keeps the verdict of the GPU alone kept before it (and no more of the report than the forms)");
  assert.deepEqual(things.threads, [4, 2, 3], "the threads read back by the name the next visit asks with");
  assert.deepEqual(things.after, { remembered: { key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k2", cpu: { gbPerSecond: 9 } } },
    cpu: { gbPerSecond: 9 }, usage }, "what the worker is told of the GPU");
  assert.equal(things.local, false, "a model of no id of the list is not remembered (the name is taken away)");
  assert.deepEqual(things.otherwise, [{ cpu: { gbPerSecond: 9 } }, 0], "something else under the names: as nothing kept (and the CPU's speed beside them is still read)");
  assert.deepEqual([JSON.parse(things.over[0]), JSON.parse(things.over[1])], [{ key: "k3", matrices: "M", attention: "A", tokens: "T" }, { prompt: 1, written: 1 }],
    "and written over by what is kept now");
  assert.deepEqual(things.older, { key: "k4", matrices: "M", attention: "A", tokens: "T" }, "T296: what was kept before a token's attention: read as it stands (the worker chooses that attention again)");
  assert.deepEqual(things.olderAlone, { key: "k4", matrices: "M", attention: "A", tokens: "T", alone: { key: "k5", cpu: { gbPerSecond: 9 } } }, "T296: and its other forms stay under the verdict of the GPU alone");
  assert.deepEqual(things.olderThen, { key: "k4", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k5", cpu: { gbPerSecond: 9 } } },
    "T296: written whole once the GPU has chosen a token's attention (under the name the worker's plan.remembered reads)");
  // a storage that throws at every call: nothing is thrown out of the page's parts, and each says its otherwise
  const without = run(`
    globalThis.localStorage = made(true);
    const entry = { id: "tiny-lm" };
    m.rememberThreads(entry, "tiny-lm", 4); m.rememberGpu(entry, { key: "k", matrices: "M", attention: "A", tokens: "T" });
    m.rememberAlone(entry, { key: "k", cpu: {} }); m.rememberUsage(1, 1); m.remember(entry);
    out.read = [m.threadsFor(entry).remembered, m.gpuFor(entry)];
    out.asked = globalThis.localStorage.asked.length;`);
  assert.deepEqual(without.read, [0, {}], "a storage that throws: no threads, nothing of the GPU");
  assert.ok(without.asked >= 9, "and it was asked");
}
{
  // T520: thought.ts by itself: an answer's thought where the format opened it or the model did, its end, and its line
  const { thoughtOf, thoughtLine } = await fresh("page/thought.ts");
  const none = { thought: null, closed: false };
  assert.deepEqual(thoughtOf("Hello <think>", false), { ...none, answer: "Hello <think>" }, "an answer that does not begin with a thought is all answer");
  assert.deepEqual(thoughtOf("", true), { thought: "", closed: false, answer: "" }, "a format that opened the thought: nothing written yet is an empty thought");
  assert.deepEqual(thoughtOf("\nLet me see.\n", true), { thought: "Let me see.\n", closed: false, answer: "" }, "a thought that goes on");
  assert.deepEqual(thoughtOf("\nLet me see.\n</think>\n\nTokyo.", true), { thought: "Let me see.", closed: true, answer: "Tokyo." }, "a thought the format opened, closed");
  assert.deepEqual(thoughtOf("<think>\nHm.\n</think>\n\nTokyo. </think> again", false), { thought: "Hm.", closed: true, answer: "Tokyo. </think> again" }, "a thought the model opened (Qwen3's thinking form): it ends at its first closing mark");
  assert.deepEqual(thoughtOf("\nso 17 × 4</think>\n</think>\n\n408.", true), { thought: "so 17 × 4", closed: true, answer: "408." }, "a thought the budget closed and the model closed once more");
  assert.deepEqual(thoughtOf("<think>\n\n</think>\n\nTokyo.", true),{ thought: "", closed: true, answer: "Tokyo." }, "an empty thought (its opening mark written again) before the answer");
  // T592.1: harmony's analysis channel, which the format opens, its <|end|>, and the final channel's message after it
  const { opensThought } = await fresh("page/thought.ts");
  assert.deepEqual(["…<|start|>assistant<|channel|>analysis<|message|>", "…<think>\n", "…<|start|>assistant<|channel|>final<|message|>", "Hello"].map(opensThought),
    [true, true, false, false], "the formats that open a thought: <think> and the analysis channel, not the final one");
  const final = "<|start|>assistant<|channel|>final<|message|>";
  assert.deepEqual(thoughtOf("Let me see.", true), { thought: "Let me see.", closed: false, answer: "" }, "harmony's thought that goes on");
  assert.deepEqual(thoughtOf(`Let me see.<|end|>${final}東京です。`, true), { thought: "Let me see.", closed: true, answer: "東京です。" }, "harmony's thought, closed, and its answer in the final channel");
  assert.deepEqual(thoughtOf("Let me see.<|end|><|start|>assistant<|channel|>", true), { thought: "Let me see.", closed: true, answer: "" }, "the final channel's start while it is written is no answer yet");
  assert.deepEqual(thoughtOf(" Hm.<|end|><|start|> assistant<|channel|> final<|message|> Tokyo.", true), { thought: "Hm.", closed: true, answer: "Tokyo." }, "T592.2: the final channel's start with a space before its words, as llm-jp-4 8B thinking writes it");
  assert.deepEqual(thoughtOf("Hm.<|end|><|start|> assist", true), { thought: "Hm.", closed: true, answer: "" }, "T592.2: a word of the final channel's start, half written");
  assert.deepEqual(thoughtOf("Hm.<|end|><|start|> user", true), { thought: "Hm.", closed: true, answer: "<|start|> user" }, "T592.2: another turn's start is no final channel");
  assert.deepEqual(thoughtOf("Hm.<|end|>Tokyo.", true), { thought: "Hm.", closed: true, answer: "Tokyo." }, "an answer without the final channel's start is all answer");
  assert.deepEqual(thoughtOf("Hm. <|end|> then </think> x", true).thought, "Hm.", "of two kinds the closing mark that comes first ends it");
  // T614: PLaMo 3's marks, which PLaMo 3 610M Fin Instruct writes itself after its format's header (as it wrote them)
  assert.deepEqual(thoughtOf("<|plamo:begin_think:plamo|>まず、富士山です。<|plamo:end_think:plamo|>日本で最も高い山は**富士山**です。", false),
    { thought: "まず、富士山です。", closed: true, answer: "日本で最も高い山は**富士山**です。" }, "PLaMo 3's thought the model opened, closed, and its answer");
  assert.deepEqual(thoughtOf("<|plamo:begin_think:plamo|>The user asks", false), { thought: "The user asks", closed: false, answer: "" }, "PLaMo 3's thought that goes on");
  assert.equal(opensThought("…<|plamo:tag|>assistant<|plamo:key|>functions<|plamo:val|>think<|plamo:msg|>"), false, "PLaMo 3's format leaves the thought to the model");
  assert.deepEqual([thoughtLine(false), thoughtLine(true)], ["Thinking…", "Thought"], "while it goes on, and once it closed");
  assert.deepEqual([thoughtLine(true, { thought: 412, thought_cut: false }), thoughtLine(true, { thought: 1, thought_cut: false }),
    thoughtLine(true, { thought: 3000, thought_cut: true }), thoughtLine(false, { thought: 80, thought_cut: false }), thoughtLine(true, { thought: null, thought_cut: false })],
  ["Thought for 412 tokens", "Thought for 1 token", "Thought for 3000 tokens, up to its limit", "Thought for 80 tokens, not finished", "Thought"], "at the answer's end, by the engine's count");
  // T614: the engine's None reaches the page as undefined (a thought the page folds and the engine did not follow)
  assert.deepEqual([thoughtLine(true, { thought: undefined, thought_cut: false }), thoughtLine(false, { thought: undefined, thought_cut: false })],
    ["Thought", "Thinking…"], "no count of the engine's: no number said");
  cases += 1;
}
console.log(`page-parts-check: thought.ts by itself: a thought, its end and its line`);

// ---- T411: folder.ts by itself: the models the page makes of the files of the visitor's disk (Node has File)
{
  const { isLocalConverted, openHuggingFace, openLegacy } = await fresh("page/folder.ts");
  const file = (name, size, text) => new File([text ?? new Uint8Array(size)], name);
  // the legacy form: the larger of the two is the checkpoint, its size the note's MB; a .json beside them is the settings
  const legacy = await openLegacy([file("tok512.bin", 6000), file("stories260K.bin", 1_100_000)], () => assert.fail("asked of a small file"));
  assert.deepEqual([legacy.name, legacy.note, legacy.file.name, legacy.tokenizerFile.name, legacy.bytes, legacy.prompt, legacy.generation],
    ["stories260K.bin", "local · 1 MB", "stories260K.bin", "tok512.bin", 1_100_000, "Once upon a time", { steps: 0, temperature: 0.0 }], "two files of llama2.c's form");
  const named = await openLegacy([file("a.bin", 3_400_000), file("settings.json", 0, JSON.stringify({ name: "Mine", options: { bias: true }, prompt: "Hi" })), file("t.bin", 10)], () => true);
  assert.deepEqual([named.name, named.note, named.options, named.prompt], ["Mine", "local · 3 MB", { bias: true }, "Hi"], "and the settings of a .json");
  for (const chosen of [[file("a.bin", 10)], [file("a.bin", 10), file("b.bin", 5), file("c.bin", 1)]]) {
    await assert.rejects(openLegacy(chosen, () => true), /Choose two files together: the checkpoint and its tokenizer\.bin/, `${chosen.length} files`);
  }
  // a checkpoint of more than a GB is asked about (its size is a File's: none is made here)
  const large = Object.defineProperty(file("big.bin", 0), "size", { value: 2.5e9 });
  const questions = [];
  assert.equal(await openLegacy([large, file("t.bin", 10)], (question) => { questions.push(question); return false; }), undefined, "declined: no model");
  assert.equal((await openLegacy([large, file("t.bin", 10)], () => true)).bytes, 2.5e9, "taken");
  assert.deepEqual(questions, ["big.bin has 2.5 GB. That may be more than this browser can hold. Read it anyway?"]);
  // what Hugging Face publishes: the weights' size is the note's MB
  const hf = await openHuggingFace([file("model.safetensors", 12_600_000), file("config.json", 0, "{}"), file("tokenizer.json", 0, "{}")]);
  assert.deepEqual([hf.name, hf.note, hf.hf.weights], ["model.safetensors", "local · Hugging Face · 13 MB", "model.safetensors"], "a folder of Hugging Face's files");
  await assert.rejects(openHuggingFace([file("model.safetensors", 10), file("config.json", 0, "{}")]), /A Hugging Face model needs three files together/, "no tokenizer");
  // T410: one .gguf file alone (or with optional settings .json) opens without config.json or a tokenizer
  const gguf = await openHuggingFace([file("Tiny.GGUF", 2_400_000)]);
  assert.deepEqual([gguf.name, gguf.note, gguf.hf.weights], ["Tiny.GGUF", "local · GGUF · 2 MB", "Tiny.GGUF"], "one .gguf file");
  const ggufSet = await openHuggingFace([file("tiny.gguf", 2_400_000), file("settings.json", 0, JSON.stringify({ name: "My GGUF" }))]);
  assert.equal(ggufSet.name, "My GGUF", "one .gguf file with settings.json");
  assert.equal(isLocalConverted([file("tiny.gguf", 10)]), true, "one .gguf routes to openHuggingFace");
  assert.equal(isLocalConverted([file("a.gguf", 10), file("b.gguf", 10)]), false, "two .gguf files do not");
  await assert.rejects(openHuggingFace([file("a.gguf", 10), file("b.gguf", 10)]), /A Hugging Face model needs three files together/, "two .gguf files rejected with the gate sentence");
  cases += 9;
}
{
  // T468.1: heard.ts, what the page reads of a report first: a late report of a cancelled load is passed over, and
  // only the reports that end a piece of the worker's work give the page its buttons back. Every kind of report the
  // contract has (contracts/messages.ts's FromWorker) is asked, so a kind added there is asked too
  const { ofThisLoad, endsWork } = await fresh("page/heard.ts");
  const { contract } = await import("./contracts.ts");
  assert.deepEqual([ofThisLoad({ type: "status", load: 3 }, 3), ofThisLoad({ type: "status", load: 2 }, 3), ofThisLoad({ type: "threads" }, 3)],
    [true, false, true], "a report of this load is read, one of a load before it is not, and one of no load is");
  const kinds = [...contract("messages.ts").membersOf("FromWorker").keys()].sort();
  // T641.18: the second copy of heard.ts's ENDS, and of the reports that come in the middle of a piece of work. A kind
  // added to FromWorker is in neither and fails here: whoever adds it says which it is (an end read as the middle keeps
  // the buttons off for good, and the middle read as an end gives them back while the worker is busy)
  const ENDS = ["bench", "done", "error", "paths", "ready"];
  const MIDDLE = ["chunk", "cut", "gpu", "gpu-alone", "progress", "status", "threads", "threads-compared", "token", "updated", "withdrawn"];
  assert.deepEqual(ENDS.filter((type) => MIDDLE.includes(type)), [], "no report is both an end of a piece of work and in the middle of one");
  assert.deepEqual([...ENDS, ...MIDDLE].sort(), kinds,
    `every report of contracts/messages.ts's FromWorker (${kinds.join(", ")}) is in ENDS or MIDDLE of this check, and no other`);
  assert.deepEqual(kinds.filter((type) => endsWork({ type })), ENDS, "heard.ts's ENDS are the ends of a piece of work of this check");
  // (receiver.ts reads elements at its top, and Node cannot import it: its text asks the two, first and last, and the
  // row of the report's type between them)
  const { literalKeys, treeOf, walk } = await import("./contracts.ts");
  const receiverFile = fileURLToPath(new URL("../src/page/receiver.ts", import.meta.url));
  const receiver = (await import("node:fs")).readFileSync(receiverFile, "utf8");
  const handler = receiver.slice(receiver.indexOf("worker.onmessage = ({ data }) => {"));
  assert.ok(/^worker\.onmessage = \(\{ data \}\) => \{\n(\s*\/\/[^\n]*\n)*\s*if \(!ofThisLoad\(data, loads\)\) \{\n\s*return;\n\s*\}\n\s*if \(hear\(data\.type, data\) === "away"\) return;\n/.test(handler),
    "receiver.ts passes over another load's report before anything else, then does what the row of its type says");
  assert.ok(/\n  if \(endsWork\(data\)\) \{\n/.test(handler), "receiver.ts gives the page back its buttons where a report ends a piece of work");
  // T643.2: the rows of the table are the kinds of the contract, one each (tsc holds the same through the table's type;
  // this holds it where the table's type were cast away)
  let rows;
  walk(treeOf(receiverFile, (file) => file).program, (node) => {
    if (node.type === "VariableDeclarator" && node.id.name === "HEARD") rows = literalKeys(node.init);
  });
  assert.deepEqual([[...rows.keys].sort(), rows.unknown], [kinds, 0], "receiver.ts's HEARD has a row for every kind of report, and no other");
  // T643.26: the error row's branch that takes the service worker away (only where Pyodide did not load under it:
  // no e2e steps there) tries again only once its mark is written (T643.3), and says "away": a page that reloads
  // must not go on to the error's bubble nor to endsWork (the row's type, void | "away", lets a missing return by)
  const error = receiver.slice(receiver.indexOf("function heardError("), receiver.indexOf("\n}\n", receiver.indexOf("function heardError(")));
  assert.ok(/\n  const fallback = data\.pyodide && self\.crossOriginIsolated && !recall\("coi-fallback", [^\n]*\) && keep\("coi-fallback", "1", SESSION\);\n  if \(fallback\) \{\n/.test(error),
    "receiver.ts's error row takes the service worker away only once, where its mark could be written");
  const branch = error.slice(error.indexOf("  if (fallback) {\n"));
  assert.ok(/\n    return "away";\n  \}\n/.test(branch.slice(0, branch.indexOf("\n  }\n") + 5)) && branch.indexOf("message(") > branch.indexOf('return "away";'),
    "receiver.ts's error row says \"away\" where it takes the service worker away, before the error's bubble");
  cases += 5;
}
{
  // T641.15: the keys of each report against what the pages read of it. worker-modules-check holds the type's keys to
  // what the worker posts; this holds them to what a page does with them: a key the worker says and nothing reads is
  // in the type and written by the worker for nobody, and a key a page reads that the worker stops saying fails here
  // as well as in tsc. What a page reads of a report: what its row of receiver.ts's HEARD reads, followed into the
  // functions of src/page/ it is handed to (lines.ts, model.ts, draw.ts, remembered.ts), and heard.ts's two that every
  // report goes through first; /benchmark/'s paths, src/benchmark/tables/path.ts's two that take it whole (src/benchmark/model.ts
  // hands them what the worker said). Where a report goes that is not followed is listed, and must be (HANDED)
  const { contract, heardOff, treeOf, walk } = await import("./contracts.ts");
  const fs = await import("node:fs");
  const folder = (name) => {
    const place = fileURLToPath(new URL(`../src/${name}/`, import.meta.url));
    return fs.readdirSync(place).filter((file) => file.endsWith(".ts")).sort().map((file) => treeOf(file, (one) => place + one));
  };
  const page = folder("page"), bench = folder("benchmark/tables");
  const pageReads = heardOff(page), benchReads = heardOff(bench);
  const declared = contract("messages.ts").membersOf("FromWorker");
  // where a report goes and is not followed: what heardOff() says of it -> why
  const HANDED = { "receiver.ts: assigned to …__ready": "ready, to tests/e2e.ts and tests/blocks-in-browser.ts (window.__ready): the keys it reads are ELSEWHERE's" };
  // the keys no page reads, by the kind: why each is in the type all the same
  const e2e = fs.readFileSync(fileURLToPath(new URL("./e2e.ts", import.meta.url)), "utf8");
  const ELSEWHERE = {
    ready: Object.fromEntries(["heap", "keptIn", "keptMiss", "widened"].map((key) => [key, "tests/e2e.ts reads it off window.__ready"])),
    done: { prompt_seconds: "Python's generate() says it (Stats are its stats: worker-modules-check); the page says the prompt's tok/s" },
    gpu: { tablePieces: "forward/gpuside.ts says it (T209): tests/gpu-check/harness.js reads it off engine.gpuReady, nothing off the page" },
    "threads-compared": { model: "the page reads the verdicts of the model it loads, and threads' model alone" },
  };
  for (const key of Object.keys(ELSEWHERE.ready)) assert.match(e2e, new RegExp(`\\?\\.${key}\\b`), `tests/e2e.ts reads ${key} off window.__ready no more: ELSEWHERE says it does`);
  const receiverTree = page.find(({ file }) => file === "receiver.ts");
  let table;
  walk(receiverTree.program, (node) => {
    if (node.type === "VariableDeclarator" && node.id.name === "HEARD") table = node.init;
  });
  const first = ["ofThisLoad", "endsWork"].map((name) => pageReads(name));
  const handed = new Set(), lines = [];
  for (const property of table.properties) {
    const kind = property.key.name ?? property.key.value, row = property.value;
    const readings = [...first, row.type === "Identifier" ? pageReads(row.name) : pageReads(row, 0, "receiver.ts"),
      ...(kind === "paths" ? [benchReads("pathTable"), benchReads("pathWarnings")] : [])];
    const read = new Set(readings.flatMap(({ keys }) => [...keys]));
    readings.forEach(({ handed: where }) => where.forEach((one) => handed.add(one)));
    // (heard.ts reads every report's load, which a report of no load has not: `load?: undefined`, which the type's
    // keys leave out; tsc holds what the rows read, and this as well)
    const own = new Set(readings.slice(first.length).flatMap(({ keys }) => [...keys]));
    own.delete("type");
    const keys = declared.get(kind), more = ELSEWHERE[kind] ?? {};
    const unread = [...keys].filter((key) => !read.has(key) && !(key in more)), untyped = [...own].filter((key) => !keys.has(key));
    const stale = Object.keys(more).filter((key) => read.has(key) || !keys.has(key));
    if (unread.length) lines.push(`"${kind}": in the type, posted by the worker, and read by no page: ${unread.join(", ")}`);
    if (untyped.length) lines.push(`"${kind}": read by a page and not in the type: ${untyped.join(", ")}`);
    if (stale.length) lines.push(`"${kind}": listed in ELSEWHERE as read by no page, and a page reads it now or the type has it no more: ${stale.join(", ")}`);
  }
  assert.deepEqual(lines, [], "the keys of each report of contracts/messages.ts's FromWorker, to what the pages read of it");
  assert.deepEqual([...handed].sort(), Object.keys(HANDED).sort(), "where a report goes that this check does not follow (HANDED)");
  cases += 2;
}
{
  // T468.2: lines.ts, the status line's words: a ready model's, and a load's as it fetches and converts
  const { readyStatus, progressLine } = await fresh("page/lines.ts");
  const { SLOWER } = await fresh("runtime/updated.ts");
  const ready = { name: "Tiny", backend: "SIMD kernels, int8, relaxed SIMD", threads: 1, pyodide: "314.0.7", gpuTest: false, outdated: false };
  assert.equal(readyStatus(ready), "Tiny · SIMD kernels, int8, relaxed SIMD · Pyodide 314.0.7", "one thread, no GPU, a page of this build");
  assert.equal(readyStatus({ ...ready, threads: 4, gpuNote: "prompts on WebGPU" }), "Tiny · SIMD kernels, int8, relaxed SIMD, 4 threads, prompts on WebGPU · Pyodide 314.0.7",
    "the threads where more than one, then what the GPU takes");
  assert.equal(readyStatus({ ...ready, gpuTest: true }), readyStatus(ready), "?gpuTest=on says nothing where the GPU says nothing");
  assert.equal(readyStatus({ ...ready, gpuNote: "prompts on WebGPU", gpuTest: true, outdated: true }),
    `Tiny · SIMD kernels, int8, relaxed SIMD, prompts on WebGPU (gpuTest) · Pyodide 314.0.7 · ${SLOWER}`, "the tests' flag after the GPU's words, and an old page's words last");
  const progress = { name: "Tiny", received: 2.5e6, total: 10e6 };
  assert.equal(progressLine(progress), "Tiny: 2.5 / 10.0 MB", "what has arrived of how much");
  assert.equal(progressLine({ ...progress, perSecond: 1.25e6, converted: 0.237 }), "Tiny: 2.5 / 10.0 MB · 1.3 MB/s · 23 % converted",
    "T119: how fast, and the share converted apart (rounded down)");
  assert.equal(progressLine({ ...progress, received: 0, converted: 0.5 }), "Tiny: 50 % converted", "a file of the visitor's disk: the share alone");
  assert.equal(progressLine({ ...progress, received: 0 }), "Tiny: 0.0 / 10.0 MB", "nothing yet, nothing converted: the bytes");
  cases += 8;
}
{
  // T643.4: lines.ts, the load's breakdown, the GPU's line in it, and the line under an answer (which tests/e2e.ts reads
  // with the expressions below: the second copy of them is here)
  const { seconds, loadLines, gpuLine, onGpu, onGpuSampled, answerMeta } = await fresh("page/lines.ts");
  assert.deepEqual([seconds(1.234), seconds(9.999), seconds(10), seconds(12.34)], ["1.23 s", "10.00 s", "10.0 s", "12.3 s"], "two decimals under 10 seconds, one above");
  const ready = { seconds: { pyodide: 1.5, download: 2.25, construct: 0.5 }, overlapped: false, fromCache: false };
  assert.deepEqual(loadLines(ready, {}), ["Pyodide 1.50 s · download 2.25 s", "Llama() 0.50 s"], "a model of the site");
  assert.deepEqual(loadLines(ready, { translation: { folder: "", model: "", source: "", target: "", from: "en", to: "ja" } }),
    ["Pyodide 1.50 s · download 2.25 s", "translation() 0.50 s"], "a translation model (T648.4)");
  assert.deepEqual(loadLines({ ...ready, overlapped: true }, { file: {} })[0], "Pyodide 1.50 s · read 2.25 s (at the same time)", "a file of the visitor's disk, fetched with Pyodide");
  assert.deepEqual(loadLines({ ...ready, notKept: "no room" }, { hf: {} }), ["Pyodide 1.50 s · fetch and conversion 2.25 s", "not kept for the next visit: no room", "Llama() 0.50 s"],
    "a model of Hugging Face, and why it is not kept");
  assert.equal(loadLines({ ...ready, fromCache: true }, { hf: {} })[0], "Pyodide 1.50 s · from the cache of this browser 2.25 s", "a model of Hugging Face kept from a visit before");
  const gpu = { seconds: 3, matrices: "DP4A", remembered: false, attention: "flash attention tiles" };
  assert.equal(gpuLine(gpu), "WebGPU 3.00 s · DP4A · flash attention tiles", "the GPU's forms, timed now");
  assert.equal(gpuLine({ ...gpu, remembered: true, tokens: "fused" }), "WebGPU 3.00 s · DP4A (remembered) · flash attention tiles · a token by fused", "remembered, and a token's form");
  const done = { tokens: 60, prompt_tokens: 20, sampled: 41, tokens_per_second: 50.04, prompt_tokens_per_second: 200, first_token_seconds: 0.25, seconds: 1.2, threads: 1 };
  assert.deepEqual([onGpu(done), onGpuSampled(done)], ["", ""], "nothing on the GPU, nothing said");
  assert.deepEqual([onGpu({ ...done, gpuTokens: 20 }), onGpuSampled({ ...done, gpuSampled: 41 }), onGpu({ ...done, gpuTokens: 16 }), onGpuSampled({ ...done, gpuSampled: 40 })],
    [" on WebGPU", " on WebGPU", " (16 on WebGPU)", " (40 on WebGPU)"], "all of them on the GPU, or how many");
  // (a seed is said where the answer sampled alone: a greedy one written with a seed fixed has none)
  const greedy = answerMeta(done, { seed: 7 }, "Tiny");
  assert.deepEqual(greedy, { summary: "Tiny · 60 tokens · 50.0 tok/s · greedy",
    breakdown: ["first token 0.25 s", "prompt 20 tokens · 200.0 tok/s", "generated 40 tokens · 50.0 tok/s · 1.20 s in all"], seed: undefined }, "a greedy answer on one thread");
  const sampled = answerMeta({ ...done, threads: 4, gpuTokens: 20 }, { temperature: 0.7, seed: 42 }, "Tiny");
  assert.deepEqual([sampled.summary, sampled.breakdown[1], sampled.seed], ["Tiny · 60 tokens · 50.0 tok/s · 4 threads · temp 0.7", "prompt 20 tokens on WebGPU · 200.0 tok/s", 42],
    "a sampled answer on 4 threads, its prompt on the GPU, and its seed");
  // (tests/e2e.ts's expressions: "tok/s" in the summary, the breakdown's lines of the prompt and of the tokens written)
  for (const { summary, breakdown } of [greedy, sampled]) {
    assert.ok(/tok\/s/.test(summary), summary);
    assert.equal(breakdown.filter((t) => /^prompt \d/.test(t)).length, 1, "one line of the prompt");
    assert.equal(breakdown.filter((t) => /^generated \d/.test(t)).length, 1, "one line of the tokens written");
  }
  cases += 13;
}
{
  // T669: translating.ts, what a model that translates with PLaMo 3 Translate's request is asked, and lines.ts's words of it
  const { TARGETS, FORMS, formable, translateAsked, withoutLast } = await fresh("page/translating.ts");
  const { partLine, CUT_MARK, translatedSaid, answerMeta } = await fresh("page/lines.ts");
  assert.deepEqual(TARGETS.slice(0, 3), [{ code: "auto", said: "Japanese ⇄ English (automatic)" }, { code: "ja", said: "Japanese — 日本語" }, { code: "en", said: "English" }],
    "the automatic one first, then the card's languages by their English names and their own (one where the two are one)");
  assert.deepEqual([TARGETS.length, TARGETS.at(-1)], [55, { code: "ja-easy", said: "Easy Japanese — やさしい日本語" }], "the 53 and easy Japanese, last");
  assert.equal(new Set(TARGETS.map(({ code }) => code)).size, TARGETS.length, "each code once");
  assert.deepEqual(FORMS.map(({ code }) => code), ["", "polite", "plain"], "no form, polite, plain");
  assert.deepEqual(["auto", "ja", "en", "ja-easy"].map(formable), [true, true, false, false], "a form into Japanese alone (and the automatic, which may be)");
  assert.deepEqual([translateAsked("ja", "polite"), translateAsked("auto", "plain"), translateAsked("en", "polite"), translateAsked("ja-easy", "plain")],
    [{ target: "ja", form: "polite" }, { target: "auto", form: "plain" }, { target: "en" }, { target: "ja-easy" }], "a form only where it may be");
  assert.deepEqual([translateAsked(undefined, undefined), translateAsked("xx", "polite"), translateAsked("ja", "rude"), translateAsked(null, "")],
    [{ target: "auto" }, { target: "auto", form: "polite" }, { target: "ja" }, { target: "auto" }], "what the field has not: the automatic one, no form");
  // (a character past U+FFFF is one of Python's, two of a JavaScript string's)
  assert.deepEqual([withoutLast("a𠮷b", 1), withoutLast("a𠮷b", 2), withoutLast("a𠮷b", 3), withoutLast("a𠮷", 1), withoutLast("ab", 5), withoutLast("ab", 0)],
    ["a𠮷", "a", "", "a", "", "ab"], "the last code points taken back, a surrogate pair whole");
  assert.deepEqual([partLine(1, 5), CUT_MARK], ["Translating part 2 of 5…", " […]"], "the owner's words: a part of how many, the mark of a cut");
  assert.deepEqual([translatedSaid({}), translatedSaid({ chunks: 1 }), translatedSaid({ chunks: 5, retries: 3, cut: 1 }), translatedSaid({ chunks: 2, retries: 1, cut: 2 })],
    ["", "", " · 5 parts · 3 parts translated again · 1 sentence cut", " · 2 parts · 1 part translated again · 2 sentences cut"], "a translation's parts, those translated again and the cuts, by their numbers");
  const done = { tokens: 60, prompt_tokens: 20, sampled: 41, tokens_per_second: 50.04, prompt_tokens_per_second: 200, first_token_seconds: 0.25, seconds: 1.2, threads: 1, chunks: 5, retries: 0, cut: 1 };
  assert.equal(answerMeta(done, {}, "PLaMo").summary, "PLaMo · 60 tokens · 50.0 tok/s · greedy · 5 parts · 1 sentence cut", "under the translation, after the settings");
  cases += 12;
}
{
  // T670: translating.ts's glossary (a line a pair, by any of the four separators, comments and empty lines none, the
  // lines not read said by their numbers), the fold's words, and what a translation is asked with besides its target
  const { GLOSSARY_SEPARATORS, glossaryOf, unreadSaid, moreSaid, extrasAsked } = await fresh("page/translating.ts");
  assert.deepEqual(GLOSSARY_SEPARATORS, ["\t", "=>", "→", "="], "tanakh's separators: a tab, =>, → and =");
  const text = ["PLaMo = プラモ", "  Tokyo\t東京  ", "cat => 猫", "dog → 犬", "", "   ", "# a comment = not a pair", "  #indented", "a=b=c",
    "x => y = z", "no separator", " = nothing before", "nothing after =>", "C# = シーシャープ", "\r"].join("\n");
  const { pairs, unread } = glossaryOf(text);
  assert.deepEqual(pairs, [["PLaMo", "プラモ"], ["Tokyo", "東京"], ["cat", "猫"], ["dog", "犬"], ["a", "b=c"], ["x", "y = z"], ["C#", "シーシャープ"]],
    "each separator, the sides trimmed, the first separator of a line (=> before = at one place), a # inside a term kept");
  assert.deepEqual(unread, [11, 12, 13], "the lines with no separator or an empty side, by their numbers from 1");
  // (tanakh's reads the line trimmed: a tab that only indents is no separator, and one that ends a term alone is none)
  assert.deepEqual(glossaryOf(" \tindented = pair\nalone\t\n\t= nothing"), { pairs: [["indented", "pair"]], unread: [2, 3] }, "the line is trimmed before its separator is looked for");
  assert.deepEqual(glossaryOf("a = b\r\nc = d\re = f"), { pairs: [["a", "b"], ["c", "d"], ["e", "f"]], unread: [] }, "any line break");
  assert.deepEqual(glossaryOf(""), { pairs: [], unread: [] }, "nothing typed: no pair");
  assert.deepEqual([unreadSaid([]), unreadSaid([3]), unreadSaid([3, 5]), unreadSaid([1, 2, 4])],
    ["", "Line 3 is not read: write a term, then = and its translation.", "Lines 3 and 5 are not read: write a term, then = and its translation.",
      "Lines 1, 2 and 4 are not read: write a term, then = and its translation."], "the lines not read, by their numbers");
  assert.deepEqual([moreSaid("", 0), moreSaid("  ", 1), moreSaid("x", 0), moreSaid("x", 3)],
    ["Context and glossary", "Context and glossary (1 term)", "Context and glossary (context)", "Context and glossary (context, 3 terms)"], "the fold says what it holds");
  assert.deepEqual([extrasAsked("", ""), extrasAsked(" \n ", "# only\nno pair"), extrasAsked(" a camera's manual ", "a = b\nbad")],
    [{}, {}, { context: " a camera's manual ", glossary: [["a", "b"]] }], "a context with more than whitespace, as typed; the glossary's pairs where it has any");
  // what is kept (target.ts): the target and the form under "translate" (translateAsked() has nothing else: above), the
  // glossary as typed under "glossary", and never the context
  const fs = await import("node:fs");
  const target = fs.readFileSync(fileURLToPath(new URL("../src/page/target.ts", import.meta.url)), "utf8")
    .split("\n").filter((line) => !/^\s*(\/\/|\/\*\*|\*)/.test(line)).join("\n");  // (its code: no comment)
  assert.deepEqual([...target.matchAll(/\bkeep\(([^;]*)\);/g)].map(([, said]) => said),
    ['"translate", JSON.stringify(targetAsked())', '"glossary", glossary.value || null'], "target.ts keeps the target, the form and the glossary alone");
  assert.deepEqual([...target.matchAll(/\brecall\("(\w+)"/g)].map(([, name]) => name), ["translate", "glossary"], "and reads back those");
  cases += 9;
}
console.log(`page-parts-check: folder.ts by itself: the models of a folder, of llama2.c's form and of Hugging Face's`);
{
  // T643.7: fields.ts, the generation settings' tables: what a link sets of them (each setting the worker is sent:
  // tsc holds LIMITS to Sampled's keys), and the sheet's fields, which index.astro's markup must have
  const { LIMITS, linkSettings, FIELDS, changedFrom, defaults } = await fresh("page/fields.ts");
  const link = (search) => linkSettings(new URLSearchParams(search));
  // (the second copy of the URL's names, as links that are out in the world say them)
  assert.deepEqual(Object.keys(LIMITS), ["temperature", "topp", "steps", "repetition_penalty", "seed", "top_k", "min_p", "presence_penalty", "thinking"],
    "the names a link may set");
  assert.deepEqual(link("temperature=0.7&seed=1234&steps=128"), { temperature: 0.7, steps: 128, seed: 1234 }, "T43's link");
  assert.deepEqual(link("temperature=0.25&seed=1233.5&steps=127.6"), { temperature: 0.25, steps: 128, seed: 1234 }, "steps and the seed are whole numbers, the temperature is not");
  assert.deepEqual(link("topp=0.05&repetition_penalty=2&top_k=20.4&min_p=0.05&presence_penalty=1.5&thinking=511.6"),
    { topp: 0.05, repetition_penalty: 2, top_k: 20, min_p: 0.05, presence_penalty: 1.5, thinking: 512 }, "the ends of a range are in it; whole ones are rounded");
  assert.deepEqual(link("temperature=1.51&topp=0.04&seed=-1&steps=x&min_p=&repetition_penalty=Infinity&seed=4294967296"), { min_p: 0 },
    "outside a range, not a number, or infinite: left out (an empty value is 0, as Number reads it)");
  assert.deepEqual(link("kernel=off&model=tiny-lm"), {}, "no setting, nothing set");
  const usual = defaults({ generation: { steps: 0, temperature: 0.7 } });
  assert.deepEqual(usual, { topp: 0.9, repetition_penalty: 1.0, steps: 0, temperature: 0.7 }, "a model's own settings: its card's over the page's");
  assert.deepEqual([changedFrom({ ...usual, steps: 4096 }, usual, 4096), changedFrom({ ...usual, steps: 5000 }, usual, 4096), changedFrom(usual, usual, 4096)],
    [false, false, false], "all of the context, as 0 or as its length, is the same setting");
  assert.deepEqual([changedFrom({ ...usual, steps: 128 }, usual, 4096), changedFrom({ ...usual, seed: 1 }, usual, 4096), changedFrom({ ...usual, temperature: 0 }, usual, 4096)],
    [true, true, true], "anything else that differs");
  const said = Object.fromEntries(FIELDS.map(({ id, said }) => [id, [said(0), said(0.7)]]));
  assert.deepEqual(said, { temperature: ["greedy", "0.70"], steps: ["0", "0.7"], topp: ["0.00", "0.70"], penalty: ["0.00", "0.70"] }, "the words of each field's output");
  const steps = FIELDS.find((each) => each.id === "steps");
  assert.deepEqual([steps.shown(0, 4096), steps.shown(128, 4096), steps.shown(9000, 4096), steps.taken(4096, 4096), steps.taken(128, 4096)], [4096, 128, 4096, 0, 128],
    "steps: shown within the context, and the context's length is 0 again");
  const markup = (await import("node:fs")).readFileSync(fileURLToPath(new URL("../src/pages/index.astro", import.meta.url)), "utf8");
  for (const { id } of FIELDS) {
    assert.ok(markup.includes(`<input id="${id}" type="range"`) && markup.includes(`<output id="${id}-value">`), `index.astro has the field ${id} and its output`);
  }
  cases += 10;
}
console.log(`page-parts-check: fields.ts by itself: the settings a link sets, and the sheet's fields`);
{
  // T643.9: parameters.ts, the names of the model page's address in one table, and the address the page writes for the
  // model it has. (The second copy of the names, as bookmarks, links and the README hold them: none is renamed.)
  const { NAMES, MODEL_NAMES, addressWith, addressOf } = await fresh("page/parameters.ts");
  assert.deepEqual(NAMES, {
    model: "model", hf: "model", revision: "model", file: "model", checkpoint: "model", tokenizer: "model", template: "model", prompt: "model",
    without: "engine", kernel: "engine", bits: "engine", activations: "engine", threads: "engine", context: "engine", bench: "visit", coi: "visit", offline: "visit", gpuTest: "visit",
    target: "translation", form: "translation",
  }, "the names of the model page's address, and what each is for");
  assert.deepEqual(MODEL_NAMES, ["model", "hf", "revision", "file", "checkpoint", "tokenizer", "template", "prompt"], "the names that name a model");
  const page = "https://takano32.github.io/pyodide-llm/";
  const at = (search) => `${page}${search}`;
  const everything = "?model=x&hf=o/n&revision=r&file=f.gguf&checkpoint=https%3A%2F%2Fa%2Fm.bin&tokenizer=https%3A%2F%2Fa%2Ft.bin&template=t&prompt=p&kernel=off&seed=7&gpuTest=on&context=8192";
  const listed = { id: "tiny-lm", name: "Tiny", prompt: "Once" };
  assert.equal(addressOf(listed, at(everything)), at("?kernel=off&seed=7&gpuTest=on&context=8192&model=tiny-lm"),
    "a model of the list: every name of a model goes, the rest stay as they were, and ?model= names it");
  const hf = (weights, revision = "main") => ({ id: "local", name: "o/n", prompt: "", hf: { repo: "o/n", revision, weights, config: "config.json" } });
  assert.equal(addressOf(hf("model.safetensors"), at("?model=tiny-lm&bits=6")), at("?bits=6&hf=o%2Fn"), "a repository's model.safetensors at main: the repository alone");
  assert.equal(addressOf({ ...hf("n-Q8_0.gguf", "v1"), template: "<s>{prompt}", prompt: "Hi" }, at("")),
    at("?hf=o%2Fn&revision=v1&file=n-Q8_0.gguf&template=%3Cs%3E%7Bprompt%7D&prompt=Hi"), "the revision that is not main, the file that is not model.safetensors, the link's template and prompt");
  const urls = { id: "local", name: "m.bin", prompt: "Once upon a time", url: { checkpoint: "https://a/m.bin", tokenizer: "https://a/t.bin" } };
  assert.equal(addressOf(urls, at("?hf=o/n")), at("?checkpoint=https%3A%2F%2Fa%2Fm.bin&tokenizer=https%3A%2F%2Fa%2Ft.bin&prompt=Once+upon+a+time"), "two files somewhere: their addresses");
  const folder = { id: "local", name: "mine", prompt: "x", hf: { files: [], weights: "model.safetensors" } };
  assert.equal(addressOf(folder, at(everything)), at("?kernel=off&seed=7&gpuTest=on&context=8192"), "a folder of the disk has no address: no name of a model is left");
  assert.equal(addressWith(at("?kernel=off&bench=1&without=relaxed"), { kernel: null, without: "kernels,relaxed", bench: null, model: "tiny-lm" }),
    at("?without=kernels%2Crelaxed&model=tiny-lm"), "a switch of the panel: names taken away, set where they were, added after");
  // the page reads its address through address.ts's parameters (tsc holds it to the table) and writes it through
  // parameters.ts: no other part reads or writes a name of it by itself (the worker gets it whole, as search, and reads
  // its own names)
  const fs = await import("node:fs");
  const folderOfPage = fileURLToPath(new URL("../src/page/", import.meta.url));
  for (const file of fs.readdirSync(folderOfPage).sort()) {
    if (file === "address.ts" || file === "parameters.ts") continue;
    const text = fs.readFileSync(folderOfPage + file, "utf8");
    assert.ok(!/searchParams|URLSearchParams|location\.search/.test(text.replace(/search: location\.search/g, "")),
      `${file} reads or writes the page's address by itself: through address.ts's parameters and parameters.ts's functions`);
  }
  cases += 9;
}
console.log(`page-parts-check: parameters.ts by itself: the names of the address, and the address of the model the page has`);
{
  // T643.10: choosing.ts, what choosing a model decides apart from the select and the sheet (choose.ts draws it)
  const { OTHER, shownForOther, chosenOf, askedFirst, sheetSays, keptOf } = await fresh("page/choosing.ts");
  const { UNASKED_BYTES } = await import("../src/models.ts");
  assert.equal(OTHER, "hf-other", "the select's entry that opens the sheet (index.astro's option)");
  const listText = (await import("node:fs")).readFileSync(fileURLToPath(new URL("../src/page/list.ts", import.meta.url)), "utf8");
  assert.ok(/new Option\([^;]*, OTHER\)/.test(listText) && !listText.includes(`"${OTHER}"`), "list.ts writes the entry that opens the sheet by OTHER");
  const listed = MODELS.find(({ id }) => id !== DEFAULT_MODEL.id), mine = { id: "local", name: "mine", note: "x", prompt: "" };
  assert.equal(shownForOther(listed, false), listed.id, "the sheet opens over the model the page has");
  assert.equal(shownForOther(mine, true), "local", "and over the disk's model while its entry is there");
  assert.equal(shownForOther(mine, false), DEFAULT_MODEL.id, "and over the default where the disk's entry is gone");
  assert.equal(chosenOf(listed.id, mine), listed, "an entry of the list names that model");
  assert.equal(chosenOf("local", mine), mine, "local names the disk's model or the repository's");
  const large = { ...listed, name: "Big", download: UNASKED_BYTES + 1e8 }, small = { ...large, download: UNASKED_BYTES };
  assert.equal(askedFirst(large, false, undefined), `Big: ${((UNASKED_BYTES + 1e8) / 1e9).toFixed(1)} GB will be fetched from huggingface.co and converted in this browser. Go on?`,
    "a download past UNASKED_BYTES is asked for, in the owner's words");
  assert.equal(askedFirst(large, true, undefined), undefined, "not where the browser kept it");
  assert.equal(askedFirst(small, false, undefined), undefined, "nor at UNASKED_BYTES itself");
  const heavy = { ...small, download: 0, bytes: 3e9 };
  assert.match(askedFirst(heavy, false, 4) ?? "", /^Big needs about .* of memory, and this device has 4 GB: it may run out of memory\. Go on\?$/,
    "a model past what a device says it has is asked for, a download or not");
  assert.equal(askedFirst(heavy, false, undefined), undefined, "and nothing is guessed where the device says nothing");
  assert.match(askedFirst({ ...heavy, download: 1e9 }, false, 4) ?? "", /^Big: 1\.0 GB will be fetched .* browser\. Big needs about .* Go on\?$/, "both, in that order");
  // T525: a model whose table of every layer's inputs stays in the kept file (loaded without it, table) is warned of
  // the table too where this visit can keep nothing (keeps false), in the same words; kept or not, nothing else changes
  const tabled = { ...small, download: 0, bytes: undefined, loaded: 1.5e9, table: 1e9 };
  assert.equal(askedFirst(tabled, false, 4), undefined, "1.8 GB within half of 4 GB where the table can be kept");
  assert.equal(askedFirst(tabled, false, 4, false), "Big needs about 2,800 MB of memory, and this device has 4 GB: it may run out of memory. Go on?",
    "and the table counted where nothing can be kept");
  assert.equal(askedFirst(tabled, false, undefined, false), undefined, "nothing guessed where the device says nothing");
  assert.equal(askedFirst(heavy, false, 8, false), askedFirst(heavy, false, 8), "a model of no table is weighed the same either way");
  assert.deepEqual(sheetSays(" https://huggingface.co/o/n/tree/main/x ", " ", " "), { repository: "o/n", revision: "main", file: undefined },
    "the sheet takes the address of a model's page, and main where the revision is empty");
  assert.deepEqual(sheetSays("o/n/", "v1", "n-Q8_0.gguf"), { repository: "o/n", revision: "v1", file: "n-Q8_0.gguf" }, "the revision and the file named");
  assert.deepEqual(sheetSays("o", "main", ""), { wrong: "name", words: "owner/name, as huggingface.co spells it" }, "a name that is no owner/name");
  assert.deepEqual(sheetSays("o/n", "a b", ""), { wrong: "revision", words: "a branch, a tag or a commit" }, "a revision that is none");
  assert.deepEqual(sheetSays("o", "a b", ""), { wrong: "name", words: "owner/name, as huggingface.co spells it" }, "the name is said first");
  // T643.5: which entries the browser kept is a set of ids, made from what was kept and not from the select's words
  const { keptName, CONVERTER } = await import("../src/runtime/kept.ts");
  const [one, other] = MODELS.filter(({ hf, shares }) => hf && !shares);
  const as = (entry, dtype) => ({ ...entry, conversion: { ...entry.conversion, dtype } });
  const stored = (entry, converter = CONVERTER) => ({ name: keptName(as(entry, "int8")), where: "opfs", manifest: { id: entry.id, converter } });
  assert.deepEqual([...keptOf([stored(one)], [as(one, "int8"), as(other, "int8")])], [one.id], "an entry kept as it would be loaded is in the set, one not kept is not");
  assert.deepEqual([...keptOf([stored(one)], [as(one, "int6")])], [], "nor one kept under other bits than it would be loaded with");
  assert.deepEqual([...keptOf([stored(one, CONVERTER - 1)], [as(one, "int8")])], [], "nor one an older converter kept");
  assert.deepEqual([...keptOf([], [as(one, "int8")])], [], "nothing kept, nothing in the set");
  const chooseText = (await import("node:fs")).readFileSync(fileURLToPath(new URL("../src/page/choose.ts", import.meta.url)), "utf8");
  assert.ok(!chooseText.includes("kept in this browser") && /keptEntries\.has\(select\.value\)/.test(chooseText),
    "choose.ts reads list.ts's set of what was kept, not the words the select shows");
  // (T525: choose.ts reads elements as it is imported: what it hands is read as text, list.ts's answer of opfsOpens())
  assert.ok(/askedFirst\([^;]*, keepsHere\)/.test(chooseText) && /keepsHere = opens/.test(listText),
    "choose.ts hands askedFirst() whether this visit can keep a conversion, as list.ts heard it of opfsOpens()");
  cases += 27;
}
console.log(`page-parts-check: choosing.ts by itself: the sheet's entry, the model an entry names, what is asked first, what was kept, the sheet's fields`);
{
  // T372: a <summary> holds words only. A button (or a link, a field) in it opens its details too when pressed, and
  // Chrome's Issues say "Interactive element inside of a <summary> element": the seed's button under an answer stands
  // beside the line's summary. By the text, as the page's drawing runs in a browser only: a summary the page's parts
  // make gets its words by textContent and nothing appended, and the markup's summaries hold no interactive tag
  const fs = await import("node:fs");
  const folderOfPage = fileURLToPath(new URL("../src/page/", import.meta.url));
  let summaries = 0;
  for (const file of fs.readdirSync(folderOfPage).sort()) {
    const text = fs.readFileSync(folderOfPage + file, "utf8");
    for (const found of text.matchAll(/(\w+) = document\.createElement\("summary"\)/g)) {
      const name = found[1];
      // (from where it is made to the end of its function: the next function at the top level)
      const after = text.slice(found.index), scope = after.slice(0, (after.search(/\n(export )?(async )?function /) + 1 || after.length + 1) - 1);
      summaries += 1;
      assert.ok(!new RegExp(`\\b${name}\\.(append|appendChild|prepend|insertAdjacent\\w*|replaceChildren|innerHTML)\\b`).test(scope),
        `${file}: the summary ${name} is given elements; a summary holds words only (T372: a button in it opens its details too)`);
    }
  }
  assert.ok(summaries >= 2, `the summaries the page's parts make were found (${summaries})`);
  const markup = fs.readFileSync(fileURLToPath(new URL("../src/pages/index.astro", import.meta.url)), "utf8");
  for (const [inside] of markup.matchAll(/<summary\b[^>]*>[\s\S]*?<\/summary>/g)) {
    assert.ok(!/<(button|a|input|select|textarea|details|label)\b/.test(inside), `index.astro: a summary holds an interactive element: ${inside}`);
  }
  cases += 2;
}
console.log(`page-parts-check: a summary holds words only (T372)`);
console.log(`page-parts-check: opening.ts: the URL's model, the one remembered, the default\npage-parts-check: ok (${cases} cases)`);
