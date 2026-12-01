// T760: second half of checks split from tests/gpu/gpu-check-parts-check.ts
// T357.3: the parts of tests/gpu/gpu-check.ts that need no GPU, no browser and no Pyodide, each by itself on made-up
// numbers. gpu-check itself runs in CI alone (gpu-prompt.yml: WebGPU is not run on the development machine), so until
// this check nothing of it ran anywhere else: a verdict that passed a wrong GPU, or a line of the log that lost a
// column, showed in a run of twenty minutes or not at all.
//   - measures.ts: the worst row, the scale, the KL divergence, on numbers worked by hand;
//   - models.ts: which made-up models an engine runs, and that every name it sorts by is a model;
//   - verdicts.ts: a model's lines and whether they failed, for runs that are as they should be and for runs that are
//     wrong in one thing each (a layer past its line, a NaN, a scale, another token, tokens the GPU did not take), by
//     the arithmetic of the run's form (float32, f16, the packed shaders against Q8); the quantizers' line; the lines of
//     a late GPU, a refused adapter, the shaders remembered, the GPU alone, a weight that is no finite number;
//   - steps.ts: the steps left on the CPU for a reason that is right or not, and a generation's steps as NumPy's and
//     wrong in one thing each;
//   - tables.ts: the tables' columns and rows, a line a run, the seconds;
//   - harness.js: it is a module Node can read, the runtime's files it imports are in this tree, and the one rewriting
//     Dawn's worker thread needs (engines.ts) reaches each of them;
//   - reference.ts's Python, in the native Python with NumPy alone: the cache that rounds to float16 and the matrix
//     that takes its input in 8 bits.
// What it does not run: reference.ts's cases (Pyodide and the engine) and engines.ts (a browser, or Dawn); and no
// number here says that a shader is right.
//
//   node tests/gpu/gpu-check-parts-check.ts      (PYTHON=.venv/bin/python; about a second)
import assert from "node:assert/strict";
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { parse } from "@babel/parser";
import { runtime } from "../tree.ts";
import { floats, worstRow, worstAt, argmax, logSoftmax, divergence, scaleOff } from "../gpu-check/measures.ts";
import { NAN_MODELS, NAN_CHOICES, SYNTHETIC, DAWN_ONLY, madeUpOn } from "../gpu-check/models.ts";
import { GEN, GPU_LINE, HALF_LINE, K, K_PACKED, K_PACKED_STEPS, K_HALF, NUDGES, REAL_CEILING, SCALE_LINE, TIE } from "../gpu-check/lines.ts";
import { promptsOnGpu, quantizersWrong, modelWrong } from "../gpu-check/verdicts.ts";
import { unbound, stepsRight } from "../gpu-check/steps.ts";
import { layerTables } from "../gpu-check/tables.ts";
import { PYTHON } from "../gpu-check/reference.ts";
import { checks, check, said, b64, numbers, LAYERS, N, KV, VOCAB, HEADER, SIZE, rows, KEYS, VALUES, moved, E16, Q8, LOGITS, GREEDY, greedyRows, GREEDY_KEYS, GREEDY_VALUES, REFERENCE, CASE, CPU, runOf, model, runLine, E16S, Q8S, PROMPT, steps } from "./gpu-check-parts-shared.ts";

export async function runMore() {
check("the steps left on the CPU, for a reason that is right or not", () => {
  const stories = { ...CASE, reference: { ...REFERENCE, header: [288, 768, 6, 6, 6, VOCAB, 256] } };
  assert.deepEqual(steps({ why: "wk would not start where this GPU binds a buffer" }, stories),
    { value: true, text: "  a token: on the CPU (wk would not start where this GPU binds a buffer)", lines: ["  a token: on the CPU (wk would not start where this GPU binds a buffer)"] });
  // the same words of a model whose matrices all start where a buffer binds, or another matrix's name: not right
  const aligned = { ...CASE, reference: { ...REFERENCE, header: [64, 256, 2, 4, 2, VOCAB, 256] } };
  assert.equal(steps({ why: "wk would not start where this GPU binds a buffer" }, aligned).value, false);
  assert.match(steps({ why: "wv would not start where this GPU binds a buffer" }, stories).text, / — FAILED$/);
  // (T547.2.4) a model with matrices of Q4_K blocks: its steps on the CPU for T547.2.3's reason are a failure now
  const blocks = { ...CASE, options: { kinds: { wq: "Q4_K", w1: "Q4_K" } } };
  assert.equal(steps({ why: "wq is of llama.cpp's blocks (Q4_K), which a token's step does not read yet" }, blocks).value, false);
  // a classifier past what the adapter binds: right where the table (vocabulary × dim) is larger than that
  const table = VOCAB * HEADER[0];
  assert.equal(steps({ why: "the classifier is past a buffer of this GPU", binds: table - 1 }).value, true);
  assert.equal(steps({ why: "the classifier is past a buffer of this GPU", binds: table }).value, false);
  // the run in pieces, whose steps were not forced
  const pieces = { ...CASE, force: { pieceBytes: 4096 } };
  assert.equal(steps({ why: "w1 is past a buffer of this GPU" }, pieces).value, true);
  assert.equal(steps({ why: "w1 is past a buffer of this GPU", forced: "a form" }, pieces).value, false);
  assert.equal(steps({ why: "the GPU took no steps" }).value, false);
});
// a generation's steps as NumPy's: the ids, the keys and values of the steps' positions, the rest as it is to be
const stepsOf = (more = {}) => {
  const cpuLogits = [0, 0, 1, 5, 0, 0];
  return { form: "fused f32", attention: "llama.cpp flash_attn_vec", pieces: 1, first: GREEDY.slice(0, 4), cpuStep: GREEDY[4], second: GREEDY.slice(5, 8),
    keys: b64(GREEDY_KEYS), values: b64(GREEDY_VALUES),
    uploaded: [3], uploadedTwice: [3], uploadedSame: true, uploadedLogits: b64(cpuLogits),
    together: [1, 2, 3, 4], apart: [1, 2, 3, 4], stopped: GREEDY.slice(0, 2), penaltyHistory: [GREEDY[0], 5], penalized: [3], sampled: [[2], [0]],
    narrowed: { topK: [[2], [4]], minP: [[2], [3]], presence: [[2], [3]], together: [1, 2, 3, 4], apart: [1, 2, 3, 4] }, ...more };
};
check("a generation's steps as NumPy's", () => {
  const { value, text } = steps(stepsOf());
  assert.equal(value, true, text);
  assert.equal(text, "  a token by fused f32, its attention by llama.cpp flash_attn_vec: 4 and 3 greedy ids as NumPy's, after a prompt on the CPU 3 as the CPU's, " +
    "the CPU's step between them NumPy's, keys and values of 4 positions 0.00e+0, layer 0 0.00 of its line 8.00e-3, 4 sampled steps [1,2,3,4] one at a time too, " +
    "a stop token after 2 steps, penalized 3 as NumPy's, sampled 2 and 0, a top-k of 3 2 and 4 of NumPy's 3, min-p 0.5 2 and 3 of NumPy's 2, " +
    "presence on the latest 1 and 2 2 and 3, 4 of them [1,2,3,4] one at a time too");
});
check("a generation's steps wrong in one thing", () => {
  const wrong = (more, pattern) => {
    const { value, text } = steps(stepsOf(more));
    assert.equal(value, false, text);
    assert.match(text, / — FAILED\n {4}- /);
    assert.match(text, pattern);
  };
  // an id that is not NumPy's and no near tie of NumPy's logits of that step
  wrong({ first: [2, 4, 0, 3] }, /- step 2 is 0, NumPy's 1, and not a near tie/);
  wrong({ first: [2, 4, 1] }, /- 4 steps from 0 came back as \[2,4,1\]/);
  wrong({ second: [5, 2, 0] }, /- step 7 is 0, NumPy's 4, and not a near tie/);
  // the keys and values of the first steps' positions: past the float forms' line, and the packed forms' own
  const off = moved(GREEDY_KEYS, GPU_LINE * 1.5, [1], GEN);
  wrong({ keys: b64(off) }, /- the keys and values of the steps' layer 1 are 1\.20e-2 from NumPy's \(its line 8\.00e-3\)/);
  assert.ok(GPU_LINE * 1.5 < K_PACKED * Q8);
  assert.equal(steps(stepsOf({ form: "ORT's DP4A", keys: b64(off) })).value, true);
  // (T344: and a float form's steps after a prompt of DP4A, whose keys and values carry its 8-bit roundings: the packed
  // line too, and no more than it)
  const afterPacked = (keys) => said(() => stepsRight(CASE, stepsOf({ keys: b64(keys) }), { e16s: E16S, q8s: Q8S, kvDim: KV, prompt: PROMPT, promptPacked: true }));
  assert.equal(afterPacked(off).value, true, afterPacked(off).text);
  assert.equal(afterPacked(moved(GREEDY_KEYS, K_PACKED_STEPS * Q8 * 1.2, [1], GEN)).value, false);
  // (T562's review) the packed steps keep 3 × Q8 where the prompt's packed layers have 5: past the one, within the other
  const between = moved(GREEDY_KEYS, K_PACKED_STEPS * Q8 * 1.2, [1], GEN);
  assert.ok(K_PACKED_STEPS * Q8 * 1.2 < K_PACKED * Q8);
  const { value: betweenValue, text: betweenText } = steps(stepsOf({ form: "ORT's DP4A", keys: b64(between) }));
  assert.equal(betweenValue, false, betweenText);
  assert.match(betweenText, /- the keys and values of the steps' layer 1 are /);
  const nan = floats(b64(GREEDY_KEYS)).slice();
  // (a NaN in the last layer; in the first, below. Before the review of T357.3 a NaN in a layer before the last one was
  // passed over, here and in the prompt's verdict: ratios.reduce() left a NaN for whatever came after it)
  nan[(LAYERS - 1) * GEN * KV] = NaN;
  wrong({ keys: b64(nan) }, /- the keys and values of the steps' layer 1 are NaN from NumPy's/);
  // (and in the first layer: it is the worst layer as well, not the one after it: T357.3's review)
  const first = floats(b64(GREEDY_KEYS)).slice();
  first[0] = NaN;
  wrong({ keys: b64(first) }, /- the keys and values of the steps' layer 0 are NaN from NumPy's/);
  // (the positions after the first id that is not NumPy's are not compared: their inputs differ)
  const late = moved(GREEDY_KEYS, 1, [0, 1], GEN).map((x, i) => (i % (GEN * KV) < 2 * KV ? GREEDY_KEYS[i] : x));
  assert.match(steps(stepsOf({ first: [2, 0, 1, 3], keys: b64(late) })).text, /keys and values of 2 positions 0\.00e\+0,/);
  wrong({ together: [1, 2, 3, 5] }, /- 4 sampled steps together \[1,2,3,5\], one at a time \[1,2,3,4\]/);
  wrong({ uploadedSame: false }, /- after a prompt on the CPU over two other caches of the GPU, the step wrote other keys and values/);
  wrong({ uploaded: [0], uploadedTwice: [0] }, /- after a prompt on the CPU the step is 0, the CPU's 3, and not a near tie \(5\.00 below it in log-probability\)/);
  wrong({ stopped: GREEDY.slice(0, 3) }, /- with 4 a stop token the steps were \[2,4,1\], not \[2,4\]/);
  wrong({ penalized: [2] }, /- with a penalty of 100 the step is 2, NumPy's 3, and not a near tie/);
  wrong({ sampled: [[2], [2]] }, /- sampled at 0\.02 and 0\.98: 2 and 2, of NumPy's nucleus of \d+, which are to differ/);
  wrong({ cut: true }, /- the tables in 1 piece, not cut/);
  // T546: a top-k that kept a 4th, the same token at both ends, the presence penalty on the prompt's tokens too (the
  // latest 1 as the latest 2), the steps of one submission not those one at a time, and none asked
  const narrowed = stepsOf().narrowed;
  wrong({ narrowed: { ...narrowed, topK: [[2], [5]] } }, /- a top-k of 3 sampled at 0\.02 and 0\.98: 2 and 5, of NumPy's \[2,3,4\]/);
  wrong({ narrowed: { ...narrowed, minP: [[2], [2]] } }, /- min-p 0\.5 sampled at 0\.02 and 0\.98: 2 and 2, of NumPy's \[2,3\], which are to differ/);
  wrong({ narrowed: { ...narrowed, presence: [[3], [3]] } }, /- with a presence penalty of 100 on the latest 1 the step is 3, NumPy's 2, and not a near tie/);
  wrong({ narrowed: { ...narrowed, together: [1, 2, 3, 5] } }, /- 4 steps with a top-k, min-p and presence together \[1,2,3,5\], one at a time \[1,2,3,4\]/);
  wrong({ narrowed: undefined }, /- no steps with a top-k, min-p or the presence penalty/);
  assert.equal(steps(stepsOf({ cut: true, pieces: 3 })).value, true);
  // the rounds with a NaN: a value among the keys and values, the logits
  const value = { value: "NaN", layer: 0, position: 1, column: 0, answered: true, failed: false, sampled: 0, notFinite: 1 };
  assert.match(steps(stepsOf({ brokenValues: { cases: [value, value] } })).text, /a NaN or an infinity among the values refused in 2 of 2$/);
  wrong({ brokenValues: { cases: [value, { ...value, sampled: 1, id: 7, notFinite: 0 }] } }, /- NaN in the values of layer 0 \(position 1, column 0\): the step sampled 1 \(id 7\)/);
  wrong({ brokenValues: { cases: [{ ...value, notFinite: 0 }] } }, /- NaN in the values of layer 0 \(position 1, column 0\): the step sampled 0 \(id undefined\) and its word of logits that are not finite is 0, where it is to be refused/);
  const status = "prompts on the CPU (the GPU computed logits that are not finite numbers (NaN or infinity)";
  assert.match(steps(stepsOf({ nanLogits: { taken: null, status } })).text, /, NaN logits refused$/);
  wrong({ nanLogits: { taken: [1, 2, 3, 4], status } }, /- logits made NaN: the request gave \[1,2,3,4\]/);
  wrong({ nanLogits: { taken: null, status: "prompts and answers on WebGPU" } }, /- logits made NaN: the request gave null/);
});
check("a model's verdict holds its steps'", () => {
  const right = model([runOf({ steps: stepsOf(), note: "prompts and answers on WebGPU" })]);
  assert.equal(right.value, false, right.text);
  assert.match(right.text, /\n {2}a token by fused f32, /);
  assert.equal(model([runOf({ steps: stepsOf({ penalized: [2] }), note: "prompts and answers on WebGPU" })]).value, true);
});

// ---- tables.ts
check("the tables of a model, a line a run, the seconds", () => {
  const { lines } = model([runOf({ off: 2e-3 }), runOf({ form: "ORT's DP4A", off: 4e-3 })]);
  const at = (start) => lines.findIndex((text) => text.startsWith(start));
  const first = at("\nkeys and values of made-up by layer, against NumPy's (E16: NumPy's with its cache in float16; Q8: and the matrices' inputs in 8 bits): the worst row");
  assert.ok(first > 0, lines.join("\n"));
  assert.deepEqual(lines.slice(first + 1, first + 6), ["| layer | E16 | Q8 | CPU | A | B |", "|---:|---:|---:|---:|---:|---:|",
    "| 0 | 1.0e-3 | 2.0e-2 | 1.0e-1 | 2.0e-3 | 4.0e-3 |", "| 1 | 1.0e-3 | 2.0e-2 | 1.0e-1 | 2.0e-3 | 4.0e-3 |", "| all | 1.0e-3 | 2.0e-2 | 1.0e-1 | 2.0e-3 | 4.0e-3 |"]);
  for (const title of ["against NumPy's with its cache in float16", "against Q8 (T187: what the packed shaders are held to)"]) {
    const table = at(`\nkeys and values of made-up by layer, ${title}: `);
    assert.equal(lines[table + 1], "| layer | CPU | A | B |");
    assert.equal(lines.slice(table + 3, table + 6).length, 3);
    assert.match(lines[table + 5], /^\| all \| /);
  }
  assert.match(lines[at("- CPU: ")], /^- CPU: forward\.js on the CPU: 1\.0e-1, 100\.0 E16, 5\.00 Q8, the first layer's scale .*, logits KL .*, the ten most likely .*, most likely 2$/);
  assert.match(lines[at("- A: ")], /^- A: TF\.js's tiles, llama\.cpp flash attention tiles: 2\.0e-3 \(all at once 2\.0e-3\), the worst layer [01] at 0\.25 of its line 8\.0e-3, 2\.0 E16, 0\.10 Q8, /);
  assert.match(lines[at("- B: ")], /^- B: ORT's DP4A, .* the worst layer [01] at 0\.04 of its line 1\.0e-1, .* most likely 2 as the CPU's$/);
  assert.equal(lines.at(-1), "\nseconds of made-up: NumPy (with its cache in float16, Q8 and H16) 1.3, the plan 0.5, CPU 2.0, A (its GPU ready in 1.5) 4.0, B (its GPU ready in 1.5) 4.0\n");
  // the seconds of the NaN rounds, where any were run
  const nan = model([runOf()], { nanSeconds: { rows: 1.25, values: 0, logits: 2 } });
  assert.equal(nan.lines.at(-1), "seconds of the NaN rounds of made-up: rows 1.3, values 0.0, logits 2.0");
  // (by itself, with the measures a verdict gives it)
  const alone = said(() => layerTables(CASE, CPU, [], { e16: E16, q8: Q8, cpuLogits: { kl: 0, ten: 0, token: 2 }, logits: () => ({ kl: 0, ten: 0, token: 2 }), scale: () => 0 }));
  assert.equal(alone.lines.filter((text) => text.startsWith("| layer |")).length, 3);
});

check("T334.5: a Gemma 4's layers of their own widths, in the verdicts and the tables alike", () => {
  // layer 0 rows of 8 values, layer 1 rows of 16 ([layer][position][its width], as NumPy's and the engine's come), the
  // runs `off` in layer 1 alone: by the widest row both say layer 0 is where NumPy's is and layer 1 is off (the tables
  // read rows of the model's heads, 8 here, before T334.5: the rows of 16 then stood in two layers)
  const widths = [8, 16], own = (seed) => widths.flatMap((width, l) => [...numbers(N * width, seed + l)].map((x, i) => (i % width === 0 ? 1 : i % width === 1 ? -1 : x)));
  const shift = (from, off, layers = [0, 1]) => {
    let at = 0;
    return widths.flatMap((width, l) => from.slice(at, (at += N * width)).map((x, i) => (layers.includes(l) && i % width < 2 ? x + off : x)));
  };
  const keys = own(11), values = own(12);
  const reference = { ...REFERENCE, widths, attending: 2, keys: b64(keys), values: b64(values), keys16: b64(shift(keys, E16)), values16: b64(shift(values, E16)),
    keys8: b64(shift(keys, Q8)), values8: b64(shift(values, Q8)) };
  const answer = (off) => ({ gpuTokens: N, keys: b64(shift(keys, off, [1])), values: b64(shift(values, off, [1])), logits: b64(LOGITS) });
  const run = { ...answer(5e-3), again: answer(5e-3), past: { gpuTokens: 0 }, note: "prompts on WebGPU", form: "TF.js's tiles", attention: "llama.cpp flash attention tiles",
    promptMs: 3, seconds: 4, readySeconds: 1.5 };
  const cpu = { ...CPU, keys: b64(shift(keys, 0.1)), values: b64(shift(values, 0.1)) };
  const { lines } = said(() => modelWrong([{ ...CASE, reference }], { id: "made-up", cpu, gpu: [run], nanSeconds: { rows: 0, values: 0 } }));
  assert.match(lines.join("\n"), /layer 1 0\.62 of its line\)/, lines.join("\n"));
  const first = lines.findIndex((text) => text.startsWith("\nkeys and values of made-up by layer, against NumPy's (E16"));
  assert.deepEqual(lines.slice(first + 3, first + 6), ["| 0 | 1.0e-3 | 2.0e-2 | 1.0e-1 | 0.0e+0 |", "| 1 | 1.0e-3 | 2.0e-2 | 1.0e-1 | 5.0e-3 |", "| all | 1.0e-3 | 2.0e-2 | 1.0e-1 | 5.0e-3 |"]);
});

// ---- harness.js and the rewriting Dawn's worker thread needs
check("the harness is a module, and the runtime's files it names are in this tree", () => {
  const text = fs.readFileSync(new URL("../gpu-check/harness-probes.ts", import.meta.url), "utf8") + "\n" + fs.readFileSync(new URL("../gpu-check/harness.ts", import.meta.url), "utf8");
  // (T584: parsed as a module, whatever runs this: Bun's --check runs a file)
  assert.doesNotThrow(() => parse(text, { sourceType: "module", plugins: ["typescript"] }), "harness.js is no module that parses");
  // the three constants its window puts before it (engines.ts), and nothing else of Node's side
  assert.match(text, /\bONLY\b/);
  assert.match(text, /\bSTEPS\b/);
  assert.match(text, /\bNAN_ROUNDS\b/);
  // what it takes from the runtime: by the server's paths, each a file of this tree; engines.ts rewrites the imports
  // for Dawn's worker thread by their beginning, and the GPU's worker is a Worker of the same path
  const named = [...text.matchAll(/"\/runtime\/([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual([...new Set(named)].sort(), ["forward.ts", "forward/memory.ts", "gpu.ts", "jobs.ts", "shaders.ts"]);
  for (const name of named) assert.ok(fs.statSync(runtime(name)).isFile(), name);
  const imports = [...text.matchAll(/import\("\/runtime\/([^"]+)"/g)].map((match) => match[1]);
  assert.deepEqual(imports.sort(), ["forward.ts", "forward/memory.ts", "jobs.ts", "shaders.ts"]);
  assert.equal(text.split('import("/runtime/').length - 1, imports.length);
  assert.equal(text.split("/runtime/").length - 1, named.length, "a file of the runtime named in another way than by a string of its path");
  const engines = fs.readFileSync(new URL("../gpu-check/engines.ts", import.meta.url), "utf8");
  assert.ok(engines.includes(`HARNESS.replaceAll('import("/runtime/', `), "engines.ts no longer rewrites the harness's imports so");
  // (T547.2.3: and the kernels of llama.cpp's blocks, for a model with rows of them)
  for (const built of text.matchAll(/"\/built\/([^"]+)"/g)) assert.match(built[1], /^(simd|block)kernel_(relaxed_)?shared(64)?\.wasm$/);
});

// ---- reference.ts's Python: the two classes that make E16 and Q8, in the native Python (NumPy alone)
check("the cache in float16 and the matrix that takes its input in 8 bits", () => {
  // (the text imports the engine too: its classes are what this reads, cut out of it)
  // (T674: and nudged(), which they round through)
  const classes = PYTHON.slice(PYTHON.indexOf("NUDGE = [None]"), PYTHON.indexOf("def answer("));
  assert.ok(classes.includes("def nudged(") && classes.includes("class Half(np.ndarray)") && classes.includes("class Q8(np.ndarray)"));
  const out = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c", `import json, numpy as np
${classes}
cache = np.zeros((2, 4), dtype=np.float32).view(Half)
third = np.float32(1) / np.float32(3)
cache[0, 1] = third
cache[1] = [third, 3.0, 1e-30, -third]
product = cache * np.float32(2)
x = np.concatenate([[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, 126.4, 126.6], np.zeros(24), np.zeros(32), [2.54, 1.0, 0.011, -2.54], np.zeros(28)]).astype(np.float32)
w = np.eye(96, dtype=np.float32).view(Q8)
def nudging(seed, made):
    NUDGE[0] = None if seed is None else np.random.default_rng(seed)
    out = [float(v) for v in made()]
    NUDGE[0] = None
    return out
def written():
    ties = np.zeros(64, dtype=np.float32).view(Half)
    ties[:] = np.full(64, 0.5 + 2.0**-12, dtype=np.float32)
    return ties
print(json.dumps({"written": float(cache[0, 1]), "half": float(np.float32(third).astype(np.float16)), "row": [float(v) for v in cache[1]],
    "plain": type(product).__name__, "kept": type(cache).__name__, "doubled": float(product[0, 1]),
    "q8": [float(v) for v in (w @ x)], "q8type": type(w @ x).__name__,
    "nudged": [nudging(seed, lambda: w @ x) for seed in (1, 2)], "cacheNudged": [nudging(seed, written) for seed in (3, None)],
    "h16Nudged": [nudging(seed, lambda: np.eye(64, dtype=np.float32).view(H16) @ np.full(64, 0.5 + 2.0**-12, dtype=np.float32)) for seed in (4, None)]}))`], { env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } }).toString());
  // what is written into the cache is the nearest float16 (under its range 0); what is computed of it is plain
  assert.equal(out.written, out.half);
  assert.notEqual(out.written, Math.fround(1 / 3));
  assert.deepEqual(out.row, [out.half, 3, 0, -out.half]);
  assert.deepEqual([out.kept, out.plain, out.doubled], ["Half", "ndarray", 2 * out.half]);
  // a group of 32 by its largest / 127, each value rounded half to even; a group of zeros stays zeros (no NaN)
  assert.deepEqual(out.q8.slice(0, 8).map((value) => value + 0), [127, 0, 2, 2, 0, -2, 126, 127]);
  assert.ok(out.q8.slice(8, 64).every((value) => value === 0));
  const scale = Math.fround(Math.fround(2.54) / 127);
  assert.ok(Math.abs(out.q8[64] - 127 * scale) < 1e-6 && Math.abs(out.q8[65] - 50 * scale) < 1e-6 && Math.abs(out.q8[66] - scale) < 1e-6 && Math.abs(out.q8[67] + 127 * scale) < 1e-6, String(out.q8.slice(64, 68)));
  assert.equal(out.q8type, "ndarray");
  // T674: nudged, a value a millionth of its group's largest from a tie may round to the other side (0.5 to 0 or 1, -1.5
  // to -1 or -2), one far from a tie rounds to the same step as it did (its scale a millionth off, the largest's own
  // nudge): the two seeds move some of the five ties between them
  const ties = [1, 2, 3, 4, 5];
  for (const nudged of out.nudged) {
    nudged.forEach((value, i) => assert.ok(Math.abs(value - out.q8[i]) <= (ties.includes(i) ? 1 : 0) + 1e-3, `nudged ${i}: ${value} where ${out.q8[i]}`));
  }
  assert.ok(out.nudged.some((nudged) => ties.some((i) => Math.abs(nudged[i] - out.q8[i]) > 0.5)), "no nudge moved a tie");
  // 64 values of the cache, and of an input of H16, at a tie of float16 (0.5 + 2^-12, between 0.5 and 0.5 + 2^-11):
  // nudged, some round to either side; where no run nudges, all to the even one
  for (const [name, [nudged, not]] of Object.entries({ cache: out.cacheNudged, H16: out.h16Nudged })) {
    assert.ok(not.every((value) => value === 0.5), name);
    assert.ok(nudged.every((value) => value === 0.5 || value === 0.5 + 2 ** -11), name);
    assert.ok(nudged.includes(0.5) && nudged.includes(0.5 + 2 ** -11), `${name}: ${nudged}`);
  }
});


}
