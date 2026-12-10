// gpu-hybrid-check.ts (T229's review): a Qwen3.5 (hybrid attention) is not put on the GPU, whatever adapter the browser has.
// forward/gpuside.js's gpuUnfit() says so in its first line, and nothing ran that line: CI has no real adapter (a fallback one is
// refused before it), and the made-up GPU of gpu-default-check.ts is given llm-jp-3's Llama layers. Without that line a
// visitor with a GPU would have a linear-attention layer's matrices read as a full-attention layer's (a Qwen3.5 has no wq,
// wk, wv in a Gated DeltaNet layer), and the owner's PC and Android are such visitors once T236 lists the model.
// A model that goes to the GPU alone (T156) is refused by gpuOnlyUnfit()'s arch, which gpu-choice-check.ts holds.
// T260: an LFM2 the same (its convolution layers have no wq, wk, wv either, and no shader), by the next line of gpuUnfit().
// T545: an LFM2's prompts are the GPU's now: its worker is started once, with a plan that says every layer's kind and
// its place among the layers of its kind, the taps and where the CPU keeps the convolution layers' rows, the matrices
// in and out and the attending layers' matrices as theirs alone (of); T545.2: and its steps (the plan's tokens).
// T261: and a Gemma 3, whose tensors are a Qwen3's to the GPU's worker (it would run them as one: no norm behind the
// attention or the FFN, a SiLU in the gate, every position attended), by gpuUnfit()'s line for it. T261.4: a Gemma 3's
// prompts are the GPU's now: its worker is started, and the plan it is started with says what the GPU's worker runs
// differently for it (GEGLU, the norms behind, every layer's window, the local layers and their tables); T261.4.2: and
// its steps (the plan's tokens).
// T342: and a Spark-X2.5, whose gate of the heads and exact GELU no shader had, by the same line (its FFN's activation).
// T344: a Spark-X2.5's prompts and steps are the GPU's now: its worker is started, with a plan that says what a Gemma 3's
// says (every layer's window, the local layers and their tables; no norms behind), its exact GELU (GEGLU_ERF) and its
// gate of each head of the attention's output (head_gate, a matrix of the attending layers, HEAD_GATE).
// T612: and a Gemma 2, whose capped scores no shader has, by a line of its own.
// T271.2: a Qwen3.5's prompts are the GPU's now: its worker is started once, with a plan of every layer's kind and place,
// its linear-attention layers' heads, sizes and taps, their matrices (wqkv, wz, wout) and vectors (the taps, the gates'
// two small matrices, dt_bias, the decay, the norm of a value head) as theirs alone, and the attending layers' matrices
// with the gate of their output (wg) as theirs; T271.3: and its steps (the plan's tokens).
//
//   node tests/gpu/gpu-hybrid-check.ts <a made-up Qwen3.5 of tests/make/make_qwen35.py, its int8 file without the extension>
//   node tests/gpu/gpu-hybrid-check.ts <a made-up LFM2 of tests/make/make_lfm2.py, the same>
//   node tests/gpu/gpu-hybrid-check.ts <a made-up Gemma 3 of tests/make/make_gemma3.py, the same>
//   node tests/gpu/gpu-hybrid-check.ts <a made-up Spark-X2.5 of tests/make/make_spark.py, the same>
//   node tests/gpu/gpu-hybrid-check.ts <a made-up Gemma 2 of tests/make/make_gemma2.py, the same>
//     [--forward <another forward.js, to see a broken one fail>]
// What it sees: the factory of the GPU's worker is never called, and the engine says why. A made-up GPU that never answers
// stands in for the real one: with the line gone, the factory is called and the check fails there.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { loadPyodide } from "pyodide";
import { workers, ended } from "../fakes/worker.ts";
import { built, placeKernels, placePython, runtime, treeOf } from "../tree.ts";

const args = process.argv.slice(2);
const prefix = args.find((arg: string, i: number) => !arg.startsWith("--") && args[i - 1] !== "--forward");
if (!prefix) {
  console.error("usage: node tests/gpu/gpu-hybrid-check.ts <a made-up Qwen3.5, without .bin> [--forward <forward.js>]");
  process.exit(2);
}
const forwardFile = args.includes("--forward") ? path.resolve(args[args.indexOf("--forward") + 1]) : runtime("forward.js");
const { compileKernels, external, weightsMemory } = await import(forwardFile);

const options = JSON.parse(fs.readFileSync(`${prefix}.json`, "utf8"));
// the kind of layer that keeps it off the GPU, as forward/gpuside.js's gpuUnfit() says it
// (T261: a Gemma 3 by its local layers' option, though any of its facts keeps it off: the GELU in its gate and the norms
// behind as well, which are no option of a model's)
const REASONS = { qwen35: ["a Qwen3.5", "linear", null],
  lfm2: ["an LFM2", "convolution", null],
  gemma3: ["a Gemma 3", "local", null],
  spark: ["a Spark-X2.5", "local", null],
  gemma2: ["a Gemma 2", "local", null] };
assert.ok(options.arch in REASONS, `${prefix} is no Qwen3.5, no LFM2, no Gemma 3, no Spark-X2.5 and no Gemma 2`);
const [model, layers, reasonOfArch] = (REASONS as unknown as Record<string, [string, string, RegExp | null]>)[options.arch];
// (T568.4: a Qwen3.5 whose key heads are wider than the GPU's delta rule takes, which its kind says, forward/linear.ts's
// gpu.unfit(), and createForward() hands on: on the CPU)
const reason = options.arch === "qwen35" && options.linear.key_dim > 128 ? /^linear-attention layers are not on the GPU yet$|\(linear-attention layers are not on the GPU yet\)/ : reasonOfArch;
assert.ok(options[layers], `${prefix} has no ${layers} layers`);
const checkpoint = fs.readFileSync(`${prefix}.bin`);

const py = await loadPyodide();
await py.loadPackage("numpy", { messageCallback: () => {} });
placePython(py, treeOf());
placeKernels(py, treeOf());
py.FS.writeFile("tokenizer.bin", fs.readFileSync(`${prefix}.tokenizer.bin`));
const kernels = compileKernels(fs.readFileSync(built("simdkernel_shared.wasm")), fs.readFileSync(built("simdkernel_relaxed_shared.wasm")));
const { memory, base } = weightsMemory(checkpoint.length, { shared: true });
new Uint8Array(memory.buffer, base, checkpoint.length).set(checkpoint);

// a GPU's worker that is asked for and never answers (but that it ended, once stopped)
const { factory: gpu, made: gpus } = workers({ answer: ended });  // (T261.4: one that is started ends when it is stopped)
const outside = external({ memory, base, size: checkpoint.length, kernels, gpu });
py.globals.set("OUTSIDE", outside);
py.globals.set("OPTIONS", py.toPy(options));
py.runPython(`from llm import Llama
llama = Llama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS)`);
// (a GPU that was started would never say it is ready: do not wait for it for ever)
const status = await Promise.race([outside.engine.gpu, new Promise((resolve) => setTimeout(() => resolve("no answer in 3 s"), 3000))]);
const failures = [];
if (!reason && options.arch === "lfm2") {
  // (T545: started once, with the plan of an LFM2)
  const { plan } = gpus[0]?.posted.find((data: any) => data.type === "start") ?? {};
  const letters = [...options.convolution.layers], places = letters.map((letter, l) => letters.slice(0, l).filter((x) => x === letter).length);
  const count = (letter: string) => letters.filter((x) => x === letter).length;
  if (gpus.length !== 1 || !plan) failures.push(`the GPU's worker was started ${gpus.length} time(s) for ${model}, with ${plan ? "a plan" : "no plan"}`);
  else {
    const wanted = { kinds: letters.map((letter) => (letter === "c" ? "convolution" : "attention")), places, taps: options.convolution.taps,
      matrices: { wq: ["attention", count("a")], wk: ["attention", count("a")], wv: ["attention", count("a")], wo: ["attention", count("a")],
        w1: [null, letters.length], w2: [null, letters.length], w3: [null, letters.length], win: ["convolution", count("c")], wout: ["convolution", count("c")] },
      conv: ["convolution", options.convolution.taps * plan.dim], tokens: true };
    const got = { kinds: plan.kinds, places: plan.places, taps: plan.convolution?.taps,
      matrices: Object.fromEntries(Object.entries(plan.matrices).map(([name, m]: [string, any]) => [name, [m.of ?? null, m.layers.length]])),
      conv: [plan.vectors.conv?.of, plan.vectors.conv?.size], tokens: Boolean(plan.tokens) };
    if (JSON.stringify(got) !== JSON.stringify(wanted)) failures.push(`the plan says ${JSON.stringify(got)}, where ${JSON.stringify(wanted)} is to be`);
  }
} else if (!reason && options.arch === "qwen35") {
  // (T271.2: started once, with the plan of a Qwen3.5)
  const { plan } = gpus[0]?.posted.find((data: any) => data.type === "start") ?? {};
  const linear = options.linear, count = plan?.layers;
  if (gpus.length !== 1 || !plan) failures.push(`the GPU's worker was started ${gpus.length} time(s) for ${model}, with ${plan ? "a plan" : "no plan"}`);
  else {
    const kinds = Array.from({ length: count }, (_, l) => ((l + 1) % linear.every ? "linear" : "attention"));
    const places = kinds.map((kind, l) => kinds.slice(0, l).filter((x) => x === kind).length), of = (kind: string) => kinds.filter((x) => x === kind).length;
    const mixed = 2 * linear.key_heads * linear.key_dim + linear.value_heads * linear.value_dim;
    const wanted = { kinds, places, linear: { keyHeads: linear.key_heads, valueHeads: linear.value_heads, keyDim: linear.key_dim, valueDim: linear.value_dim, taps: linear.conv },
      matrices: { wq: ["attention", of("attention")], wk: ["attention", of("attention")], wv: ["attention", of("attention")], wo: ["attention", of("attention")],
        // (T568.4: the kinds' own after every model's, in the table's order: the attending layers' gate, then the linear layers')
        w1: [null, count], w2: [null, count], w3: [null, count], wg: ["attention", of("attention")], wqkv: ["linear", of("linear")], wz: ["linear", of("linear")],
        wout: ["linear", of("linear")] },
      vectors: { conv: ["linear", linear.conv * mixed], wb: ["linear", linear.value_heads * plan.dim], wa: ["linear", linear.value_heads * plan.dim],
        dtBias: ["linear", linear.value_heads], decay: ["linear", linear.value_heads], deltaNorm: ["linear", linear.value_dim] }, tokens: true };
    const got = { kinds: plan.kinds, places: plan.places, linear: plan.linear,
      matrices: Object.fromEntries(Object.entries(plan.matrices).map(([name, m]: [string, any]) => [name, [m.of ?? null, m.layers.length]])),
      vectors: Object.fromEntries(Object.keys(wanted.vectors).map((name) => [name, [plan.vectors[name]?.of, plan.vectors[name]?.size]])), tokens: Boolean(plan.tokens) };
    if (JSON.stringify(got) !== JSON.stringify(wanted)) failures.push(`the plan says ${JSON.stringify(got)}, where ${JSON.stringify(wanted)} is to be`);
  }
} else if (!reason) {
  // (T261.4: started once, with the plan of a Gemma 3; T344: or of a Spark-X2.5, the exact GELU, no norms behind and
  // the gate of each head, a row a head of every layer)
  const { plan } = gpus[0]?.posted.find((data: any) => data.type === "start") ?? {};
  const { layers: local, window } = options.local, count = plan?.layers, spark = options.arch === "spark";
  if (gpus.length !== 1 || !plan) failures.push(`the GPU's worker was started ${gpus.length} time(s) for ${model}, with ${plan ? "a plan" : "no plan"}`);
  else {
    const wanted = { activation: spark ? "gelu_erf" : "gelu", windows: Array.from({ length: count }, (_, l) => (local.includes(l) ? window : 0)), local: [...local].sort((a, b) => a - b),
      posts: spark ? [] : ["attentionPost", "ffnPost"], tables: true, tokens: true, gate: spark ? [plan.heads, count] : null };
    const gate = plan.matrices.head_gate;
    const got = { activation: plan.activation, windows: plan.windows, local: plan.local, posts: Object.keys(plan.vectors).filter((name) => name.endsWith("Post")),
      tables: options.arch === "gemma2" ? plan.scoreSoftcap === options.score_softcap : (plan.localCos > 0 && plan.localSin > 0 && plan.localCos !== plan.cos), tokens: Boolean(plan.tokens), gate: gate ? [gate.rows, gate.layers.length] : null };
    if (JSON.stringify(got) !== JSON.stringify(wanted)) failures.push(`the plan says ${JSON.stringify(got)}, where ${JSON.stringify(wanted)} is to be`);
  }
} else {
  if (gpus.length !== 0) failures.push(`the GPU's worker was started ${gpus.length} time(s) for ${model}`);
  if (!reason.test(status ?? "")) failures.push(`the status line says "${status}", not why the GPU is not used`);
  if (!reason.test(outside.engine.gpuStatus ?? "")) failures.push(`gpuStatus is "${outside.engine.gpuStatus}"`);
}
await outside.engine.release();
if (failures.length) {
  console.error(`FAILED\n- ${failures.join("\n- ")}`);
  process.exit(1);
}
console.log(reason ? `ok: ${model} with a GPU adapter present stays on the CPU, its GPU's worker never started (${status})`
  : options.arch === "lfm2" ? `ok: ${model} with a GPU adapter present starts the GPU's worker once, with a plan of its layers' kinds and places, its taps, and its steps`
  : options.arch === "qwen35" ? `ok: ${model} with a GPU adapter present starts the GPU's worker once, with a plan of its layers' kinds and places, its linear-attention layers' sizes, matrices and vectors, and its steps`
  : `ok: ${model} with a GPU adapter present starts the GPU's worker once, with a plan of its window, its local layers' tables, ${options.arch === "spark" ? "its exact GELU and the gate of its heads" : "its norms behind and GEGLU"}, and its steps`);
process.exit(0);
