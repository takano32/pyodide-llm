// T357.3: the tables of tests/gpu/gpu-check.ts, a part of that tool: what a person reads in the log of a model.
//
// T183: what a person reads to judge it, in the log of CI (the development machine does not run WebGPU's tests): E16,
// how far NumPy's answer moves when nothing but its cache is rounded to float16 (answer(half=True), T153's review), and
// for each model a table of the keys and values by layer, a column E16 and one a run (the CPU's, and the GPU's lettered
// A, B...) against NumPy's, another against NumPy's with its cache in float16, a line a run with its form, its line and
// the ratio to it, how many E16 it is and its most likely token, and the seconds of every step. T187: Q8 (NumPy's
// with the inputs of the layers' matrices in 8 bits as well) beside E16 and a table against it, the first layer's
// scale, the logits' KL divergence and the difference of the ten most likely (in place of the logits' ratio to the
// CPU's).
import { floats, worstRow } from "./measures.ts";

// T183: what a person reads in the log of CI to judge the numbers (Markdown: gpu-prompt.yml puts the log in the run's
// summary too). A table of the keys and values by layer against NumPy's, with E16's column (NumPy's with its cache in
// float16) and T187's Q8 (and its matrices' inputs in 8 bits) beside the runs', where a layer that jumps shows; the same
// against NumPy's with its cache in float16 (what is left is the arithmetic, not the cache); a line a run: its form, its
// line and the ratio to it, how many E16 and Q8, the first layer's scale, its logits' KL and the largest difference of
// NumPy's ten most likely, its most likely token; the seconds of every step. The runs are the GPU's worker's first (the
// forms it chose), then one a form of the matrices (T147), then the attention without subgroups.
function layerTables(c: any, cpu: any, runs: any[], { e16, q8, cpuLogits, logits, scale }: { e16: number; q8: number; cpuLogits: any; logits: (b64: string) => any; scale: (run: any, want?: any) => number }) {
  const ref = c.reference, n = ref.tokens.length - 1;
  // (T334.5: a Gemma 4's rows are the widest layer's, as verdicts.ts's padded() hands them here: by its own heads the
  // tables of the real E2B read layers that were not theirs)
  const [dim, , every, heads, kvHeads] = ref.header, layers = ref.attending ?? every;
  const kvDim = ref.widths ? Math.max(...ref.widths) : (c.headDim || dim / heads) * kvHeads;
  const exact = { keys: ref.keys, values: ref.values }, half = { keys: ref.keys16, values: ref.values16 };
  const eight = { keys: ref.keys8, values: ref.values8 };
  // (T562: H16's distance, the f16 tiles' yardstick)
  const h16 = ref.keysH ? Math.max(...Array.from({ length: layers }, (_, l) => {
    const layer = (b64: string) => floats(b64).subarray(l * n * kvDim, (l + 1) * n * kvDim);
    return Math.max(worstRow(layer(ref.keysH), layer(ref.keys), kvDim), worstRow(layer(ref.valuesH), layer(ref.values), kvDim));
  })) : NaN;
  const byLayer = (got: { keys: string; values: string }, want: { keys: string; values: string }) => Array.from({ length: layers }, (_, l) => {
    const layer = (b64: string) => floats(b64).subarray(l * n * kvDim, (l + 1) * n * kvDim);
    return Math.max(worstRow(layer(got.keys), layer(want.keys), kvDim), worstRow(layer(got.values), layer(want.values), kvDim));
  });
  const e = (x: number) => x.toExponential(1), letter = (i: number) => String.fromCharCode(65 + i);
  const columns = [["CPU", cpu], ...runs.map((run, i) => [letter(i), run])];
  const tables = [[`against NumPy's (E16: NumPy's with its cache in float16; Q8: and the matrices' inputs in 8 bits)`, exact,
    [["E16", half], ["Q8", eight]]], ["against NumPy's with its cache in float16", half, []],
    ["against Q8 (T187: what the packed shaders are held to)", eight, []]];
  for (const [title, want, more] of (tables as any[])) {
    const table = [...more, ...columns].map(([, got]) => byLayer(got, want));
    console.log(`\nkeys and values of ${c.id} by layer, ${title}: the worst row, its largest difference over its largest value\n`);
    console.log(`| layer | ${[...more, ...columns].map(([name]) => name).join(" | ")} |`);
    console.log(`|---:|${table.map(() => "---:").join("|")}|`);
    for (let l = 0; l < layers; l++) console.log(`| ${l} | ${table.map((column) => e(column[l])).join(" | ")} |`);
    console.log(`| all | ${table.map((column) => e(Math.max(...column))).join(" | ")} |`);
  }
  // T674: the samples the lines' yardsticks are the largest of (verdicts.ts's yardstick()), each against NumPy's: E16,
  // Q8 and H16 of NumPy's, and of its runs that round numbers a millionth off ("E16 1"...), where the reference has them.
  // Whether a layer's jump is the roundings' own shows here: in every sample at that layer, or in one alone
  if (ref.nudged?.length) {
    const sampled: Array<[string, { keys: string; values: string }]> = [["E16", "16"], ["Q8", "8"], ...(ref.keysH ? [["H16", "H"]] : [])].flatMap(([name, key]) => [ref, ...ref.nudged].map((each, i) =>
      [i ? `${name} ${i}` : name, { keys: each[`keys${key}`], values: each[`values${key}`] }]));
    const table = sampled.map(([, got]) => byLayer(got, exact));
    console.log(`\nkeys and values of ${c.id} by layer, the samples of the lines' yardsticks against NumPy's (T674: ${ref.nudged.length} more runs of each rounding numbers a millionth off; a layer's yardstick is the largest of its row's E16s, Q8s or H16s)\n`);
    console.log(`| layer | ${sampled.map(([name]) => name).join(" | ")} |`);
    console.log(`|---:|${table.map(() => "---:").join("|")}|`);
    for (let l = 0; l < layers; l++) console.log(`| ${l} | ${table.map((column) => e(column[l])).join(" | ")} |`);
  }
  console.log("");
  const all = (run: any) => Math.max(...byLayer(run, exact));
  const said = (x: any) => `logits KL ${e(x.kl)}, the ten most likely ${e(x.ten)}, most likely ${x.token}`;
  console.log(`- CPU: forward.js on the CPU: ${e(all(cpu))}, ${(all(cpu) / e16).toFixed(1)} E16, ${(all(cpu) / q8).toFixed(2)} Q8, ` +
    `the first layer's scale ${e(scale(cpu))}, ${said(cpuLogits)}`);
  runs.forEach((run, i) => {
    console.log(`- ${letter(i)}: ${run.form ?? "no form"}, ${run.attention ?? "no attention"}: ${e(all(run))} ` +
      `(all at once ${run.again ? e(all(run.again)) : "-"}), the worst layer ${run.layer} at ${run.ratio.toFixed(2)} of its line ${e(run.line)}, ` +
      `${(all(run) / e16).toFixed(1)} E16, ${(all(run) / q8).toFixed(2)} Q8, ${(all(run) / h16).toFixed(2)} H16, ${e(Math.max(...byLayer(run, half)))} from NumPy's with its cache in float16, ` +
      `${e(Math.max(...byLayer(run, eight)))} from Q8, the first layer's scale ${e(scale(run))} (against Q8 ${e(scale(run, eight))}), ${said(logits(run.logits))}${logits(run.logits).token === cpuLogits.token ? " as the CPU's" : ""}`);
  });
  // (T674's review: NumPy's version and BLAS and the CPU of the reference's arithmetic, Pyodide's for a made-up model or
  // one of src/models.ts, the runner's native Python for a real model's <prefix>.json)
  console.log(`\nthe reference of ${c.id}: NumPy ${c.reference.numpy ?? "unknown"} (BLAS ${c.reference.blas ?? "unknown"}) on ${c.cpu ?? "an unknown CPU"}`);
  const seconds: Record<string, number> = { "NumPy (with its cache in float16, Q8 and H16)": c.numpySeconds, "the plan": c.planSeconds, CPU: cpu.seconds };
  runs.forEach((run, i) => { seconds[`${letter(i)} (its GPU ready in ${run.readySeconds.toFixed(1)})`] = run.seconds; });
  console.log(`\nseconds of ${c.id}: ${Object.entries(seconds).map(([step, s]) => `${step} ${s.toFixed(1)}`).join(", ")}\n`);
}

export { layerTables };
