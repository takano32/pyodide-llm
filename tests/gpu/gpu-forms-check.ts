// tests/gpu/gpu-forms-check.ts (T465.1): the model's GPU worker choosing a prompt's forms (src/runtime/gpu/forms.ts), on a
// device that runs no shader (tests/fakes/webgpu.ts) and answers the checks' dispatches as the shaders would
// (tests/fakes/gpu-answers.ts, whose arithmetic is tests/gpu/gpu_answers.py's in NumPy). forms.ts takes a candidate only once
// its output on made-up numbers is JavaScript's; nothing ran it without a GPU (T465: five breaks of a review passed the
// light suite), as nothing wrote the answers. A made-up Llama (tests/fakes/gpu-plans.ts), packed int8 dot on every
// device, each a fallback adapter (a pair of one pass times a form there: the timing is not what is held):
//   - on two devices (none of shader-f16 and subgroups, and both): chooseAttention() checks and takes the device's first
//     option, and chooseMatrices() checks every form the device makes right, times them and takes one;
//   - each check bites: an attention off by a little in one head, a form off in one row of y or writing nothing, the
//     quantized activations off by one in one of fifty codes (a packed form: the float ones read no codes); and takes
//     what is off inside its line; a device's first attention wrong, the next one is taken;
//   - T465.2: a model's own forms: ternary weights (its forms checked right, one off in a row refused), and each of the
//     ten types of llama.cpp's blocks (two a model, on w2's layers, the plan's codebooks the converter's): every form's
//     text of each type checked right, the model's types alone compiled, a type's text off in a row refused by it.
//   - T642.4: the fastest form taken, by a clock the timings read (tests/fakes/gpu-model.ts's costs), on a fallback
//     adapter (a pair a form) and on one that is no fallback (PAIRS pairs).
// Not held here: a window's attention, the forms a page remembers, a token's forms (T465.3, T465.4).
//   node tests/gpu/gpu-forms-check.ts
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";
import { gpuAnswers } from "../fakes/gpu-answers.ts";
import { opened } from "../fakes/gpu-model.ts";

const forms_ = await import(runtimeUrl("gpu/forms.ts"));
const timing_ = await import(runtimeUrl("gpu/timing.ts"));
const { devicePromptForms } = await import(runtimeUrl("shaders/key.ts"));

// (the models, for the cases that spoil one: the same Pyodide as every answerer's)
const { flashTile, quantize } = await gpuAnswers();
// a model off by a little where spoiled() says, after the right one wrote
const off = (model: any, spoiled: (entries: any[]) => void) => (entries: any[], x: any, y: any) => {
  model(entries, x, y);
  spoiled(entries);
};
const output = (entries: any[], binding: number) => {
  const { resource } = entries.find((entry: any) => entry.binding === binding);
  const buffer = resource.buffer ?? resource;
  return new Float32Array(buffer.data.buffer, buffer.data.byteOffset + (resource.offset ?? 0), (resource.size ?? buffer.size) / 4);
};
// Deterministic perturbation even when random row value is near 0
const spoilRow = (entries: any[]) => {
  const out = output(entries, 3);
  out[7] = out[7] * 1.01 + (Math.abs(out[7]) < 0.5 ? 0.05 : 0);
};

for (const features of [[], ["shader-f16", "subgroups"]]) {
  const where = features.length ? "with shader-f16 and subgroups" : "with neither shader-f16 nor subgroups";
  const { m, answers } = await opened({ features });
  await forms_.chooseAttention(m);
  const halves = features.includes("shader-f16");
  assert.equal(m.forms.attention.name, `llama.cpp flash attention tiles${halves ? ", f16, subgroups" : ""}`, `${where}: the device's first option`);
  assert.deepEqual([m.forms.form, m.forms.tried], [null, []], `${where}: the record, nothing of the matrices yet`);
  await forms_.chooseMatrices(m);
  const made = devicePromptForms(m.features, m.device.limits, m.own), wrong = m.forms.tried.filter(({ none }: any) => none?.startsWith("wrong"));
  assert.deepEqual(wrong, [], `${where}: no form wrong`);
  const timed = m.forms.tried.filter(({ ms }: any) => ms !== undefined).map(({ name }: any) => name);
  assert.deepEqual(timed, made.filter(({ none }: any) => !none).map(({ name }: any) => name), `${where}: every form the device makes right, and timed`);
  assert.ok(timed.length >= 2 && timed.includes(m.forms.form.name), `${where}: one taken of ${timed.length}`);
  assert.ok(answers.seen.length > 0);
  console.log(`ok: ${where}: ${m.forms.attention.name} checked and taken; ${timed.length} forms right and timed (${timed.join(", ")}), ${m.forms.form.name} taken`);
}

// each check bites
{
  // the attention off in its second head of the first token, by 1% of a value
  const { m } = await opened({ spoil: { attention: off(flashTile(16), (entries: any[]) => { output(entries, 3)[16] += 0.05; }) } });
  await assert.rejects(forms_.chooseAttention(m), /no attention is right on this GPU \(llama\.cpp flash attention tiles: its output is .* of the largest value from JavaScript's/,
    "an attention a little off in one head");
}
{
  // a form off in one row of y
  const { m: spoilt } = await opened({ spoil: { form: (right: any) => off(right, spoilRow) } });
  await forms_.chooseAttention(spoilt);
  await assert.rejects(forms_.chooseMatrices(spoilt), /no tiled shader is right on this GPU \(.*: wrong: products .* from JavaScript's/, "a form off in one row");
  // y left as it was: the product never written
  const { m: idle } = await opened({ spoil: { form: () => () => {} } });
  await forms_.chooseAttention(idle);
  await assert.rejects(forms_.chooseMatrices(idle), /wrong: products/, "a form that writes nothing");
}
{
  // the quantized activations off by one in a code of fifty (more than tiledOff's 1% of codes that may differ)
  const { m } = await opened({ spoil: { quantize: off(quantize, (entries) => {
    const { resource } = entries.find((entry: any) => entry.binding === 1), buffer = resource.buffer ?? resource;
    // (one step towards zero: a code of 127 or -128 moved past its edge would be far, another wrong)
    for (let i = 0; i < buffer.size; i += 50) buffer.data[i] = (buffer.data[i] + (buffer.data[i] < 128 ? -1 : 1)) & 255;
  }) } });
  await forms_.chooseAttention(m);
  await forms_.chooseMatrices(m);
  // (the packed forms read the codes; the float ones do not, and are right: one of them is taken)
  const packed = devicePromptForms(m.features, m.device.limits, m.own).filter(({ none, packed }: any) => !none && packed).map(({ name }: any) => name);
  assert.ok(packed.length > 0);
  for (const name of packed) assert.match(m.forms.tried.find((tried: any) => tried.name === name)?.none ?? "", /^wrong: .* are not quantize_x's/, `${name}: quantized activations off by one in a code of fifty`);
  assert.ok(!m.forms.form.packed, "a float form taken");
}
console.log("ok: each check bites: an attention, a form and a quantization a little off are refused, and a form that writes nothing");

// and takes what is a little off inside its line (T465.1's review: a line drawn too tight passed): the attention off by
// 0.1% of the largest value in one head (its line 0.4%), a form's one row off by 3e-5 of itself (the float forms' line
// 1e-4 of a row's size), the quantized codes off by one in one of 400 (1% of them may differ)
{
  const { m } = await opened({ spoil: { attention: off(flashTile(16), (entries: any[]) => { output(entries, 3)[16] += 0.004; }),
    quantize: off(quantize, (entries) => {
      const { resource } = entries.find((entry: any) => entry.binding === 1), buffer = resource.buffer ?? resource;
      for (let i = 0; i < buffer.size; i += 400) buffer.data[i] = (buffer.data[i] + (buffer.data[i] < 128 ? -1 : 1)) & 255;
    }) } });
  await forms_.chooseAttention(m);
  assert.equal(m.forms.attention.name, "llama.cpp flash attention tiles", "an attention inside its line");
  await forms_.chooseMatrices(m);
  assert.deepEqual(m.forms.tried.filter(({ none }: any) => none), [], "codes a little off, inside the line: every form right");
  const { m: near } = await opened({ spoil: { form: (right: any) => off(right, (entries: any[]) => { output(entries, 3)[7] *= 1 + 3e-5; }) } });
  await forms_.chooseAttention(near);
  await forms_.chooseMatrices(near);
  assert.deepEqual(near.forms.tried.filter(({ none }: any) => none), [], "a row a little off, inside the line: right");
}
// a device's first attention wrong: the next one taken (the f16 and subgroups texts off, the plain tiles right)
{
  const { m } = await opened({ features: ["shader-f16", "subgroups"], spoil: { halves: off(flashTile(16), (entries: any[]) => { output(entries, 3)[16] += 0.05; }) } });
  await forms_.chooseAttention(m);
  assert.equal(m.forms.attention.name, "llama.cpp flash attention tiles", "the plain tiles, after the f16 ones were wrong");
}
console.log("ok: what is a little off inside its line is taken, and a device's first attention wrong gives the next one");

// ---- T465.2: a model's own forms: ternary weights, and llama.cpp's blocks (the ten types, two a model on w2's layers)
{
  const { m } = await opened({ weights: "ternary" });
  await forms_.chooseAttention(m);
  await forms_.chooseMatrices(m);
  const made = devicePromptForms(m.features, m.device.limits, m.own).filter(({ none }: any) => !none).map(({ name }: any) => name);
  assert.ok(made.length > 0 && made.every((name: string) => name.endsWith(", ternary")), `a ternary model's own forms: ${made.join(", ")}`);
  assert.deepEqual(m.forms.tried.filter(({ none }: any) => none), [], "ternary: every form right");
  assert.ok(m.forms.form.ternary);
  // (a ternary form off in one row: wrong)
  const { m: spoilt } = await opened({ weights: "ternary", spoil: { form: (right: any) => off(right, spoilRow) } });
  await forms_.chooseAttention(spoilt);
  await assert.rejects(forms_.chooseMatrices(spoilt), /no tiled shader is right on this GPU \(.*, ternary: wrong: products/, "a ternary form off in one row");
  console.log(`ok: ternary: ${made.join(", ")} checked right, ${m.forms.form.name} taken; one off in a row refused`);
}
const PAIRS_OF_TYPES = [["Q2_K", "Q4_K"], ["IQ2_XXS", "IQ2_XS"], ["IQ2_S", "IQ3_XXS"], ["IQ3_S", "IQ1_S"], ["IQ1_M", "IQ4_XS"]];
for (const types of PAIRS_OF_TYPES) {
  const { m } = await opened({ weights: types });
  await forms_.chooseAttention(m);
  await forms_.chooseMatrices(m);
  assert.deepEqual(m.forms.tried.filter(({ none }: any) => none), [], `${types.join(" and ")}: every form right`);
  assert.deepEqual(Object.keys(m.forms.form.blockPipelines).sort(), [...types].sort(), `${types.join(" and ")}: the texts of the model's types alone compiled`);
  // (the second type's text off in one row: the form is wrong, said by that text)
  const { m: spoilt } = await opened({ weights: types, spoil: { block: (right: any, packing: string) => (packing === types[1] ? off(right, spoilRow) : right) } });
  await forms_.chooseAttention(spoilt);
  await assert.rejects(forms_.chooseMatrices(spoilt), new RegExp(`wrong: its ${types[1]} text: products`), `${types[1]}'s text off in one row`);
}
console.log(`ok: llama.cpp's blocks: each of the ten types' texts checked right on the forms the device makes (${PAIRS_OF_TYPES.flat().join(", ")}), and each second of a pair off in a row refused by its text`);
// ---- T642.4: the fastest form taken, by the clock the timings read (gpu-model.ts's costs: a dispatch of the form
// asked for 1 ms (its text and its constants), another form's 2 ms, the quantization's none, so that it alone is the fastest): the first form the device makes right, and the last.
// A fallback adapter times each by one pair after one pass to warm up: three submissions, the clock read twice each;
// one that is no fallback (a pass of 20 ms a dispatch, TIMED_MS at the least: n stays 1) by the pass that sets n and
// PAIRS pairs
{
  // (a pipeline of form: its text, and its override constants (llama.cpp's tiles are one text of two sizes))
  const formOf = ({ code, constants }: { code: string; constants?: Record<string, number> }, form: any) => code === form.code && JSON.stringify(constants ?? {}) === JSON.stringify(form.constants ?? {});
  const { m: first } = await opened();
  const right = devicePromptForms(first.features, first.device.limits, first.own).filter(({ none }: any) => !none);
  // (the costs: a dispatch of the target ms, of another form twice that, of what is no form's (the quantization) none)
  const costsOf = (target: any, ms: number) => (pipeline: { code: string; constants?: Record<string, number> }) => (formOf(pipeline, target) ? ms : right.some((form: any) => formOf(pipeline, form)) ? 2 * ms : 0);
  for (const target of [right[0], right.at(-1)]) {
    const { m, clock } = await opened({ costs: costsOf(target, 1) });
    await forms_.chooseAttention(m);
    const before = clock.reads;
    await forms_.chooseMatrices(m);
    assert.equal(m.forms.form.name, target.name, `the fastest of ${right.length} taken: ${target.name}`);
    const ms = Object.fromEntries(m.forms.tried.map(({ name, ms }: any) => [name, ms]));
    assert.ok(right.every(({ name }: any) => name === target.name || ms[name] > ms[target.name]), `${target.name}: the least ms (${JSON.stringify(ms)})`);
    assert.equal(clock.reads - before, right.length * 3 * 2, "a fallback adapter: one pass to warm up and one pair a form");
  }
  // (the difference of a pass of n and one of 2n: the form asked for costs 1000 ms a submission and 1 a dispatch, another form
  // 0 and 2: a time of one submission alone would take the other, the difference (the cost of n passes) takes the one asked for)
  for (const fallback of [true, false]) {
    for (const target of [right[0], right.at(-1)]) {
      const own = costsOf(target, fallback ? 1 : 20);
      const { m } = await opened({ fallback, costs: own, overhead: (pipeline) => (formOf(pipeline, target) ? 100000 : 0) });
      await forms_.chooseAttention(m);
      await forms_.chooseMatrices(m);
      assert.equal(m.forms.form.name, target.name, `${fallback ? "a fallback adapter" : "no fallback"}: the difference of n and 2n passes taken, not a submission's time (${target.name})`);
    }
  }
  const { m, clock } = await opened({ fallback: false, costs: costsOf(right[0], 20) });
  await forms_.chooseAttention(m);
  const before = clock.reads;
  await forms_.chooseMatrices(m);
  assert.equal(m.forms.form.name, right[0].name, "no fallback: the fastest taken");
  assert.equal(clock.reads - before, right.length * (2 + 2 * timing_.PAIRS) * 2, "no fallback: a pass to warm up, one that sets n, and PAIRS pairs a form");
  console.log(`ok: T642.4: the fastest of ${right.length} forms taken by the clock (${right[0].name}, ${right.at(-1).name}), one pair each on a fallback adapter, ${timing_.PAIRS} on another`);
}
console.log("gpu-forms-check: ok");
