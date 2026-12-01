// T357.3: the verdicts of tests/gpu/gpu-check.ts, a part of that tool: what the harness posted for the quantizers and
// for a model (its runs on the CPU and with the GPU, lines.ts's lines) against the model's case (NumPy's
// answers), said in the log's lines, and whether any of them failed. Functions of what they are given: no GPU, no
// browser, no Pyodide (tests/gpu/gpu-check-parts-check.ts runs them on made-up numbers).
import { floats, worstRow, worstAt, argmax, logSoftmax, divergence, scaleOff, held, padded } from "./measures.ts";
import { NOT_FINITE_STATUS, NOT_FINITE_KV_STATUS, GPU_LINE, HALF_LINE, K, K_PACKED, K_HALF, REAL_CEILING, SCALE_LINE, TIE } from "./lines.ts";
import { stepsRight } from "./steps.ts";
import { layerTables } from "./tables.ts";

// the status of a GPU that takes the prompts (T152: what it says of the tokens after it)
// (T152: "prompts and answers on WebGPU", or "prompts on WebGPU, answers on the CPU")
const promptsOnGpu = (note: string | null | undefined) => /^prompts (and answers )?on WebGPU($|, )/.test(note ?? "");
// T241's review: the quantizers alone (the harness's quantizerProbe): the word of every group's scale as the contract in
// shaders.js says (a finite group's the largest |value| / 127, a group with a NaN or an infinity a NaN)
function quantizersWrong(outcome: any) {
  let failed = false;
  const q = outcome.quantizers;
  if (q?.rows) {
    const wrong = q.rows.filter((r: any) => !r.ok);
    console.log(`the quantizers alone (QUANTIZE, NORM_QUANTIZE): ${q.rows.length - wrong.length} of ${q.rows.length} groups' scale words as they are to be (a finite group's the largest |value| / 127, ` +
      `a group with a NaN or an infinity a NaN)${wrong.length ? ` — FAILED\n    - ${wrong.map((r: any) => `${r.shader}, ${r.what}: the word is ${r.word}, where ${r.want} is to be`).join("\n    - ")}` : ""}`);
    failed ||= wrong.length > 0;
  } else if (q?.error) {
    console.log(`the quantizers alone: FAILED\n    - ${q.error}`);
    failed = true;
  } else console.log(`the quantizers alone: not tried (${q?.skipped ?? "no answer"})`);
  return failed;
}
// T674: a yardstick of the lines by layer (keys16, keys8 or keysH and their values: "16", "8" or "H"), the largest at
// each layer of NumPy's sample's distance from NumPy's and of each nudged run's (the reference's nudged, where it has
// them), byLayer() measuring each. A NaN in any sample is the layer's (Math.max())
function yardstick(ref: any, name: string, byLayer: (got: { keys: string; values: string }) => number[]) {
  const samples = [ref, ...(ref.nudged ?? [])].map((each) => byLayer({ keys: each[`keys${name}`], values: each[`values${name}`] }));
  return samples[0].map((_: number, l: number) => Math.max(...samples.map((sample) => sample[l])));
}
// a model's lines (the CPU's, each run's, the steps', the tables) and whether any of them failed
function modelWrong(cases: any[], { id, cpu: cpuRun, gpu: runsGiven, late, refused, remembered, alone, broken, nanSeconds, heldFrom }: any) {
  let failed = false;
  const found = cases.find((entry: any) => entry.id === id), n = found.reference.tokens.length - 1;
  // (T334.1: a Gemma 4's layers that keep their own keys and values, each of its own width: as rows of the widest, padded())
  const [dim, , every, heads, kvHeads] = found.reference.header, layers = found.reference.attending ?? every, widths = found.reference.widths;
  const kvDim = widths ? Math.max(...widths) : (found.headDim || dim / heads) * kvHeads;
  // T558.1: of a layer whose keys and values the CPU keeps in a ring (a window's), the positions the ring still holds
  // alone (the harness's heldFrom): the rows before them zeroed in NumPy's and in every run's alike
  const rows = (b64: string) => held(padded(b64, widths, kvDim), heldFrom, n, kvDim);
  const kept = (run: any): any => run && { ...run, keys: rows(run.keys), values: rows(run.values), ...(run.again ? { again: kept(run.again) } : {}) };
  const r = found.reference, c = { ...found, reference: { ...r, ...kept(r), ...(r.keys16 ? { keys16: rows(r.keys16), values16: rows(r.values16) } : {}),
    ...(r.keys8 ? { keys8: rows(r.keys8), values8: rows(r.values8) } : {}),
    ...(r.keysH ? { keysH: rows(r.keysH), valuesH: rows(r.valuesH) } : {}),
    ...(r.nudged ? { nudged: r.nudged.map((each: Record<string, string>) => Object.fromEntries(Object.entries(each).map(([name, b64]) => [name, rows(b64)]))) } : {}) } };
  const ref = c.reference, cpu = kept(cpuRun), runs = runsGiven.map(kept);
  const exact = { keys: ref.keys, values: ref.values };
  // T187: the worst row of every layer (the lines are held a layer at a time)
  const byLayer = (got: { keys: string; values: string }, want = exact) => Array.from({ length: layers }, (_, l) => {
    const layer = (b64: string) => floats(b64).subarray(l * n * kvDim, (l + 1) * n * kvDim);
    return Math.max(worstRow(layer(got.keys), layer(want.keys), kvDim), worstRow(layer(got.values), layer(want.values), kvDim));
  });
  const kv = (run: { keys: string; values: string }, want = exact) => Math.max(worstRow(floats(run.keys), floats(want.keys), kvDim), worstRow(floats(run.values), floats(want.values), kvDim));
  // T153: the first layer's alone (a wrong step shows there already; the float16 of the cache grows over the layers)
  const first = (b64: string) => floats(b64).subarray(0, n * kvDim);
  const firstKv = (run: { keys: string; values: string }, want = exact) => Math.max(worstRow(first(run.keys), first(want.keys), kvDim), worstRow(first(run.values), first(want.values), kvDim));
  // T187: the first layer's scale against NumPy's, the larger of the keys' and the values'
  const scale = (run: { keys: string; values: string }, want = exact) => [scaleOff(first(run.keys), first(want.keys)), scaleOff(first(run.values), first(want.values))]
    .reduce((worst, x) => (Math.abs(x) > Math.abs(worst) ? x : worst), 0);
  const cpuKv = kv(cpu);
  // T153: E16, NumPy's answer with its cache in float16 against NumPy's. T187: Q8, with the matrices' inputs in 8 bits
  const half = { keys: ref.keys16, values: ref.values16 }, eight = { keys: ref.keys8, values: ref.values8 };
  const e16 = kv(half), q8 = kv(eight), q8First = firstKv(eight);
  // T674: the lines' yardsticks a layer at a time, E16's and (T562) H16's (the matrices' weights and inputs in float16
  // as well, the f16 tiles' arithmetic), each the largest of NumPy's sample and of its runs that round numbers a
  // millionth off (reference.ts's nudged()): one sample of a deep model's roundings was 3 times larger at one layer than
  // at the next (the real Gemma 4 E2B's, T334.5), and a GPU as it should be went past the lines there. Q8's stays
  // NumPy's one sample (q8s): the largest of the three took the made-up E2B's packed shaders that read layer 0's FFN norm
  // in every layer (in NumPy) from 1.38 of their lines to 1.02 (lines.ts). The largest (q8Spread) is said beside it, and
  // a real model's packed shaders past their line are reported, not failed (below)
  const e16s = yardstick(ref, "16", byLayer), q8s = byLayer(eight), q8Spread = yardstick(ref, "8", byLayer);
  const h16s = ref.keysH ? yardstick(ref, "H", byLayer) : e16s.map(() => 0);
  const want = floats(ref.logits), largest = want.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  const p = logSoftmax(want), top = argmax(want);
  const tenBest = [...want.keys()].sort((i, j) => want[j] - want[i]).slice(0, 10);
  const logits = (b64: string) => {
    const got = floats(b64);
    return { kl: divergence(p, got), ten: tenBest.reduce((m, i) => Math.max(m, Math.abs(got[i] - want[i])), 0) / largest, token: argmax(got) };
  };
  // the most likely token NumPy's, or one NumPy gives at least half the probability of its own (a near tie)
  const near = (token: number) => token === top || p[token] >= p[top] - TIE;
  const cpuLogits = logits(cpu.logits);
  const measures = { e16, q8, cpuLogits, logits, scale, kl16: divergence(p, floats(ref.logits16)), kl8: divergence(p, floats(ref.logits8)) };
  console.log(`${id} (${layers} layers, ${heads} heads, ${kvHeads} of keys and values, ${n} tokens): the CPU's keys and values ` +
    `${cpuKv.toExponential(2)} from NumPy's (the first layer's scale ${scale(cpu).toExponential(1)}), logits KL ${cpuLogits.kl.toExponential(2)}, ` +
    `most likely ${cpuLogits.token} ${cpuLogits.token === top ? "as NumPy's" : `(NumPy's ${top})`}, the prompt ${(cpu.promptMs / n).toFixed(2)} ms a token; ` +
    `E16 (NumPy's cache in float16) ${e16.toExponential(2)} (KL ${measures.kl16.toExponential(1)}, scale ${scale(half).toExponential(1)}); ` +
    `Q8 (and its matrices' inputs in 8 bits) ${q8.toExponential(2)}, the first layer ${q8First.toExponential(2)} (KL ${measures.kl8.toExponential(1)}, scale ${scale(eight).toExponential(1)})`);
  if (late) {
    // T147: a request forward.js gave up on is answered by nothing
    const tried = promptsOnGpu(late.note) && late.gpuTokens === 0;
    // T148: and the CPU did those blocks itself: its keys are the CPU's own run's, to the bit
    const cpuDid = late.keys === cpuRun.keys;  // (T558.1: as read, a ring's rows and all)
    const wrong = tried && (late.done !== 0 || late.failed !== 0 || !cpuDid);
    console.log(`  a GPU that answers late: ${!tried ? `not tried (${late.note}, ${late.gpuTokens} tokens on the GPU)` : wrong ? `it answered (done ${late.done}, failed ${late.failed}) or the CPU did not do its blocks (${cpuDid ? "it did" : "it did not"}) — FAILED` : "given up, it wrote nothing, and the CPU did the blocks"}`);
    failed ||= wrong;
  }
  if (refused) {
    // T148: refused before anything was compiled (SwiftShader compiles a shader in 10 to 90 s): within a few seconds
    const right = /a fallback adapter/.test(refused.note) && refused.seconds < 30 && refused.ended;
    console.log(`  a fallback adapter without the tests' leave: ${refused.note} in ${refused.seconds.toFixed(1)} s, ` +
      `${refused.ended ? "its worker ended" : "its worker did not say it ended"}${right ? "" : " — FAILED"}`);
    failed ||= !right;
    // T205: stopped while it got ready, it ends and says so (within forward.js's 5 s)
    const { whileStarting: w } = refused;
    console.log(`  a GPU let go while it got ready: ${w.ended ? "its worker ended" : "its worker did not say it ended"} in ${w.seconds.toFixed(1)} s${w.ended ? "" : " — FAILED"}`);
    failed ||= !w.ended;
  }
  if (alone) {
    // T156: on the GPU alone the same shaders on the same weights write the same keys and values and ids as the run
    // with every byte in memory, to the bit; a step on the CPU throws; a GPU that fails as it opens is lost at once,
    // and says why
    // (T334.3: of the positions the CPU's ring still holds, rows(): the run with the weights here reads its keys and
    // values back from the CPU's cache, whose ring of a window's layer holds the last positions alone, and the GPU alone
    // from its own of every position: synthetic-gemma3-ring's and synthetic-gemma4-e2b's differed in those alone, run
    // 44664946635)
    const { right: r, pieces: p } = alone, alike = rows(r.keys) === rows(alone.keys) && rows(r.values) === rows(alone.values);
    const same = alike && JSON.stringify(r.first) === JSON.stringify(alone.first);
    // (T680: a token forced after the steps, a block of one on the GPU, and a step after it: an id of the vocabulary)
    // (T680's review: and the steps after it are NumPy's greedy[5 ..] but at a near tie, where the steps before it were NumPy's greedy[0 .. 3]: the block of one
    // wrote the keys and values (and the state) of its position as the steps would, to the line of an id)
    const fo = r.forced, ref = found.reference, greedy = ref.greedy;
    const vocabOf = floats(ref.logits).length, greedyRows = floats(ref.greedyLogits);
    const nearTo = (i: number, id: number) => {
      const rowLogits = greedyRows.subarray(i * vocabOf, (i + 1) * vocabOf);
      return id === greedy[i] || logSoftmax(rowLogits)[id] >= logSoftmax(rowLogits)[greedy[i]] - TIE;
    };
    const numpyBefore = r.first?.length === 4 && r.first.every((id: number, i: number) => id === greedy[i]);
    let forcedSame = 0;
    for (; fo?.ids && forcedSame < fo.ids.length && fo.ids[forcedSame] === greedy[5 + forcedSame]; forcedSame++);
    const forcedRight = !fo || (fo.blocks === 1 && fo.ids?.length === 3 && fo.ids.every((id: number) => id >= 0 && id < Math.abs(ref.header[5]))  // (a classifier of its own: a negative vocabulary)
      && (!numpyBefore || forcedSame === 3 || nearTo(5 + forcedSame, fo.ids[forcedSame])));
    const good = !r.lost && r.gpuTokens === n && same && /^prompts and answers on WebGPU/.test(r.status ?? "") && /on it alone/.test(r.threw ?? "")
      && Boolean(p.lost) && /on it alone/.test(p.threw ?? "") && forcedRight;
    // (the made-up model: a CPU far faster than the GPU is taken, and what the page keeps has the device's key)
    const f = alone.cpuFaster, cpuRight = !f || (/the CPU as \/benchmark\/ measured it/.test(f.lost ?? "") && f.verdict?.key === alone.key && /on it alone/.test(f.threw ?? ""));
    console.log(`  on the GPU alone (${(r.stored / 1e6).toFixed(2)} MB here): ${r.lost ? `lost (${r.lost})` : `${r.gpuTokens} tokens of the prompt, keys and values ` +
      `${alike ? "the same to the bit" : "NOT the same"} as with the weights here${heldFrom?.some(Boolean) ? " (the positions the CPU's ring holds)" : ""}, steps ${JSON.stringify(r.first)} ` +
      `(${JSON.stringify(alone.first)}), "${r.status}", ${fo ? `a token forced after them ${fo.threw ? `threw (${fo.threw})` : `${fo.blocks} on the GPU, steps after it ${JSON.stringify(fo.ids)} (NumPy's ${JSON.stringify(greedy.slice(5, 8))}${numpyBefore ? "" : ", not held to them: the steps before it were not NumPy's"})`}, ` : ""}a step on the CPU ${r.threw ? "threw" : "ran"}`}; a GPU that fails as it opens: ${p.lost ? `lost (${p.lost})` : "not lost"}, ` +
      `a step on the CPU ${p.threw ? "threw" : "ran"}${f ? `; a CPU far faster: ${f.lost ? `lost (${f.lost})` : "not lost"}, the verdict ${f.verdict?.key === alone.key ? "with the device's key" : "WITHOUT the device's key"}` : ""}` +
      `${good && cpuRight ? "" : " — FAILED"}`);
    failed ||= !good || !cpuRight;
  }
  if (remembered) {
    // (T296: the same attention of a token taken where it was remembered; and the seconds the GPU's worker took to get
    // ready, its "ready"'s, with nothing remembered, with what the page kept before T296 and with a token's attention too)
    const { first, older, same, other } = remembered;
    const right = same?.remembered === true && other?.remembered === false && same?.tokenAttention === first?.tokenAttention;
    const ready = first?.seconds !== undefined ? `; the GPU ready in ${[first, older, same].map((r) => r?.seconds?.toFixed(2)).join(" s, ")} s ` +
      `(nothing remembered; the matrices, the prompt's attention and a token's layer; and a token's attention ${same?.tokenAttention} too)` : "";
    console.log(`  the shaders remembered: for this adapter ${same?.remembered ? "taken" : "not taken"} (${same?.matrices}), ` +
      `for another ${other?.remembered ? "taken" : "not taken"}${ready}${right ? "" : " — FAILED"}`);
    failed ||= !right;
  }
  for (const gpu of runs) {
    const failures: string[] = [];
    if (!promptsOnGpu(gpu.note)) failures.push(`the GPU did not take it: ${gpu.note}`);
    // T226: the status line of a run whose steps were asked for is the owner's words (forward.js's gpuLine): with the
    // steps on the GPU, or with why they are not (the reason itself in the console alone)
    const line = !gpu.steps ? gpu.note : gpu.steps.why ? "prompts on WebGPU, answers on the CPU" : "prompts and answers on WebGPU";
    if (promptsOnGpu(gpu.note) && gpu.note !== line) failures.push(`the status line is "${gpu.note}", not "${line}"`);
    if (gpu.gpuTokens !== n || gpu.again?.gpuTokens !== n) failures.push(`the GPU took ${gpu.gpuTokens} and ${gpu.again?.gpuTokens} of ${n} tokens`);
    if (gpu.ended === false) failures.push("the GPU's worker did not say it ended within 5 s of the release (T205)");
    if (gpu.past?.gpuTokens !== 0) failures.push(`a block past the GPU's keys and values went to the GPU (${gpu.past?.gpuTokens} tokens)`);
    const kind: "packed" | "f16" | "float32" = /DP4A/.test(gpu.form ?? "") ? "packed" : /f16/.test(gpu.form ?? "") ? "f16" : "float32";
    // T187: the packed shaders' first layer and scale against Q8, their own arithmetic, and all their layers against
    // NumPy's by Q8's distance from it (see lines.ts); the others against NumPy's
    const packed = kind === "packed", [firstStick, name] = packed ? [eight, "Q8"] : [exact, "NumPy's"];
    const shaderLine = kind === "f16" ? HALF_LINE : GPU_LINE;
    // T187: a line a layer (the review: the largest of all layers against the largest of E16's or Q8's let a deep
    // model's early layers go 10 times their own E16 or Q8)
    // (T562: the f16 tiles by H16's distance, their own arithmetic's, as the packed ones by Q8's)
    const lines = e16s.map((e16l: number, l: number) => (packed ? K_PACKED * q8s[l] : kind === "f16" ? Math.max(shaderLine, K_HALF * h16s[l]) : Math.max(shaderLine, K[kind] * e16l)));
    const gpuKv = kv(gpu), againKv = gpu.again ? kv(gpu.again) : NaN, gpuFirst = firstKv(gpu, firstStick);
    const gpuLayers = byLayer(gpu), againLayers = gpu.again ? byLayer(gpu.again) : lines.map(() => NaN);
    const ratios = lines.map((line: number, l: number) => Math.max(gpuLayers[l], againLayers[l]) / line);
    // the worst layer (NaN the worst of all)
    const at = worstAt(ratios);
    Object.assign(gpu, { line: lines[at], ratio: ratios[at], layer: at });
    // T674: a real model's (a <prefix>.json of real=, its case `real: true`) packed shaders past a layer's line are reported, with
    // their worst layer against K_PACKED × the largest Q8 sample (q8Spread), and do not fail: the 8 bits of a deep real
    // model part from Q8 by a boundary's side at one layer and run and not another (T562, T334.5's E2B in English 1.56
    // of its line where it is right), and the made-up models hold the packed shaders' wrong forms (a NaN fails still)
    const spread = packed ? lines.map((_: number, l: number) => Math.max(gpuLayers[l], againLayers[l]) / (K_PACKED * q8Spread[l])) : null;
    // (T674's review: only a case that says it is real, reference.ts's <prefix>.json, so that a case that forgets to say
    // fails; and up to REAL_CEILING times the line, past which a real model's fails as well)
    const reported = packed && c.real === true && ratios[at] > 1 && ratios[at] <= REAL_CEILING;
    if (!(ratios[at] <= 1) && !reported) {
      const ceiling = packed && c.real === true && ratios[at] > REAL_CEILING ?` (T674's review: past ${REAL_CEILING} times its line, where a real model's packed shaders fail too)` : "";
      failures.push(`the keys and values of the GPU's layer ${at} are ${gpuLayers[at].toExponential(2)} and ${againLayers[at].toExponential(2)} from NumPy's (its line ${lines[at].toExponential(2)})${ceiling}`);
    }
    const spreadAt = spread && worstAt(spread);
    const spreadSaid = spread && spreadAt !== null ? `; against ${K_PACKED} × the largest Q8 sample layer ${spreadAt} ${spread[spreadAt].toFixed(2)}` : "";
    const reportedSaid = reported ? ` (T674: a real model's packed shaders past their line are reported, not failed: layer ${at} ${gpuLayers[at].toExponential(2)} and ` +
      `${againLayers[at].toExponential(2)} from NumPy's, its line ${lines[at].toExponential(2)})` : "";
    // T545: the packed shaders' first layer against Q8 is one layer's arithmetic where the first layer attends; an LFM2's
    // first keys and values are of a layer after convolution layers (their inputs rounded to 8 bits on the GPU as Q8
    // rounds them, then B × z × C), where the GPU's 8 bits and Q8's part a little at a tie and the product grows it (the
    // real 230M's and 350M's 1.2e-2 and 2.0e-2 from Q8, run 38852988481, where their layers were 0.38 and 0.41 of their
    // lines): the line of every layer holds those, the float forms' first layer is held as it was
    const oneLayer = !packed || c.plan.layers[0].kind === "attention";
    if (oneLayer && !(gpuFirst <= shaderLine)) failures.push(`the first layer's keys and values are ${gpuFirst.toExponential(2)} from ${name} (line ${shaderLine.toExponential(2)})`);
    const gpuScale = scale(gpu, firstStick), againScale = gpu.again ? scale(gpu.again, firstStick) : NaN;
    if (oneLayer && (!(Math.abs(gpuScale) <= SCALE_LINE) || !(Math.abs(againScale) <= SCALE_LINE))) {
      failures.push(`the first layer's keys and values are scaled by 1 + ${gpuScale.toExponential(2)} and 1 + ${againScale.toExponential(2)} of ${name} (line ${SCALE_LINE})`);
    }
    const gpuLogits = logits(gpu.logits), againLogits = logits(gpu.again.logits);
    if (!near(gpuLogits.token) || !near(againLogits.token)) failures.push(`another most likely token (${gpuLogits.token}, ${againLogits.token}) than NumPy's ${top}, and not a near tie`);
    // T241: a block whose row held a NaN, or an infinity: the GPU answered it, and none of that token's keys and
    // values of any layer came back a finite number (the harness's brokenRows)
    for (const b of gpu.brokenRows?.cases ?? []) {
      if (!b.answered || b.failed || b.finite !== 0) {
        failures.push(`a block with ${b.value} in the row of token ${b.token} (at ${b.at}): the request ${!b.answered ? "was not answered" : b.failed ? "failed" : "was answered"}, and ${b.finite} of that token's ${b.of} keys and values are finite numbers (none is to be)`);
      }
    }
    // (the rows of a block: none where this browser does not put a NaN in this model's rows, gpu-check's NAN_ROUNDS)
    const said: string[] = [];
    if (gpu.brokenRows) {
      said.push(gpu.brokenRows.skipped ? `not tried (${gpu.brokenRows.skipped})`
        : gpu.brokenRows.cases.map((b: any) => `${b.value} ${b.finite} of ${b.of} finite`).join(", "));
    }
    // T243: the same block through forward.js (the harness's refusedBlock): refused whole (no token of it on the GPU,
    // nor of the block after it), the status line says why, and the cache of the two blocks is the CPU's own run's, to
    // the bit (the CPU's kernels would have read the GPU's NaN as finite numbers: the cache held 65536 and more)
    const r = gpu.refusedBlock;
    if (r && !r.skipped) {
      const bits = (b64: string) => { const f = floats(b64); return new Uint32Array(f.buffer, f.byteOffset, f.length); };
      const cpuOwn = (got: string, want: string) => {
        const g = bits(got), w = bits(want), each = g.length / (32 * kvDim);
        // (T558.1: but the positions a ring of the CPU's run no longer holds, which its run read over: a refused block is
        // 32 positions, shorter than a ring's period, so a ring's layers are not compared here at all, its other layers are)
        return g.every((word, i) => Math.floor((i % (32 * kvDim)) / kvDim) < (heldFrom?.[Math.floor(i / (32 * kvDim))] ?? 0)
          || word === w[Math.floor(i / (32 * kvDim)) * n * kvDim + (i % (32 * kvDim))]) && w.length === each * n * kvDim;
      };
      const own = cpuOwn(padded(r.keys, widths, kvDim), padded(cpuRun.keys, widths, kvDim)) && cpuOwn(padded(r.values, widths, kvDim), padded(cpuRun.values, widths, kvDim));
      if (r.gpuTokens !== 0 || r.after !== 0 || !NOT_FINITE_KV_STATUS.test(r.status ?? "") || !own) {
        failures.push(`a block with ${r.value} in the row of token ${r.token} (at ${r.at}) through forward.js: ${r.gpuTokens} of its tokens and ${r.after} with the next block's taken on the GPU, ` +
          `the status line "${r.status}", the cache ${own ? "the CPU's own" : "not the CPU's own"}: the block is to be refused whole, the GPU stopped for keys or values that are not finite, the CPU to take both blocks`);
      }
      said.push(`through forward.js ${r.value} in token ${r.token}: ${r.gpuTokens === 0 && own ? "refused, the cache the CPU's own" : `${r.gpuTokens} tokens taken, the cache ${own ? "the CPU's own" : "not the CPU's own"}`}`);
    } else if (r?.skipped) said.push(`through forward.js not tried (${r.skipped})`);
    const rowsSaid = said.length ? `, the keys and values of a token whose row held ${said.join("; ")}` : "";
    console.log(`  ${gpu.form ?? "no form"}, ${gpu.attention ?? "no attention"}: keys and values ${gpuKv.toExponential(2)} (all at once ${againKv.toExponential(2)}, ` +
      `the first layer ${gpuFirst.toExponential(2)} from ${name}, the CPU's ${firstKv(cpu).toExponential(2)}; ${(gpuKv / e16).toFixed(1)} E16, ${(gpuKv / q8).toFixed(2)} Q8; ` +
      `layer ${at} ${ratios[at].toFixed(2)} of its line${spreadSaid})${reportedSaid}, ` +
      `the first layer's scale ${gpuScale.toExponential(1)} (${againScale.toExponential(1)}), logits KL ${gpuLogits.kl.toExponential(2)} (${againLogits.kl.toExponential(2)}), ` +
      `the prompt ${(gpu.promptMs / n).toFixed(2)} ms a token (${gpu.note})${rowsSaid}` +
      (failures.length ? ` — FAILED\n    - ${failures.join("\n    - ")}` : ""));
    failed ||= failures.length > 0;
    // (evaluated, and said, whatever came before)
    // (T344: and whether the prompt's form was packed, which the steps' keys and values carry)
    const stepsFine = gpu.steps ? stepsRight(c, gpu.steps, { e16s, q8s, kvDim, prompt: gpuLayers, promptPacked: /DP4A/.test(gpu.form ?? "") }) : true;
    failed ||= !stepsFine;
  }
  // T241: a weight of the last layer that is no finite number on the GPU (the harness's brokenWeight): the step was
  // asked of the GPU and refused whole, the status line saying that the logits were not finite; a line a form
  for (const form of [...new Set((broken ?? []).map((b: any) => b.form))]) {
    const failures: string[] = [], said: string[] = [];
    for (const b of broken.filter((x: any) => x.form === form)) {
      const refusedStep = b.asked && b.taken === null && NOT_FINITE_STATUS.test(b.status ?? "");
      if (!refusedStep) {
        failures.push(`${b.name} ${b.value}: ${b.asked ? `the step gave ${JSON.stringify(b.taken)} and the status line "${b.status}"` : `the step was not asked of the GPU (${b.why}; "${b.note}")`}, where it is to be refused whole and say the logits were not finite`);
      }
      said.push(`${b.name} ${b.value} ${refusedStep ? "refused" : "NOT refused"}`);
    }
    console.log(`  a token by ${form}, the GPU holding in its last layer: ${said.join(", ")}${failures.length ? ` — FAILED\n    - ${failures.join("\n    - ")}` : ""}`);
    failed ||= failures.length > 0;
  }
  layerTables(c, cpu, runs, measures);
  // T241's review: what the NaN rounds took of the seconds above, summed over the runs, where this browser runs them
  if (nanSeconds && (Object.values(nanSeconds) as number[]).some((s) => s > 0)) {
    console.log(`seconds of the NaN rounds of ${id}: ${(Object.entries(nanSeconds) as [string, number][]).map(([round, s]) => `${round} ${s.toFixed(1)}`).join(", ")}`);
  }
  return failed;
}

export { promptsOnGpu, quantizersWrong, modelWrong, yardstick };
