// T769: GPU harness setup and quantizer probe helpers (split from harness.js).
const search = "?v=gpu-check";
const { compileKernels, compileBlocks, createForward, weightsMemory, footprint, external, gpuOnlyWeights, gpuOnlyPlan, layerWeightsOf, tableHole, placer } = await import("/runtime/forward.ts" + search);
const { ringPositions } = await import("/runtime/forward/memory.ts" + search);  // (T641.10: the part; forward.ts no longer hands it out)
const { GPU_DONE, GPU_FAILED, GPU_BEAT, GPU_WANTED } = await import("/runtime/jobs.ts" + search);
const fetched = async (url) => new Uint8Array(await (await fetch(url)).arrayBuffer());
// T334.5: a file read as it comes, each piece handed to put(where it is in the file, its bytes): no copy of it whole
// (T334.3: put may be async, waited for before the next piece: the GPU alone's room())
// (and a fetch that fails before anything comes is said with its cause and asked once more: run 44663016258's second
// stream of a checkpoint failed so, a connection the server had closed while this thread waited on the GPU)
const streamed = async (url, put) => {
  const response = await fetch(url).catch((error) => {
    progress(`${url}: ${error?.message ?? error} (${error?.cause?.message ?? error?.cause ?? "no cause"}): asked again`);
    return fetch(url);
  });
  const reader = response.body.getReader();
  for (let at = 0; ;) {
    const { done, value } = await reader.read();
    if (done) return at;
    await put(at, value);
    at += value.length;
  }
};
const b64 = (floats) => {
  const bytes = new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
  let text = "";
  for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return btoa(text);
};
const openGpu = () => new Worker("/runtime/gpu.ts" + search, { type: "module" });
// T241: the numbers of the requests the harness itself sends the GPU's worker (forward.js counts its own from 1)
let ownSerial = 0x40000000;
// T243: the blocks forward.js is to refuse, a run each of those that end with it (refusedBlock): the value in the row
// of a token (the block's first and its last), at a column
let refusals = 0;
// T147: every tiled shader of the matrices this adapter can make (each forced in a run of its own), and the one the
// GPU's worker chooses by timing them (the first run)
const wgsl = await import("/runtime/shaders.ts" + search);
const adapter = await navigator.gpu?.requestAdapter();
// (T232, ternary: those of a model of ternary weights, the packed ones alone; T547.2.3: or a model's of Q4_K blocks;
// --forms does not narrow them)
const formsOf = (own) => (!adapter ? [] : wgsl.promptForms({ half: adapter.features.has("shader-f16"), subgroups: adapter.features.has("subgroups"),
  packed: navigator.gpu.wgslLanguageFeatures?.has("packed_4x8_integer_dot_product"),
  memory: adapter.limits.maxComputeWorkgroupStorageSize, threads: adapter.limits.maxComputeInvocationsPerWorkgroup, own })
  .filter((form) => !form.none).map((form) => form.name).filter((name) => own || !ONLY.length || ONLY.some((part) => name.includes(part))));
// T152: the forms of a token's layer this adapter can make (gpu.js's TOKEN_FORMS), each forced in a run of its own
// (T271.1: a model in a rotated basis takes those with the norms apart alone, gpu/tokens.ts's tokenCandidates();
// T642.14: a ternary model's are the DP4A ones under int8's names, its matrices taken by their roles' keys, and of
// every arch: the plain DP4A form's leaving out of the archs but Llama's below is int8's)
const features = navigator.gpu?.wgslLanguageFeatures;
const tokenFormsOf = (ternary, rotated) => tokenFormsAll(ternary).filter((name) => !rotated || name.endsWith("the norms apart"));
const tokenFormsAll = (ternary) => (!adapter ? [] : ternary
  ? (features?.has("packed_4x8_integer_dot_product") ? ["DP4A, fused (T175)", "DP4A, fused (T175), the norms apart"] : [])
  : ["llama.cpp, fused (T150)",
    ...(adapter.features.has("subgroups") && features?.has("subgroup_id") ? ["llama.cpp, fused (T150), subgroups"] : []),
    ...(features?.has("packed_4x8_integer_dot_product") ? ["DP4A, fused (T175)", "DP4A, fused (T175), the norms apart"] : [])]);
// T224: the attentions of a token this adapter can make (gpu.js's chooseTokenAttention), each forced in a run of its own
// with the first form of a token's layer
const tokenAttentions = !adapter ? [] : [...(adapter.features.has("subgroups") && features?.has("subgroup_id") ? ["llama.cpp flash_attn_vec, subgroups"] : []),
  "llama.cpp flash_attn_vec", "the prompt's attention tiles"];
// T241's review: the two quantizers alone (QUANTIZE and NORM_QUANTIZE of shaders.js) on groups that hold a value that is no
// finite number, and the word each stores for a group's scale (xs, a u32). The rounds of the layers below cannot tell a scale
// of infinity from a NaN one: it makes a row of the next matrix infinite, and the next norm's 0 x inf a NaN, on lavapipe and
// SwiftShader alike (the implementer's mutants "no-or" and "no-select" passed all of them). A finite group's word is to be the
// scale of JavaScript's quantize_x (the largest |value| / 127, within 1e-4: a device's division and square root are not
// rounded exactly); a group with a NaN or an infinity (a NaN's own, an infinity of a value, a NaN or an infinity of the norm's
// weight, what the norm makes of a row that holds an infinity) a NaN word: the exponent all ones and a fraction. The inputs
// are words, so that a signalling NaN and a negative one arrive as they are written. Returns { rows: [{ shader, what, word,
// want, ok }] } (a row a group), or { skipped } or { error }
const quantizerProbe = async () => {
  // (an adapter of its own: an adapter makes one device, and this harness reads its features and key beside the probe)
  const own = await navigator.gpu?.requestAdapter();
  if (!own) return { skipped: "no adapter" };
  const device = await own.requestDevice();
  const STORAGE = 0x80, UNIFORM = 0x40, COPY_SRC = 0x04, COPY_DST = 0x08, MAP_READ = 0x01, GROUP = wgsl.GROUP;
  const room = (bytes) => Math.max(16, Math.ceil(bytes / 16) * 16);
  const make = (code) => device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  const upload = (data, usage) => {
    const buffer = device.createBuffer({ size: room(data.byteLength), usage: usage | COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const output = (bytes) => device.createBuffer({ size: room(bytes), usage: STORAGE | COPY_SRC });
  // one dispatch of pipeline on the buffers (binding 0, 1, ...), then the count words of the one at scaleAt
  const scales = async (pipeline, buffers, scaleAt, workgroups, count) => {
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const back = device.createBuffer({ size: room(count * 4), usage: MAP_READ | COPY_DST });
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(workgroups, 1, 1);
    pass.end();
    encoder.copyBufferToBuffer(buffers[scaleAt], 0, back, 0, room(count * 4));
    device.queue.submit([encoder.finish()]);
    await back.mapAsync(MAP_READ);
    const got = Array.from(new Uint32Array(back.getMappedRange().slice(0)).subarray(0, count));
    back.unmap();
    return got;
  };
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  const bits = (value) => ((f32[0] = value), u32[0]);
  const float = (word) => ((u32[0] = word), f32[0]);
  const isNaNWord = (word) => ((word >>> 23) & 0xff) === 0xff && (word & 0x7fffff) !== 0;
  let seed = 241;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const spread = (width, count = GROUP) => Array.from({ length: count }, () => bits(Math.fround((random() * 2 - 1) * width)));
  const at = (word, index, rest = 1.5) => Array.from({ length: GROUP }, (_, i) => (i === index ? word : bits(rest)));
  const INF = 0x7f800000, NEGATIVE_INF = 0xff800000, NAN = 0x7fc00000, SIGNALLING = 0x7f800001, NEGATIVE_NAN = 0xffc00000, LARGEST = 0x7f7fffff;
  const rows = [];
  const say = (shader, what, word, want, tolerance) => {
    const ok = want === "NaN" ? isNaNWord(word) : !isNaNWord(word) && Number.isFinite(float(word)) && Math.abs(float(word) - want) <= tolerance * want;
    rows.push({ shader, what, word: word.toString(16), want: want === "NaN" ? "a NaN" : want, ok });
  };
  const largest = (words) => words.reduce((most, word) => Math.max(most, Math.abs(float(word))), 0);
  // QUANTIZE: a group each: finite ones (random; zeros and negative zeros; a denormal among small values; the largest
  // finite value; 1e30 among 1e-30), then +inf, -inf, a NaN, a signalling NaN, a negative NaN, only -inf, an infinity and a NaN
  const cases = [["a finite group", spread(3)], ["zeros and negative zeros", Array.from({ length: GROUP }, (_, i) => (i % 2 ? 0x80000000 : 0))],
    ["a denormal among small values", at(5, 3, 0.25)], ["the largest finite value", at(LARGEST, 31, 0.5)], ["1e30 among 1e-30", at(bits(1e30), 12, 1e-30)],
    ["+inf", at(INF, 5)], ["-inf", at(NEGATIVE_INF, 31)], ["a NaN", at(NAN, 0)], ["a signalling NaN", at(SIGNALLING, 17)], ["a negative NaN", at(NEGATIVE_NAN, 9)],
    ["only -inf", new Array(GROUP).fill(NEGATIVE_INF)], ["an infinity and a NaN", Array.from({ length: GROUP }, (_, i) => (i === 2 ? INF : i === 20 ? NAN : bits(1)))]];
  const words = cases.flatMap(([, group]) => group), tokens = (count) => upload(new Uint32Array([count, 0, 0, 0]), UNIFORM);
  const quantizedScales = await scales(make(wgsl.QUANTIZE), [upload(new Uint32Array(words), STORAGE), output(words.length), output(cases.length * 4),
    upload(new Uint32Array([words.length, words.length, 0, 0]), UNIFORM), tokens(1)], 2, Math.ceil(cases.length / 64), cases.length);
  cases.forEach(([what, group], g) => say("QUANTIZE", what, quantizedScales[g], group.some((w) => ((w >>> 23) & 0xff) === 0xff) ? "NaN" : Math.fround(largest(group) / 127), 1e-5));
  // NORM_QUANTIZE: rows of 4 groups, the weight 1 and eps 1 where it is not the case's own. Three tokens: finite; an infinity
  // at 40 (group 1: its norm's scale is 0, and 0 x inf a NaN); a NaN at 70 (group 2, and the norm's scale a NaN). Then one
  // token whose weights hold an infinity (40, over x = 1.5) and a NaN (70)
  const size = 4 * GROUP, row = spread(2, size), ones = new Array(size).fill(bits(1));
  const norm = new ArrayBuffer(16);
  new Uint32Array(norm).set([size, 0, 0, 0]);
  new Float32Array(norm)[2] = 1;
  const withWord = (list, index, word) => list.map((w, i) => (i === index ? word : w));
  const expected = (x, weight) => {
    const values = x.map(float);
    const s = 1 / Math.sqrt(values.reduce((sum, v) => sum + v * v, 0) / size + 1);
    return Array.from({ length: size / GROUP }, (_, g) => Math.fround(Array.from({ length: GROUP }, (_, i) => Math.abs(float(weight[g * GROUP + i]) * s * values[g * GROUP + i])).reduce((m, v) => Math.max(m, v), 0) / 127));
  };
  const normed = make(wgsl.NORM_QUANTIZE);
  const normalize = async (what, xRows, weight, groupsOf) => {
    const got = await scales(normed, [upload(new Uint32Array(xRows.flat()), STORAGE), upload(new Uint32Array(weight), STORAGE), output(xRows.length * size),
      output(xRows.length * 4 * 4), upload(norm, UNIFORM), tokens(xRows.length)], 3, xRows.length, xRows.length * 4);
    xRows.forEach((x, t) => groupsOf(t, expected(x.map((w) => (isNaNWord(w) || (w & 0x7fffffff) === INF ? bits(0) : w)), weight)).forEach(([g, want, tolerance]) => say("NORM_QUANTIZE", what[t] + ", group " + g, got[t * 4 + g], want, tolerance)));
  };
  await normalize(["finite", "an infinity at 40", "a NaN at 70"], [row, withWord(row, 40, INF), withWord(row, 70, NAN)], ones,
    (t, finite) => (t === 0 ? finite.map((want, g) => [g, want, 1e-4]) : t === 1 ? [[1, "NaN"]] : [[2, "NaN"]]));
  await normalize(["weights with an infinity at 40 and a NaN at 70"], [withWord(row, 40, bits(1.5))], withWord(withWord(ones, 40, INF), 70, NAN),
    (t, finite) => [[0, finite[0], 1e-4], [1, "NaN"], [2, "NaN"], [3, finite[3], 1e-4]]);
  device.destroy();
  return { rows };
};
// T645: what the harness is at, as it goes (tests/gpu-check/engines.ts streams these lines to the tool's stderr and keeps
// the last, which names the model and the run where a run of the tool that stops at its limit stopped): a model as it
// begins and ends, and every run of the harness's own run() with its seconds. Posted as a line (Dawn's worker thread
// posts its console so; the page logs it from its own thread, whose console Playwright surely hears)
const PROGRESS = "gpu-check progress: ";
const progress = (text) => postMessage({ line: PROGRESS + text });
