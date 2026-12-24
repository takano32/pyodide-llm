// page-parts/folder.ts (T742): split from tests/page-parts-check.ts.
import { assert, fileURLToPath, DEFAULT_MODEL, MODELS, fresh, addCase, getCases } from "./shared.ts";

export async function run_folder() {
// ---- T411: folder.ts by itself: the models the page makes of the files of the visitor's disk (Node has File)
{
  const { isLocalConverted, openHuggingFace, openLegacy } = await fresh("page/folder.ts");
  const file = (name: string, size = 0, text?: any) => new File([text ?? new Uint8Array(size)], name);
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
  const questions: string[] = [];
  assert.equal(await openLegacy([large, file("t.bin", 10)], (question: string) => { questions.push(question); return false; }), undefined, "declined: no model");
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
  addCase(9);
}
{
  // T468.1: heard.ts, what the page reads of a report first: a late report of a cancelled load is passed over, and
  // only the reports that end a piece of the worker's work give the page its buttons back. Every kind of report the
  // contract has (contracts/messages.ts's FromWorker) is asked, so a kind added there is asked too
  const { ofThisLoad, endsWork } = await fresh("page/heard.ts");
  const { contract } = await import("../contracts/contracts.ts");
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
  const { literalKeys, treeOf, walk } = await import("../contracts/contracts.ts");
  const receiverFile = fileURLToPath(new URL("../../src/page/receiver.ts", import.meta.url));
  const receiver = (await import("node:fs")).readFileSync(receiverFile, "utf8");
  const handler = receiver.slice(receiver.indexOf("worker.onmessage = ({ data }) => {"));
  assert.ok(/^worker\.onmessage = \(\{ data \}\) => \{\n(\s*\/\/[^\n]*\n)*\s*if \(!ofThisLoad\(data, loads\)\) \{\n\s*return;\n\s*\}\n\s*if \(hear\(data\.type, data\) === "away"\) return;\n/.test(handler),
    "receiver.ts passes over another load's report before anything else, then does what the row of its type says");
  assert.ok(/\n  if \(endsWork\(data\)\) \{\n/.test(handler), "receiver.ts gives the page back its buttons where a report ends a piece of work");
  // T643.2: the rows of the table are the kinds of the contract, one each (tsc holds the same through the table's type;
  // this holds it where the table's type were cast away)
  let rows: { keys: Set<unknown>; unknown: number } | undefined;
  walk(treeOf(receiverFile, (file: string) => file).program, (node: any) => {
    if (node.type === "VariableDeclarator" && node.id.name === "HEARD") rows = literalKeys(node.init);
  });
  assert.deepEqual([[...rows!.keys].sort(), rows!.unknown], [kinds, 0], "receiver.ts's HEARD has a row for every kind of report, and no other");
  // T643.26: the error row's branch that takes the service worker away (only where Pyodide did not load under it:
  // no e2e steps there) tries again only once its mark is written (T643.3), and says "away": a page that reloads
  // must not go on to the error's bubble nor to endsWork (the row's type, void | "away", lets a missing return by)
  const error = receiver.slice(receiver.indexOf("function heardError("), receiver.indexOf("\n}\n", receiver.indexOf("function heardError(")));
  assert.ok(/\n  const fallback = data\.pyodide && self\.crossOriginIsolated && !recall\("coi-fallback", [^\n]*\) && keep\("coi-fallback", "1", SESSION\);\n  if \(fallback\) \{\n/.test(error),
    "receiver.ts's error row takes the service worker away only once, where its mark could be written");
  const branch = error.slice(error.indexOf("  if (fallback) {\n"));
  assert.ok(/\n    return "away";\n  \}\n/.test(branch.slice(0, branch.indexOf("\n  }\n") + 5)) && branch.indexOf("message(") > branch.indexOf('return "away";'),
    "receiver.ts's error row says \"away\" where it takes the service worker away, before the error's bubble");
  addCase(5);
}
{
  const { checkFromWorkerContracts } = await import("../contracts/page-parts-contracts.ts");
  addCase(await checkFromWorkerContracts());
}
{
  // T468.2: lines.ts, the status line's words: a ready model's, and a load's as it fetches and converts
  const { readyStatus, progressLine } = await fresh("page/lines.ts");
  const { SLOWER } = await fresh("runtime/updated.ts");
  const ready = { name: "Tiny", backend: "SIMD kernels, int8, relaxed SIMD", threads: 1, pyodide: "314.0.7", gpuTest: false, outdated: false };
  assert.equal(readyStatus(ready), "Tiny · SIMD kernels, int8, relaxed SIMD · Pyodide 314.0.7", "one thread, no GPU, a page of this build");
  assert.equal(readyStatus({ ...ready, pyodide: undefined }), "Tiny · SIMD kernels, int8, relaxed SIMD · Native WASM", "T872.2.2: native boot omits Pyodide version");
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
  addCase(8);
}
{
  // T643.4: lines.ts, the load's breakdown, the GPU's line in it, and the line under an answer (which tests/browser/e2e.ts reads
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
  assert.equal(loadLines({ ...ready, pyodide: undefined, fromCache: true, seconds: { pyodide: 0, download: 0.4, construct: 0.1 } }, { hf: {} })[0], "Native WASM · from the cache of this browser 0.40 s", "T872.2.2: native boot load line");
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
  // (tests/browser/e2e.ts's expressions: "tok/s" in the summary, the breakdown's lines of the prompt and of the tokens written)
  for (const { summary, breakdown } of [greedy, sampled]) {
    assert.ok(/tok\/s/.test(summary), summary);
    assert.equal(breakdown.filter((t: string) => /^prompt \d/.test(t)).length, 1, "one line of the prompt");
    assert.equal(breakdown.filter((t: string) => /^generated \d/.test(t)).length, 1, "one line of the tokens written");
  }
  addCase(13);
}
{
  // T669: translating.ts, what a model that translates with PLaMo 3 Translate's request is asked, and lines.ts's words of it
  const { TARGETS, FORMS, formable, translateAsked, withoutLast } = await fresh("page/translating.ts");
  const { partLine, CUT_MARK, translatedSaid, answerMeta } = await fresh("page/lines.ts");
  assert.deepEqual(TARGETS.slice(0, 3), [{ code: "auto", said: "Japanese ⇄ English (automatic)" }, { code: "ja", said: "Japanese — 日本語" }, { code: "en", said: "English" }],
    "the automatic one first, then the card's languages by their English names and their own (one where the two are one)");
  assert.deepEqual([TARGETS.length, TARGETS.at(-1)], [55, { code: "ja-easy", said: "Easy Japanese — やさしい日本語" }], "the 53 and easy Japanese, last");
  assert.equal(new Set(TARGETS.map(({ code }: { code: string }) => code)).size, TARGETS.length, "each code once");
  assert.deepEqual(FORMS.map(({ code }: { code: string }) => code), ["", "polite", "plain"], "no form, polite, plain");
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
  addCase(12);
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
  const target = fs.readFileSync(fileURLToPath(new URL("../../src/page/target.ts", import.meta.url)), "utf8")
    .split("\n").filter((line: string) => !/^\s*(\/\/|\/\*\*|\*)/.test(line)).join("\n");  // (its code: no comment)
  assert.deepEqual([...target.matchAll(/\bkeep\(([^;]*)\);/g)].map(([, said]) => said),
    ['"translate", JSON.stringify(targetAsked())', '"glossary", glossary.value || null'], "target.ts keeps the target, the form and the glossary alone");
  assert.deepEqual([...target.matchAll(/\brecall\("(\w+)"/g)].map(([, name]) => name), ["translate", "glossary"], "and reads back those");
  addCase(9);
}
console.log(`page-parts-check: folder.ts by itself: the models of a folder, of llama2.c's form and of Hugging Face's`);
{
  // T643.7: fields.ts, the generation settings' tables: what a link sets of them (each setting the worker is sent:
  // tsc holds LIMITS to Sampled's keys), and the sheet's fields, which index.html's markup must have
  const { LIMITS, linkSettings, FIELDS, changedFrom, defaults } = await fresh("page/fields.ts");
  const link = (search: string) => linkSettings(new URLSearchParams(search));
  // (the second copy of the URL's names, as links that are out in the world say them)
  assert.deepEqual(
    Object.keys(LIMITS),
    [
      "temperature", "topp", "steps", "repetition_penalty", "seed", "top_k", "min_p", "presence_penalty", "thinking",
      "frequency_penalty", "mirostat_mode", "mirostat_tau", "mirostat_eta", "xtc_probability", "xtc_threshold",
    ],
    "the names a link may set",
  );
  assert.deepEqual(
    link("frequency_penalty=0.5&mirostat_mode=2&mirostat_tau=4.5&mirostat_eta=0.2&xtc_probability=0.5&xtc_threshold=0.1&stop=END,%23%23%23"),
    { frequency_penalty: 0.5, mirostat_mode: 2, mirostat_tau: 4.5, mirostat_eta: 0.2, xtc_probability: 0.5, xtc_threshold: 0.1, stop: ["END", "###"] },
    "T959: extended sampler URL parameters and stop strings",
  );
  assert.deepEqual(link("frequency_penalty=-0.1&mirostat_mode=1&xtc_threshold=0.9"), {}, "T959: out-of-range extended parameters are ignored");
  assert.deepEqual(link("temperature=0.7&seed=1234&steps=128"), { temperature: 0.7, steps: 128, seed: 1234 }, "T43's link");
  assert.deepEqual(link("temperature=0.25&seed=1233.5&steps=127.6"), { temperature: 0.25, steps: 128, seed: 1234 }, "steps and the seed are whole numbers, the temperature is not");
  assert.deepEqual(link("topp=0.05&repetition_penalty=2&top_k=20.4&min_p=0.05&presence_penalty=1.5&thinking=511.6"),
    { topp: 0.05, repetition_penalty: 2, top_k: 20, min_p: 0.05, presence_penalty: 1.5, thinking: 512 }, "the ends of a range are in it; whole ones are rounded");
  assert.deepEqual(link("temperature=1.51&topp=0.04&seed=-1&steps=x&min_p=&repetition_penalty=Infinity&seed=4294967296"), { min_p: 0 },
    "outside a range, not a number, or infinite: left out (an empty value is 0, as Number reads it)");
  assert.deepEqual(link("kernel=off&model=tiny-lm"), {}, "no setting, nothing set");
  const usual = defaults({ generation: { steps: 0, temperature: 0.7 } });
  assert.deepEqual(usual, { topp: 0.9, repetition_penalty: 1.0, frequency_penalty: 0, mirostat_tau: 5, steps: 0, temperature: 0.7 }, "a model's own settings: its card's over the page's");
  assert.deepEqual([changedFrom({ ...usual, steps: 4096 }, usual, 4096), changedFrom({ ...usual, steps: 5000 }, usual, 4096), changedFrom(usual, usual, 4096)],
    [false, false, false], "all of the context, as 0 or as its length, is the same setting");
  assert.deepEqual([changedFrom({ ...usual, steps: 128 }, usual, 4096), changedFrom({ ...usual, seed: 1 }, usual, 4096), changedFrom({ ...usual, temperature: 0 }, usual, 4096)],
    [true, true, true], "anything else that differs");
  const said = Object.fromEntries(FIELDS.map(({ id, said }: { id: string; said: (v: number) => string }) => [id, [said(0), said(0.7)]]));
  assert.deepEqual(said, { temperature: ["greedy", "0.70"], steps: ["0", "0.7"], topp: ["0.00", "0.70"], penalty: ["0.00", "0.70"], "frequency-penalty": ["0.00", "0.70"], "mirostat-tau": ["0.0", "0.7"] }, "the words of each field's output");
  const steps = FIELDS.find((each: { id: string }) => each.id === "steps");
  assert.deepEqual([steps.shown(0, 4096), steps.shown(128, 4096), steps.shown(9000, 4096), steps.taken(4096, 4096), steps.taken(128, 4096)], [4096, 128, 4096, 0, 128],
    "steps: shown within the context, and the context's length is 0 again");
  const markup = (await import("node:fs")).readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
  for (const { id } of FIELDS) {
    assert.ok(markup.includes(`<input id="${id}" type="range"`) && markup.includes(`<output id="${id}-value">`), `index.html has the field ${id} and its output`);
  }
  addCase(10);
}
console.log(`page-parts-check: fields.ts by itself: the settings a link sets, and the sheet's fields`);
{
  // T643.9: parameters.ts, the names of the model page's address in one table, and the address the page writes for the
  // model it has. (The second copy of the names, as bookmarks, links and the README hold them: none is renamed.)
  const { NAMES, MODEL_NAMES, addressWith, addressOf } = await fresh("page/parameters.ts");
  assert.deepEqual(NAMES, {
    model: "model", hf: "model", revision: "model", file: "model", checkpoint: "model", tokenizer: "model", template: "model", prompt: "model",
    without: "engine", kernel: "engine", bits: "engine", activations: "engine", cpuFfnLayers: "engine", specType: "engine", specNgramMatch: "engine", specNgramMin: "engine", specNgramMax: "engine", reasoning: "engine", reasoning_effort: "engine", threads: "engine", context: "engine", apiBase: "engine", apiModel: "engine", bench: "visit", coi: "visit", offline: "visit", gpuTest: "visit",
    target: "translation", form: "translation",
  }, "the names of the model page's address, and what each is for");
  assert.deepEqual(MODEL_NAMES, ["model", "hf", "revision", "file", "checkpoint", "tokenizer", "template", "prompt"], "the names that name a model");
  const page = "https://takano32.github.io/pyodide-llm/";
  const at = (search: string) => `${page}${search}`;
  const everything = "?model=x&hf=o/n&revision=r&file=f.gguf&checkpoint=https%3A%2F%2Fa%2Fm.bin&tokenizer=https%3A%2F%2Fa%2Ft.bin&template=t&prompt=p&kernel=off&seed=7&gpuTest=on&context=8192";
  const listed = { id: "tiny-lm", name: "Tiny", prompt: "Once" };
  assert.equal(addressOf(listed, at(everything)), at("?kernel=off&seed=7&gpuTest=on&context=8192&model=tiny-lm"),
    "a model of the list: every name of a model goes, the rest stay as they were, and ?model= names it");
  const hf = (weights: string, revision = "main") => ({ id: "local", name: "o/n", prompt: "", hf: { repo: "o/n", revision, weights, config: "config.json" } });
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
  const folderOfPage = fileURLToPath(new URL("../../src/page/", import.meta.url));
  for (const file of fs.readdirSync(folderOfPage, { withFileTypes: true }).filter((e) => e.isFile()).map((e) => e.name).sort()) {
    if (file === "address.ts" || file === "parameters.ts" || file === "hf-mirror.ts" || file === "lora.ts" || file === "presets.ts" || file === "prewarm.ts" || file === "support-report.ts") continue;
    const text = fs.readFileSync(folderOfPage + file, "utf8");
    assert.ok(!/searchParams|URLSearchParams|location\.search/.test(text.replace(/search: location\.search/g, "")),
      `${file} reads or writes the page's address by itself: through address.ts's parameters and parameters.ts's functions`);
  }
  addCase(9);
}
console.log(`page-parts-check: parameters.ts by itself: the names of the address, and the address of the model the page has`);
{
  // T643.10: choosing.ts, what choosing a model decides apart from the select and the sheet (choose.ts draws it)
  const { OTHER, shownForOther, chosenOf, chosenOfAsync, askedFirst, sheetSays, keptOf } = await fresh("page/choosing.ts");
  const { UNASKED_BYTES } = await import("../../src/models.ts");
  assert.equal(OTHER, "hf-other", "the select's entry that opens the sheet (index.html's option)");
  const listText = (await import("node:fs")).readFileSync(fileURLToPath(new URL("../../src/page/list.ts", import.meta.url)), "utf8");
  assert.ok(/new Option\([^;]*, OTHER\)/.test(listText) && !listText.includes(`"${OTHER}"`), "list.ts writes the entry that opens the sheet by OTHER");
  const listed = MODELS.find(({ id }) => id !== DEFAULT_MODEL.id)!, mine = { id: "local", name: "mine", note: "x", prompt: "" };
  assert.equal(shownForOther(listed, false), listed.id, "the sheet opens over the model the page has");
  assert.equal(shownForOther(mine, true), "local", "and over the disk's model while its entry is there");
  assert.equal(shownForOther(mine, false), DEFAULT_MODEL.id, "and over the default where the disk's entry is gone");
  assert.equal(chosenOf(listed.id, mine).id, listed.id, "an entry of the list names that model");
  assert.deepEqual(await chosenOfAsync(listed.id, mine), listed, "chosenOfAsync hydrates the full catalog entry");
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
  const { keptName, CONVERTER } = await import("../../src/runtime/kept.ts");
  const [one, other] = MODELS.filter(({ hf, shares }) => hf && !shares);
  const as = (entry: any, dtype: string) => ({ ...entry, conversion: { ...entry.conversion, dtype } });
  const stored = (entry: any, converter = CONVERTER) => ({ name: keptName(as(entry, "int8")), where: "opfs", manifest: { id: entry.id, converter } });
  assert.deepEqual([...keptOf([stored(one)], [as(one, "int8"), as(other, "int8")])], [one.id], "an entry kept as it would be loaded is in the set, one not kept is not");
  assert.deepEqual([...keptOf([stored(one)], [as(one, "int6")])], [], "nor one kept under other bits than it would be loaded with");
  assert.deepEqual([...keptOf([stored(one, (CONVERTER - 1) as any)], [as(one, "int8")])], [], "nor one an older converter kept");
  assert.deepEqual([...keptOf([], [as(one, "int8")])], [], "nothing kept, nothing in the set");
  const chooseText = (await import("node:fs")).readFileSync(fileURLToPath(new URL("../../src/page/choose.ts", import.meta.url)), "utf8");
  assert.ok(!chooseText.includes("kept in this browser") && /keptEntries\.has\(select\.value\)/.test(chooseText),
    "choose.ts reads list.ts's set of what was kept, not the words the select shows");
  // (T525: choose.ts reads elements as it is imported: what it hands is read as text, list.ts's answer of opfsOpens())
  assert.ok(/askedFirst\([^;]*, keepsHere(?:,|\))/.test(chooseText) && /keepsHere = opens/.test(listText),
    "choose.ts hands askedFirst() whether this visit can keep a conversion, as list.ts heard it of opfsOpens()");
  addCase(27);
}
console.log(`page-parts-check: choosing.ts by itself: the sheet's entry, the model an entry names, what is asked first, what was kept, the sheet's fields`);
{
  // T372: a <summary> holds words only. A button (or a link, a field) in it opens its details too when pressed, and
  // Chrome's Issues say "Interactive element inside of a <summary> element": the seed's button under an answer stands
  // beside the line's summary. By the text, as the page's drawing runs in a browser only: a summary the page's parts
  // make gets its words by textContent and nothing appended, and the markup's summaries hold no interactive tag
  const fs = await import("node:fs");
  const folderOfPage = fileURLToPath(new URL("../../src/page/", import.meta.url));
  let summaries = 0;
  for (const file of fs.readdirSync(folderOfPage, { withFileTypes: true }).filter((e) => e.isFile()).map((e) => e.name).sort()) {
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
  const markup = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
  for (const [inside] of markup.matchAll(/<summary\b[^>]*>[\s\S]*?<\/summary>/g)) {
    assert.ok(!/<(button|a|input|select|textarea|details|label)\b/.test(inside), `index.html: a summary holds an interactive element: ${inside}`);
  }
  addCase(2);
}
console.log(`page-parts-check: a summary holds words only (T372)`);
console.log(`page-parts-check: opening.ts: the URL's model, the one remembered, the default\npage-parts-check: ok (${getCases()} cases)`);

}
