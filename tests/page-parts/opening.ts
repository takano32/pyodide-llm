// page-parts/opening.ts (T742): split from tests/page-parts-check.ts.
import { assert, execFileSync, MODELS, asksBefore, fresh, first, second, third, addCase } from "./shared.ts";

export async function run_opening() {
// ---- src/page/opening.ts: a process for each visit (address.ts and remembered.ts read the address and the storage as
// they load, and a module is made once)
{
  const large = MODELS.find(asksBefore);
  assert.ok(large && MODELS.length > 2, "the list has a model fetched from Hugging Face anew (past UNASKED_BYTES)");
  const opens = (search: string, stored: string | null) => {
    const script = `
      globalThis.location = { search: ${JSON.stringify(search)} };
      const stored = ${JSON.stringify(stored)};
      if (stored !== null) globalThis.localStorage = { getItem: (name) => (name === "model" ? stored : null) };
      await import(${JSON.stringify(new URL("../../src/page/opening.ts", import.meta.url).href)});
      const { model, loads } = await import(${JSON.stringify(new URL("../../src/page/model.ts", import.meta.url).href)});
      const { recalled } = await import(${JSON.stringify(new URL("../../src/page/remembered.ts", import.meta.url).href)});
      console.log(JSON.stringify({ id: model.id, name: model.name, repo: model.hf?.repo, weights: model.hf?.repo ? model.hf.weights : undefined, note: model.hf?.repo ? model.note : undefined, loads, recalled: recalled?.id ?? null }));`;
    addCase(1);
    return JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8" }));
  };
  const kept = (id: string, was = false) => JSON.stringify({ id, kept: was });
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
  assert.equal(opens("", kept(large!.id, false)).id, first.id, "a large model that was not kept is not started unasked");
  assert.equal(opens("", kept(large!.id, true)).id, large!.id, "one that was kept is (index.astro then looks whether it still is)");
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
    const { keptAs, gpuKey } = await import(${JSON.stringify(new URL("../../src/page/remembered.ts", import.meta.url).href)});
    const hf = (weights) => ({ id: "local", name: "owner/name", hf: { repo: "owner/name", revision: "main", weights } });
    console.log(JSON.stringify([keptAs({ id: "tiny-lm" }), keptAs(hf("model.safetensors")), keptAs(hf("m-Q8_0.gguf")), keptAs(hf("m-Q4_K_M.gguf")),
      keptAs({ id: "local", name: "a folder" }), gpuKey(hf("m-Q8_0.gguf"))]));`], { encoding: "utf8" }));
  assert.deepEqual(keys, ["tiny-lm", "hf:owner/name@main", "hf:owner/name@main/m-Q8_0.gguf", "hf:owner/name@main/m-Q4_K_M.gguf", "file:a folder", "gpu:hf:owner/name@main/m-Q8_0.gguf"],
    "the GGUF files of one repository, and the models of ?hf=, are kept apart");
  addCase(1);
}
{
  // T643.3: remembered.ts's recall() and keep() are the page's only reads and writes of its storage, and the only two
  // that catch: a storage that is not there, one that throws as it is read or written, a text that is no JSON. What the
  // page keeps of a model stays under the names it had (a visitor's threads and GPU's forms are still read), and what
  // each thing stands in with where nothing is kept
  const remembered = new URL("../../src/page/remembered.ts", import.meta.url).href;
  const run = (script: string) => (addCase(1), JSON.parse(execFileSync(process.execPath, ["--input-type=module", "-e", `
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
    const cpu = { GBps: 9 };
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
    const { threadsKey } = await import(${JSON.stringify(new URL("../../src/bench.ts", import.meta.url).href)});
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
    "gpu:tiny-lm": JSON.stringify({ key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k2", cpu: { GBps: 9 } } }),
    "benchmark:cpu": JSON.stringify({ GBps: 9 }), model: JSON.stringify({ id: "tiny-lm", kept: true }),
  }, "the names and texts the page keeps (a model of ?hf= by its repository; the GPU's forms keep the verdict of the GPU alone, and it theirs)");
  assert.ok(things.threadsKey, "the threads' name is bench.ts's, which /benchmark/ reads (T190)");
  assert.deepEqual(usage, { prompt: 10 * 0.8 + 1, written: 20 * 0.8 + 2 }, "the usage is added up, the older decayed (bench.ts's USAGE_DECAY)");
  assert.deepEqual(things.chose, { key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k0", cpu: { GBps: 9 } } },
    "what the GPU chose keeps the verdict of the GPU alone kept before it (and no more of the report than the forms)");
  assert.deepEqual(things.threads, [4, 2, 3], "the threads read back by the name the next visit asks with");
  assert.deepEqual(things.after, { remembered: { key: "k1", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k2", cpu: { GBps: 9 } } },
    cpu: { GBps: 9 }, usage }, "what the worker is told of the GPU");
  assert.equal(things.local, false, "a model of no id of the list is not remembered (the name is taken away)");
  assert.deepEqual(things.otherwise, [{ cpu: { GBps: 9 } }, 0], "something else under the names: as nothing kept (and the CPU's speed beside them is still read)");
  assert.deepEqual([JSON.parse(things.over[0]), JSON.parse(things.over[1])], [{ key: "k3", matrices: "M", attention: "A", tokens: "T" }, { prompt: 1, written: 1 }],
    "and written over by what is kept now");
  assert.deepEqual(things.older, { key: "k4", matrices: "M", attention: "A", tokens: "T" }, "T296: what was kept before a token's attention: read as it stands (the worker chooses that attention again)");
  assert.deepEqual(things.olderAlone, { key: "k4", matrices: "M", attention: "A", tokens: "T", alone: { key: "k5", cpu: { GBps: 9 } } }, "T296: and its other forms stay under the verdict of the GPU alone");
  assert.deepEqual(things.olderThen, { key: "k4", matrices: "M", attention: "A", tokens: "T", tokenAttention: "V", alone: { key: "k5", cpu: { GBps: 9 } } },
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
  // T3169: Meta Muse Glimmer 1.5 (to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>... and direct to=user<|message|>)
  assert.deepEqual(thoughtOf(" to=self<|message|>We need to interpret", false),
    { thought: "We need to interpret", closed: false, answer: "" }, "Muse Glimmer 1.5 thought while streaming");
  assert.deepEqual(thoughtOf(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>秋の夜長は、読書を楽しみます。", false),
    { thought: "plan", closed: true, answer: "秋の夜長は、読書を楽しみます。" }, "Muse Glimmer 1.5 closed thought and user answer");
  assert.deepEqual(thoughtOf(" to=self<|message|>plan<|eom|><|start|>assistant to=", false),
    { thought: "plan", closed: true, answer: "" }, "Muse Glimmer 1.5 suppresses partial transition header while streaming");
  assert.deepEqual(thoughtOf(" to=user<|message|>直接の回答です。", false),
    { thought: null, closed: false, answer: "直接の回答です。" }, "Muse Glimmer 1.5 strips direct to=user<|message|> prefix");
  assert.deepEqual(thoughtOf(" to=self<|mess", false),
    { thought: null, closed: false, answer: "" }, "Muse Glimmer 1.5 suppresses partial opening prefix while streaming");
  assert.deepEqual([thoughtLine(false), thoughtLine(true)], ["Thinking…", "Thought"], "while it goes on, and once it closed");
  assert.deepEqual([thoughtLine(true, { thought: 412, thought_cut: false }), thoughtLine(true, { thought: 1, thought_cut: false }),
    thoughtLine(true, { thought: 3000, thought_cut: true }), thoughtLine(false, { thought: 80, thought_cut: false }), thoughtLine(true, { thought: null, thought_cut: false })],
  ["Thought for 412 tokens", "Thought for 1 token", "Thought for 3000 tokens, up to its limit", "Thought for 80 tokens, not finished", "Thought"], "at the answer's end, by the engine's count");
  // T614: the engine's None reaches the page as undefined (a thought the page folds and the engine did not follow)
  assert.deepEqual([thoughtLine(true, { thought: undefined, thought_cut: false }), thoughtLine(false, { thought: undefined, thought_cut: false })],
    ["Thought", "Thinking…"], "no count of the engine's: no number said");
  addCase(1);
}
console.log(`page-parts-check: thought.ts by itself: a thought, its end and its line`);


}
