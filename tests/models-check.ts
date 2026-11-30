// src/models.ts: every model says where it comes from and under which license (T87). Node alone.
//
//   node tests/models-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { DEFAULT_MODEL, FORMER_IDS, GROUPS, LICENSES, entryOf, LICENSE_TEXTS, MODELS, NOTICES, PAGE_MEMORY, SIX_OF_EIGHT, UNASKED_BYTES, asksBefore, filled, memoryFailure, writesJapanese, memoryWarning, modelBytes, sourceOf, sources, weightsFor } from "../src/models.ts";
import { BINARY_OF_EIGHT } from "../src/models/memory.ts";
import { PYTHON_OVERRIDES } from "../src/runtime/built/facts/overrides.ts";
import { contextOf, keptNames } from "../src/runtime/kept.ts";
import { PLAIN_ROPE, QWEN3_FROM_IM_START, QWEN3_OWN_BOS, qwen35 } from "../src/models/formats.ts";
import { BUILT } from "../src/models/built.ts";
import { HF_JAPANESE } from "../src/models/hf-japanese.ts";
import { HF_JAPANESE_LARGE } from "../src/models/hf-japanese-large.ts";
import { HF_CLASSICS } from "../src/models/hf-classics.ts";
import { HF_FAMILIES } from "../src/models/hf-families.ts";

for (const entry of MODELS) {
  const repo = sourceOf(entry);
  assert.ok(repo, `${entry.id} has neither hf.repo nor source`);
  assert.ok(LICENSES[repo], `${entry.id}: no license for ${repo} in LICENSES`);
}
for (const entry of MODELS.filter((entry) => entry.original)) {
  assert.ok(LICENSES[entry.original], `${entry.id}: no license for its original ${entry.original}`);
}
for (const entry of MODELS.filter((entry) => entry.hf?.vocabulary)) {
  // T136: the repository its vocabulary and config.json come from is a source too
  assert.ok(LICENSES[entry.hf.vocabulary.repo], `${entry.id}: no license for ${entry.hf.vocabulary.repo} in LICENSES`);
}
// T684: what an entry sets over its vocabulary's config.json is keys of Python's table (convert/conduct.py's
// OVERRIDES, written out as PYTHON_OVERRIDES: the type is made of it, and this holds the values to their kinds as
// Python does, which tsc does not: a count is a whole number above 0, a number one above 0, tokens an id or ids)
const OVERRIDDEN: Record<string, (value: unknown) => boolean> = {
  count: (value) => Number.isInteger(value) && (value as number) > 0,
  number: (value) => typeof value === "number" && Number.isFinite(value) && value > 0,
  tokens: (value) => {
    const ids: unknown[] = Array.isArray(value) ? value : [value];
    return ids.length > 0 && ids.every((id) => Number.isInteger(id) && (id as number) >= 0);
  },
};
assert.deepEqual(Object.keys(OVERRIDDEN).sort(), [...new Set(Object.values(PYTHON_OVERRIDES))].sort(), "a kind of OVERRIDES that this check does not know");
function overridesWrong(id: string, overrides: object) {
  for (const [key, value] of Object.entries(overrides)) {
    if (!Object.hasOwn(PYTHON_OVERRIDES, key)) return `${id}: it sets ${key} over its vocabulary's config.json, which convert/conduct.py's OVERRIDES has not`;
    const kind = PYTHON_OVERRIDES[key as keyof typeof PYTHON_OVERRIDES];
    if (!OVERRIDDEN[kind](value)) return `${id}: it sets ${key} over its vocabulary's config.json to ${JSON.stringify(value)}, which is not a ${kind}`;
  }
  return undefined;
}
for (const entry of MODELS.filter((entry) => entry.hf?.vocabulary?.overrides)) {
  assert.equal(overridesWrong(entry.id, entry.hf.vocabulary.overrides!), undefined);
  assert.ok(Object.keys(entry.hf.vocabulary.overrides!).length, `${entry.id}: overrides that set nothing (leave the key out)`);
}
// (and the check says what it should: a key Python has not, a value not of its kind, and each kind's own)
assert.match(overridesWrong("x", { rope_theta: 1 }) ?? "", /rope_theta .* OVERRIDES has not/);
assert.match(overridesWrong("x", { max_position_embeddings: 4096.5 }) ?? "", /not a count/);
assert.match(overridesWrong("x", { eos_token_id: [] }) ?? "", /not a tokens/);
assert.match(overridesWrong("x", { eos_token_id: [2, -1] }) ?? "", /not a tokens/);
assert.match(overridesWrong("x", { rope_scaling_factor: 0 }) ?? "", /not a number/);
assert.equal(overridesWrong("x", { max_position_embeddings: 4096, rope_scaling_factor: 1, eos_token_id: 2 }), undefined);
assert.equal(overridesWrong("x", { eos_token_id: [1, 2] }), undefined);
// T684 review: a kept name is the name of a directory of the origin private file system (and a part of a Cache API key),
// and what an entry sets over its vocabulary's config.json is in it as the keys are spelt ({eos_token_id=2,...}: about 80
// characters of what percent-encoding makes of it): T657's 8B base would be about 250. Whether any browser maps such a
// name to a file name of its disk is unmeasured; 255 is the NAME_MAX of the common file systems, and the longest name
// of the list had 228 before an entry set anything. A name past it is a thing to measure in a Safari and a Chrome, and
// to shorten (the keys of the overrides by a hash, say) before it is kept, not after a 9 GB conversion is lost
for (const entry of MODELS.filter((entry) => entry.hf)) {
  for (const name of keptNames(entry)) assert.ok(name.length <= 255, `${entry.id}: its kept name is ${name.length} characters (${name}): see T684's review`);
}
// every Hugging Face entry pins what it fetches by a full commit hash (AGENTS.md: so that nothing changes under the
// page), the repository its vocabulary comes from as well. The review of T235 found all 54 entries so, with no check
// that said it must be: a branch name left in an entry would pass every test and let its files change
for (const entry of MODELS.filter((entry) => entry.hf)) {
  for (const { revision } of [entry.hf, entry.hf.vocabulary].filter(Boolean)) {
    assert.match(revision, /^[0-9a-f]{40}$/, `${entry.id}: a revision is a full commit hash, not ${revision}`);
  }
}
// T653: and an entry of a checkpoint fetched at its address names it at a revision of huggingface.co, read with a
// tokenizer.bin of this site's models/ (a name, which the Makefile serves)
{
  const linked = MODELS.filter((entry) => entry.url);
  assert.deepEqual(linked.map(({ id }) => id), ["stories42M-f32"]);
  for (const entry of linked) {
    assert.match(entry.url.checkpoint, new RegExp(`^https://huggingface\\.co/${entry.source}/resolve/[0-9a-f]{40}/[^/]+$`), `${entry.id}: its checkpoint at a full commit hash of its source`);
    assert.ok(/^TOKENIZERS = .*\b/m.exec(fs.readFileSync(new URL("../Makefile", import.meta.url), "utf8"))?.[0].split(/\s+/).includes(entry.url.tokenizer), `${entry.id}: ${entry.url.tokenizer} is a tokenizer of this site`);
  }
}
// T650.1: a translation's model and shortlist are the files scripts/fetch_translations.py fetches, at the lengths its table MODELS
// says they unpack to (the worker downloads by bytes: a wrong one stops the load); every translation has its shortlist
{
  const table = fs.readFileSync(new URL("../scripts/fetch_translations.py", import.meta.url), "utf8");
  const sizes = new Map();
  let folder;
  for (const line of table.split("\n")) {
    folder = /^    "([^"]+)": \[$/.exec(line)?.[1] ?? folder;
    const file = /^        \("([^"]+)",/.exec(line)?.[1];
    if (file) sizes.set(`${folder}/${file}`, []);
    const numbers = /^         ([\d_]+), "[0-9a-f]{64}"/.exec(line)?.[1];
    if (numbers) [...sizes.values()].at(-1).push(Number(numbers.replaceAll("_", "")));
  }
  const translating = MODELS.filter((entry) => entry.translation);
  assert.equal(translating.length, 3);
  for (const { id, bytes, translation: { folder, model, shortlist } } of translating) {
    assert.ok(shortlist, `${id}: no translation.shortlist (T650.1: every translation uses its shortlist)`);
    assert.equal(bytes, sizes.get(`${folder}/${model}`)?.[1], `${id}: bytes is not the length of ${folder}/${model} in fetch_translations.py`);
    assert.equal(shortlist.bytes, sizes.get(`${folder}/${shortlist.file}`)?.[1], `${id}: shortlist.bytes is not the length of ${folder}/${shortlist.file} in fetch_translations.py`);
  }
}
// T274's review: an entry's generation reaches Llama.generate() as keyword arguments, so a misspelt key (topk for top_k)
// is a TypeError at the first answer, in the browser only, and a value outside what generate() accepts is a ValueError
// there. Only the keys the page and the engine know, in the ranges they take
{
  const ranges = { steps: [0, Infinity], temperature: [0, 1.5], topp: [0.05, 1], repetition_penalty: [1, 2], top_k: [0, Infinity],
    min_p: [0, 1], presence_penalty: [0, 2], thinking: [0, Infinity] };
  for (const entry of MODELS) {
    for (const [key, value] of Object.entries(entry.generation ?? {})) {
      assert.ok(ranges[key], `${entry.id}: generation.${key} is no setting of the page`);
      assert.ok(Number.isFinite(value) && value >= ranges[key][0] && value <= ranges[key][1], `${entry.id}: generation.${key} = ${value} is out of ${ranges[key]}`);
    }
  }
}
// T520: every entry that thinks (Qwen3's and Qwen3.5's thinking forms, DeepSeek-R1's distills, ...) has the budget of a
// thought, and no other entry has one (a second copy of the number, on purpose: src/models/sampling.ts's THOUGHT_BUDGET)
{
  // entries with one form only, whose template the converter reads from the original and ends with "<think>\n" (T604)
  // (T614: or whose model opens its thought itself after the format the converter reads: PLaMo 3's marks)
  const readThinking = ["hf-lumi-v2-llm-jp-4-8b", "hf-plamo-3-610m-fin-instruct"];
  // (T592.2: or harmony's analysis channel, which llm-jp-4's thinking form opens)
  const thinking = MODELS.filter((entry) => /\(thinking\)|Thinking|DeepSeek-R1/.test(entry.name) || /(<think>|<\|channel\|>analysis<\|message\|>)\s*$/.test(entry.template ?? "") || readThinking.includes(entry.id));
  assert.ok(thinking.length >= 27, `only ${thinking.length} entries that think were found`);
  for (const entry of MODELS) {
    assert.equal(entry.generation?.thinking, thinking.includes(entry) ? 4096 - 512 : undefined, `${entry.id}: the budget of a thought`);
    assert.equal(Boolean(entry.thinks), thinking.includes(entry), `${entry.id}: thinks, by its name or its format`);
  }
}
// T643.17: the facts the page reads of an entry are its own words (japanese: the list's order; thinks: the budget of a
// thought; converted: what a conversion takes once loaded, in the dtype it keeps), and its note, which says them for a
// visitor, is held to them here: 日本語 where it writes Japanese and only there, "thinks" first where it thinks and
// only there, and "int8 N MB" (or "ternary", "1-bit", of an entry that keeps its weights so) where it says converted
{
  const SIZE = /(int8|ternary|1-bit) ([\d.]+) (MB|GB)/, KEPT = { int8: undefined, ternary: "ternary", "1-bit": "binary" };
  for (const entry of MODELS) {
    assert.equal(typeof entry.japanese, "boolean", `${entry.id}: says whether it writes Japanese`);
    assert.equal(entry.note.includes("日本語"), entry.japanese, `${entry.id}: its note says 日本語 where it writes Japanese, and only there`);
    assert.equal(/^thinks\b/.test(entry.note), Boolean(entry.thinks), `${entry.id}: its note begins "thinks" where it thinks, and only there`);
    const found = SIZE.exec(entry.note);
    assert.equal(found ? Number(`${found[2]}e${found[3] === "GB" ? 9 : 6}`) : undefined, entry.converted, `${entry.id}: its note's size is converted`);
    if (found) assert.equal(entry.weights, KEPT[found[1]], `${entry.id}: its note's ${found[1]} is the dtype it keeps`);
  }
}
// T643.25: what nothing else told. (i) Every entry of Hugging Face says what it fetches (download: the type asks for a
// number, not one past 0), and its note says that ("fetches N MB" or "N GB", at the digits it writes), with "(GGUF)"
// where its file is a GGUF and only there. (ii) An entry's options are the engine's keys the list writes (Options is
// open: a misspelled stop_token would go to Python unread); a key the list starts to write is one more name here
{
  const FETCHES = / fetches ([\d.]+) (MB|GB)( \(GGUF\))?/;
  for (const entry of MODELS.filter((entry) => entry.hf)) {
    assert.ok(Number.isFinite(entry.download) && entry.download! > 0, `${entry.id}: says what it fetches (download)`);
    const found = FETCHES.exec(entry.note);
    assert.ok(found, `${entry.id}: its note says what it fetches`);
    const digits = found[1].split(".")[1]?.length ?? 0, unit = found[2] === "GB" ? 1e9 : 1e6;
    assert.equal(found[1], (entry.download! / unit).toFixed(digits), `${entry.id}: its note's fetches is download (${entry.download})`);
    assert.equal(Boolean(found[3]), entry.hf!.weights.endsWith(".gguf"), `${entry.id}: its note says (GGUF) where it fetches a GGUF, and only there`);
  }
  const KEYS = ["bos", "dtype", "replaced", "rope_scaling", "specials", "stop_tokens", "tokenizer_kind"];
  for (const entry of MODELS) for (const key of Object.keys(entry.options)) assert.ok(KEYS.includes(key), `${entry.id}: options.${key} is not a key the list writes`);
}
// (iv) T523, T535: a name begins with its maker (docs/notes/t535-maker-names-advice-2026-10-15.md's table, a second
// copy: a maker the list adds is one more name here), or with a name that says its maker (rule 3 there). The words are
// the owner's; this says only that one was not left out
{
  const MAKERS = ["ABEJA", "Alibaba", "Andrej Karpathy", "Aratako", "Atemoya", "AXCXEPT", "CyberAgent", "DataPilot", "EleutherAI",
    "Ellis Hoag", "Google", "Hugging Face", "IBM", "LINE", "Lightblue", "Liquid AI", "LocalNovelLLM-project", "Matsuo Lab", "Meta", "Microsoft",
    "Mozilla Firefox", "Nous Research", "OpenAI", "OpenBMB", "PFN", "Prism ML", "SB Intuitions", "Sakana AI", "Science Tokyo",
    "Shanghai AI Lab", "SousiOmine", "Stability AI", "Stockmark", "TokenRhythm", "Underdog", "nitky", "rinna", "umiyuki"];
  const NAMING = ["DeepSeek-R1", "ELYZA-", "EuroLLM", "Llama 3.2 Shisa", "Llama-3-ELYZA-JP", "Mistral", "RakutenAI", "Shisa", "Spark-X", "TinyLlama", "llm-jp-"];
  for (const { id, name } of MODELS) {
    assert.ok(MAKERS.some((maker) => name.startsWith(`${maker} `)) || NAMING.some((naming) => name.startsWith(naming)), `${id}: "${name}" begins with no maker of MAKERS`);
  }
}
const used = new Set(MODELS.flatMap((entry) => [sourceOf(entry), entry.original, entry.hf?.vocabulary?.repo].filter(Boolean)));
for (const repo of Object.keys(LICENSES)) assert.ok(used.has(repo), `LICENSES names ${repo}, which no model uses`);
// T649.3: a license's text in About is at the revision its entries pin, and the PLaMo Community License's entries say
// "Built with PLaMo" in their note and on their line of About (its Article 4 (1)(ii); the owner's T649 (1)), with
// PLaMo in their names (4 (1)(iii))
for (const [repo, link] of Object.entries(LICENSE_TEXTS)) {
  // (T649.4: a repository the weights come from, or the one of their vocabulary)
  const pinned = MODELS.flatMap((entry) => [entry.hf, entry.hf?.vocabulary]).filter((from) => from?.repo === repo);
  // (T614: or, for a repository that holds no copy, the page of the license its card links: a second copy of them)
  const page = ["pfnet/plamo-3-610m-fin-instruct", "mmnga-o/plamo-3-nict-2b-base-gguf", "mmnga-o/plamo-3-nict-8b-base-gguf"].includes(repo)
    && link === "https://plamo.preferredai.jp/info/plamo-community-license-en";
  assert.ok(pinned.length && (page || pinned.every((from) => link!.includes(`/blob/${from!.revision}/`))), `LICENSE_TEXTS: ${repo}'s text is not at its entries' revision`);
}
for (const entry of MODELS.filter((entry) => LICENSES[sourceOf(entry)!] === "PLaMo Community License")) {
  assert.match(entry.note, /, Built with PLaMo( ·|$)/, entry.id);
  assert.match(entry.name, /PLaMo/, entry.id);
  assert.equal(NOTICES[sourceOf(entry)!], "Built with PLaMo", entry.id);
  assert.ok(LICENSE_TEXTS[sourceOf(entry)!], entry.id);
  // (T649.4: and the line of the original its vocabulary comes from)
  if (entry.original) assert.ok(NOTICES[entry.original] === "Built with PLaMo" && LICENSE_TEXTS[entry.original], entry.id);
}
// T669: PLaMo 3 Translate, one entry a size (the owner, 2026-11-26), its request PFML3's (pfml: no template of the
// list's, the BOS and the stops its own); the ids it had before are read as it (FORMER_IDS), and are no entry's
{
  const translators = MODELS.filter((entry) => entry.pfml);
  assert.deepEqual(translators.map(({ id }) => id).sort(), ["hf-plamo-3-translate-0.8b", "hf-plamo-3-translate-0.8b-q2", "hf-plamo-3-translate-2b",
    "hf-plamo-3-translate-2b-q2", "hf-plamo-3-translate-8b"], "the entries of PFML3's request (T671: and the Q2_K of the two smaller)");
  for (const entry of translators) {
    assert.ok(entry.template === undefined && entry.options.bos === 1 && entry.hf?.vocabulary?.tokenizer === "tokenizer.jsonl", `${entry.id}: no template, PLaMo's BOS and tokenizer`);
    assert.ok(!entry.shares, `${entry.id}: one entry, its conversion shared with none`);
  }
  assert.equal(Object.keys(FORMER_IDS).length, 6, "the two directions of three sizes");
  for (const [former, now] of Object.entries(FORMER_IDS)) {
    assert.ok(!MODELS.some(({ id }) => id === former), `${former} is an id of the list again: FORMER_IDS would hide it`);
    assert.equal(entryOf(former)?.id, now, former);
    assert.ok(entryOf(former)?.pfml, `${former}: read as PLaMo 3 Translate`);
  }
  assert.deepEqual([entryOf("tiny-lm")?.id, entryOf("no-such-model"), entryOf(null), entryOf(undefined)], ["tiny-lm", undefined, undefined, undefined], "an id of the list as it is, none for any other");
}
// T656's review: the Gemma Terms of Use want their notice with every Gemma's weights too (as the PLaMo line above:
// a Gemma added without its NOTICES row went through before)
for (const entry of MODELS.filter((entry) => LICENSES[entry.original ?? sourceOf(entry)!] === "Gemma Terms of Use")) {
  assert.ok(NOTICES[entry.original ?? sourceOf(entry)!], `${entry.id}: a Gemma's line in NOTICES`);
}
const listed = sources();
assert.equal(listed.length, used.size, "one line per source");
assert.equal(listed.reduce((n, { names }) => n + names.length, 0),
  MODELS.reduce((n, entry) => n + new Set([entry.original, entry.hf?.vocabulary?.repo, sourceOf(entry)].filter(Boolean)).size, 0),
  "every model on the line of each repository it comes from: a GGUF on two, or three where its vocabulary is a copy's");

// T90: every model knows how much memory it takes, so the warning never silently skips one
for (const entry of MODELS) assert.ok(modelBytes(entry) > 0, `${entry.id}: no size (bytes, loaded or converted)`);
const byId = (id) => MODELS.find((entry) => entry.id === id);
const big = byId("hf-qwen2.5-1.5b-instruct");
assert.equal(modelBytes(big), 1.7e9);
assert.equal(memoryWarning(big, undefined), "", "a browser that does not tell gets no guess");
assert.equal(memoryWarning(big, 8), "", "8 GB holds it");
assert.match(memoryWarning(big, 2), /needs about 2,000 MB of memory, and this device has 2 GB/);
assert.equal(memoryWarning(byId("tiny-lm"), 1), "", "the default fits a 1 GB device");
assert.equal(PAGE_MEMORY, 300e6);
// a float16 original is widened when loaded (Fable's review): three times its file, so a 1 GB device is warned
assert.equal(modelBytes(byId("llm-jp-3-150m-f16")), 305161244 * 3);
assert.match(memoryWarning(byId("llm-jp-3-150m-f16"), 2), /needs about 1,215 MB/);
assert.equal(modelBytes(byId("stories15M-f32")), 60816028, "float32 is used as it is");
assert.match(memoryFailure(big, 1234567890, "MemoryError"), /ran out of memory for Alibaba Qwen2.5 1.5B Instruct \(it needs about 2,000 MB\); the page was using 1,235 MB when it happened\. .* \(MemoryError\)$/);
assert.ok(!memoryFailure({ name: "mine.bin" }, undefined, "").includes("undefined"));

// T98: six bits where int8 does not fit, and where asked
const small = byId("hf-smollm2-135m-instruct"), qwen = byId("hf-qwen2.5-1.5b-instruct");
assert.equal(weightsFor(byId("tiny-lm"), "6", 2), undefined, "a model of the site is not converted");
assert.equal(weightsFor(small, undefined, undefined), undefined, "nothing told: the worker chooses (T115)");
assert.equal(weightsFor(small, "6", 8), "int6", "?bits=6");
assert.equal(weightsFor(qwen, "8", 2), "int8", "?bits=8 even where it does not fit");
assert.equal(weightsFor({ hf: {}, conversion: { dtype: "float16" }, converted: 4.2e9 }, "6", 2), "float16", "the settings of a visitor's files win (T119)");
assert.equal(weightsFor(qwen, undefined, 8), undefined, "1.7 GB fits in half of 8 GB: the worker chooses");
assert.equal(weightsFor(qwen, undefined, 2), "int6", "not in half of 2 GB");
assert.equal(weightsFor({ hf: {}, converted: 4.2e9 }, undefined, undefined), undefined, "past a 32-bit memory: the worker, which knows the header, chooses");
assert.equal(modelBytes({ ...qwen, conversion: { dtype: "int6" } }), modelBytes(qwen) * SIX_OF_EIGHT);
// T230: a ternary model is converted to the ternary dtype, its weights as they are, on any device and whatever fits;
// ?bits=8 and ?bits=6 widen them (to compare), and the memory is then four times as much (and 7/9 of that)
const bonsai = byId("hf-ternary-bonsai-1.7b");
for (const deviceMemory of [undefined, 1, 2, 8]) assert.equal(weightsFor(bonsai, undefined, deviceMemory), "ternary");
assert.equal(weightsFor(bonsai, "8", 8), "int8", "?bits=8 of a ternary model");
assert.equal(weightsFor(bonsai, "6", 8), "int6", "?bits=6 of a ternary model");
// (T533: ternary is 34 bytes a group of 128, int8 144)
assert.equal(modelBytes(bonsai), 457e6);
assert.equal(modelBytes({ ...bonsai, conversion: { dtype: "ternary" } }), 457e6);
assert.equal(modelBytes({ ...bonsai, conversion: { dtype: "int8" } }), 457e6 * 144 / 34);
assert.equal(modelBytes({ ...bonsai, conversion: { dtype: "int6" } }), 457e6 * 144 / 34 * SIX_OF_EIGHT);
// T233: Ternary Bonsai 2 27B, ternary on any device (as int8 it is past every browser's memory). A device that says
// less than 8 GB is warned; one at the cap (8 GB or more) is not, by the page's rule (T133: the note's 7.2 GB and the
// page's 0.3 are under 8 GiB), although the checkpoint with its forward pass and the page is about 8.6 GB, which a
// device of exactly 8 GB does not hold: what to tell such a device is the owner's to word (TASKS.md's T233).
// Its original is the model it is built from, whose weights are other ones (rebuilt: gguf.yml skips it)
const largest = byId("hf-ternary-bonsai-2-27b");
for (const deviceMemory of [undefined, 4, 8]) assert.equal(weightsFor(largest, undefined, deviceMemory), "ternary");
assert.equal(modelBytes(largest), 7.2e9);
assert.match(memoryWarning(largest, 4), /needs about 7,500 MB of memory, and this device has 4 GB:/);
assert.equal(memoryWarning(largest, 8), "");
assert.ok(largest.rebuilt && largest.original === largest.hf.vocabulary.repo && largest.download === 5946648928);
// (rebuilt beside the entries whose blocks are kept: below, by their rule)
assert.deepEqual(MODELS.filter((entry) => entry.rebuilt && !entry.conversion?.blocks).map(({ id }) => id),
  ["hf-plamo-3-nict-2b-base", "hf-ternary-bonsai-2-27b-thinking", "hf-ternary-bonsai-2-27b", "hf-plamo-3-nict-8b-base"], "rebuilt is for a GGUF no check can hold to its original");
// its two forms share one conversion (kept.ts's replaced() takes both ids), and both are kept ternary
assert.deepEqual(byId("hf-ternary-bonsai-2-27b-thinking").shares, ["hf-ternary-bonsai-2-27b-thinking", "hf-ternary-bonsai-2-27b"]);
assert.equal(weightsFor(byId("hf-ternary-bonsai-2-27b-thinking"), undefined, 8), "ternary");
// T286.5: the 1-bit Bonsai 27B; T634.2: kept binary, one bit a weight as its Q1_0 has them, 3.9 GB (ternary's 7.2
// before), and a ninth of int8's then some where ?bits=8 asks for int8; its original holds the same weights (not
// rebuilt: gguf.yml's candidates hold the GGUF to it), and its two forms share one conversion. Its forward pass at 4096
// positions passes a 32-bit memory (4.18 GiB with its checkpoint: footprint()), so its note says Chrome and Firefox
// although its weights alone are under 4 GiB (wide)
const binary27 = byId("hf-bonsai-27b");
for (const deviceMemory of [undefined, 4, 8]) assert.equal(weightsFor(binary27, undefined, deviceMemory), "binary");
assert.equal(modelBytes(binary27), 3.9e9);
assert.equal(modelBytes({ ...binary27, conversion: { dtype: "int8" } }), 3.9e9 / BINARY_OF_EIGHT);
assert.ok(binary27.wide && /Chrome and Firefox/.test(binary27.note), binary27.note);
// (and the smaller 1-bit Bonsai: binary, their notes' 1-bit sizes; T634.2)
for (const [size, bytes] of [["1.7b", 242e6], ["4b", 566e6], ["8b", 1.2e9]]) {
  const entry = byId(`hf-bonsai-${size}`);
  assert.deepEqual([weightsFor(entry, undefined, 8), modelBytes(entry), Boolean(entry.wide)], ["binary", bytes, false], entry.id);
}
assert.ok(!binary27.rebuilt && binary27.original === binary27.hf.vocabulary.repo && binary27.download === 3803452480);
assert.deepEqual(byId("hf-bonsai-27b-thinking").shares, ["hf-bonsai-27b-thinking", "hf-bonsai-27b"]);
for (const id of ["hf-bonsai-27b-thinking", "hf-bonsai-27b"]) assert.deepEqual(byId(id).options, qwen35, id);
// T364.3: Underdog Saluki 27B, its GGUF's blocks kept as they are whatever is asked and whatever the device says
// (conversion.blocks beside the dtype of the rows that are no blocks: ?bits= changes nothing of it, where a ternary
// model is widened; as int8 it is past every browser's memory). What it takes is the entry's own word (loaded: the
// checkpoint's bytes), not its note's, which the owner worded for a visitor. Warned as Ternary Bonsai 2 27B is (a device
// under the cap; at the cap not, by the page's rule, though the whole is past 8 GB: the owner's to word, T503's shelf).
// The names, the note and the sampling are the owner's choices of 2026-10-13: the card's, greedy where it answers at
// once and never a Qwen3.5's presence penalty
{
  const [thinks, answers] = ["hf-underdog-saluki-27b-thinking", "hf-underdog-saluki-27b"].map(byId);
  const after = "2.3-bit weights · fetches 7.9 GB (GGUF), kept as it is: 8.0 GB · about a word a second or less · desktop only · Chrome and Firefox";
  assert.deepEqual([thinks.name, answers.name], ["Underdog Saluki 27B (thinking)", "Underdog Saluki 27B (no thinking)"]);
  // T537: the languages its card says (its metadata's en alone); T539: with 日本語, for it answered Japanese questions in
  // Japanese here (T364), and so among the Japanese ones
  assert.deepEqual([thinks.note, answers.note], [`thinks before it answers · 日本語 / English · ${after}`, `answers at once · 日本語 / English · ${after}`]);
  assert.deepEqual(thinks.generation, { steps: 0, temperature: 0.6, topp: 0.95, repetition_penalty: 1.0, top_k: 20, thinking: 4096 - 512 });
  assert.deepEqual(answers.generation, { steps: 0, temperature: 0.0 });
  for (const entry of [thinks, answers]) {
    assert.deepEqual(entry.conversion, { dtype: "int8", blocks: true, longest: 262144 }, entry.id);
    assert.deepEqual(entry.options, qwen35, entry.id);
    assert.deepEqual(entry.shares, [thinks.id, answers.id], "one conversion for both forms");
    assert.ok(entry.rebuilt && entry.original === entry.hf.vocabulary.repo && entry.download === 7898369152 && entry.weights === undefined);
    for (const asked of [undefined, "6", "8"]) for (const deviceMemory of [undefined, 1, 4, 8]) assert.equal(weightsFor(entry, asked, deviceMemory), "int8", `${entry.id}: ?bits=${asked} on ${deviceMemory} GB`);
    assert.equal(modelBytes(entry), 7956712492);
    assert.match(memoryWarning(entry, 4), /needs about 8,257 MB of memory, and this device has 4 GB:/);
    assert.equal(memoryWarning(entry, 8), "");
    assert.equal(memoryWarning(entry, undefined), "");
  }
  assert.ok(thinks.template.endsWith("<think>\n") && answers.template === `${thinks.template}\n</think>\n\n`, "a Qwen3.5's two formats, no system turn");
  // T643.20: an entry whose blocks are kept is so by a rule of its own fields, not by a list of ids to write again
  // for every such entry: its conversion keeps int8 rows beside the blocks, it says what it takes once loaded, and it is
  // rebuilt (a GGUF of about 4 bits, which gguf.yml's 1e-3 cannot hold to its original), its weights the conversion's
  const kept = MODELS.filter((entry) => entry.conversion?.blocks);
  assert.ok(kept.includes(thinks) && kept.includes(answers), "Saluki's two keep their blocks");
  for (const entry of kept) {
    const { longest, ...conversion } = entry.conversion;  // (T281: the model's own context, where the entry says it)
    assert.deepEqual(conversion, { dtype: "int8", blocks: true }, `${entry.id}: its conversion`);
    assert.ok(longest === undefined || longest > 4096, `${entry.id}: its own context`);
    assert.ok(entry.loaded > 0 && entry.rebuilt && entry.weights === undefined, `${entry.id}: loaded, rebuilt and no weights`);
  }
  // loaded: read before converted, of an entry that says it, and nothing of any other entry changed by it: each still
  // says its size by its file or by converted (T643.17: the note's words before). Beside the entries whose blocks are
  // kept, only these (a second copy on purpose: an entry that says loaded for another reason is a choice to name here):
  // Gemma 4's two, whose table of every layer's inputs stays in the kept file (T333: below), and the site's float16
  // llm-jp-3 150M; and (T283) BitNet b1.58 2B4T, whose matrices are kept ternary beside an int8 embedding
  assert.deepEqual(MODELS.filter((entry) => entry.loaded && !entry.conversion?.blocks).map(({ id }) => id).sort(),
    ["hf-bitnet-b1.58-2b-4t", "hf-gemma-4-e2b", "hf-gemma-4-e4b", "llm-jp-3-150m-f16"]);
  for (const entry of MODELS.filter((entry) => !entry.loaded && !entry.bytes)) assert.ok(entry.converted > 0, `${entry.id}: its size is converted`);
}
// T333: Gemma 4's E2B and E4B, Google's originals (not gated, Apache 2.0) converted in the page. What they take is the
// int8 checkpoint without the table of every layer's inputs, which stays in the kept file (loaded, a second time here:
// the converter's sizes of the real headers less forward.ts's tableHole()), not the 5.2 and 8.4 GB of their notes. So
// a 4 GB phone is warned of both, and only the E4B needs a 64-bit memory (the E2B ran in a 32-bit one in WebKit, T329.3).
// The stops are generation_config.json's (<eos>, <turn|>, <|tool_response>: the converter says <bos> and <eos>, T524);
// the BOS and the format are the converter's (no `bos` nor `template`); the sampling is generation_config.json's.
// T525 (the owner's choice of 2026-11-26): a visit that can keep nothing holds the table in the memory too (table, of
// its shape as int8: loaded and it are the converter's whole checkpoint, a second time here), and is warned of it in
// the same words: E2B 5,508 MB and not 2,866 on a 4 GB device, and the E4B on one at the cap (8,698 MB past 8 GiB)
{
  // (T529: the weights from ggml-org's Q8_0 GGUF, half the download; the vocabulary, config.json and template the original's)
  for (const [size, revision, gguf, download, loaded, table, devices, kept, apart] of [
    ["E2B", "3e22461f65e89153144f8adb70e3b8c2cc9845a7", "b4243c156154b6dca9324415f8c7ccc098b4aed1", 4967497152, 5207962792 - 2642411520, 2642411520, "desktop only",
      ["2,866 MB", "", ""], ["5,508 MB", "", ""]],
    ["E4B", "ee0ef6023621cff504d758262d4e04895a5af4a2", "b8093469224f83f5c38f691eb906c380e9e63114", 8031242688, 8397500612 - 3170893824, 3170893824, "desktop only · Chrome and Firefox",
      ["5,527 MB", "", ""], ["8,698 MB", "8,698 MB", ""]]]) {
    const entry = byId(`hf-gemma-4-${size.toLowerCase()}`);
    assert.equal(entry.name, `Google Gemma 4 ${size}`);
    assert.deepEqual(entry.hf, { repo: `ggml-org/gemma-4-${size}-it-GGUF`, revision: gguf, weights: `gemma-4-${size}-it-Q8_0.gguf`,
      vocabulary: { repo: `google/gemma-4-${size}-it`, revision, tokenizer: "tokenizer.json" } });
    assert.equal(entry.original, `google/gemma-4-${size}-it`, entry.id);
    assert.equal(LICENSES[entry.hf.repo], "Apache License 2.0", entry.id);
    assert.equal(LICENSES[entry.original], "Apache License 2.0", entry.id);
    assert.ok(entry.download === download && entry.loaded === loaded && modelBytes(entry) === loaded, entry.id);
    assert.ok(entry.table === table && modelBytes(entry, true) === loaded && modelBytes(entry, false) === loaded + table, `${entry.id}: the table where nothing is kept`);
    for (const [keeps, said] of [[true, kept], [false, apart]]) {
      for (const [at, deviceMemory] of [[0, 4], [1, 8], [2, undefined]]) {
        const warned = memoryWarning(entry, deviceMemory, keeps);
        assert.ok(said[at] ? warned.includes(`needs about ${said[at]} of memory, and this device has ${deviceMemory === 8 ? "8 GB or more" : `${deviceMemory} GB`}:`) : warned === "",
          `${entry.id} on ${deviceMemory} GB, ${keeps ? "kept" : "nothing kept"}: ${warned || "no warning"}`);
      }
    }
    assert.ok(entry.note.endsWith(` · ${devices}`), `${entry.id}: ${entry.note}`);
    assert.deepEqual(entry.options, { stop_tokens: [1, 106, 50] }, entry.id);
    assert.ok(!("template" in entry) && !("bos" in entry.options), `${entry.id}: the converter's BOS and format`);
    assert.deepEqual(entry.generation, { steps: 0, temperature: 1.0, topp: 0.95, top_k: 64, repetition_penalty: 1.0 });
    assert.deepEqual(entry.conversion, {}, `${entry.id}: the worker chooses the bits`);
  }
}
// T528: the default (Shisa V2.1c LFM2 350M, int8) and the same model lighter beside it: the same repository's Q4_K_M,
// its blocks kept where the page has kernels for them (as Underdog Saluki 27B's: whatever ?bits= or the device says),
// what it takes said by loaded (tests/quant_sizes.py's checkpoint), rebuilt (below). All else is the default's: the original's
// vocabulary, config.json and format, the stops, the sampling, the license. It comes before the default (lighter), and
// the default stays the int8
{
  const [light, heavy] = ["hf-shisa-v2.1c-lfm2-350m-q4", "hf-shisa-v2.1c-lfm2-350m"].map(byId);
  assert.equal(light.name, "Shisa V2.1c LFM2 350M (4-bit)");
  assert.equal(light.note, "answers instructions · 日本語 / English · 4-bit weights · fetches 229 MB (GGUF), kept mostly as it is: 282 MB");
  assert.deepEqual(light.hf, { ...heavy.hf, weights: "shisa-v2.1c-lfm2-350m.Q4_K_M.gguf" });
  assert.deepEqual(light.conversion, { dtype: "int8", blocks: true });
  assert.ok(light.download === 229311104 && light.loaded === 281641004 && modelBytes(light) === 281641004 && light.weights === undefined);
  for (const asked of [undefined, "6", "8"]) for (const deviceMemory of [undefined, 1, 4, 8]) assert.equal(weightsFor(light, asked, deviceMemory), "int8");
  for (const key of ["original", "options", "generation", "prompt", "placeholder", "template", "bos", "shares"]) assert.deepEqual(light[key], heavy[key], key);
  assert.equal(LICENSES[light.hf.repo], LICENSES[heavy.hf.repo]);
  // rebuilt: gguf.yml skips it (tests/gguf_check.py tensors holds a Q8_0 to its original to 1e-3, which 4 bits are not)
  assert.ok(light.rebuilt && !heavy.rebuilt && light.original === light.hf.vocabulary.repo);
  assert.ok(memoryWarning(light, 1).includes("needs about 582 MB") && memoryWarning(light, 2) === "", "a 1 GB device is warned, as of the default");
  assert.ok(MODELS.indexOf(light) < MODELS.indexOf(heavy), "the lighter before the default (the list's order: what it takes once loaded)");
}
// T364.3: loaded, an entry's own word of what it takes once loaded: read before converted, and after a site's file
assert.equal(modelBytes({ converted: 1.7e9, loaded: 5 }), 5);
// T643.17: and nothing of the note (the size a visitor reads there is held to converted above)
assert.equal(modelBytes({ hf: {}, note: "int8 1.7 GB" }), undefined, "a note is no size");
assert.equal(modelBytes({ bytes: 7, loaded: 5 }), 7, "a file of this site is its bytes");
// T235 (the owner, 2026-10-11): the three Ternary Bonsai of the list turn by a plain RoPE: rope_scaling: {} beside the
// tokens each had (the 8B's own BOS kept), which an empty object says to the engine and null would not (a jsnull in
// Pyodide). No other entry names a RoPE, and Ternary Bonsai 2 27B, which the choice did not cover, has the options of
// a Qwen3.5 and nothing more
assert.deepEqual(PLAIN_ROPE, { rope_scaling: {} });
for (const [size, tokens] of [["1.7b", QWEN3_OWN_BOS], ["4b", QWEN3_OWN_BOS], ["8b", QWEN3_FROM_IM_START]]) {
  assert.deepEqual(byId(`hf-ternary-bonsai-${size}`).options, { ...tokens, rope_scaling: {} }, `Ternary Bonsai ${size}`);
}
assert.deepEqual(MODELS.filter((entry) => entry.options && "rope_scaling" in entry.options).map(({ id }) => id).sort(),
  ["hf-bonsai-1.7b", "hf-bonsai-4b", "hf-bonsai-8b", "hf-ternary-bonsai-1.7b", "hf-ternary-bonsai-4b", "hf-ternary-bonsai-8b"],
  "an entry names a RoPE of its own that the owner did not choose");
// (T286.2: the 1-bit Bonsai, the choice made for the ternary ones carried to the same family by the maintainer, after
// tests/rope_compare.sh measured it the same way: TASKS.md)
for (const [size, tokens] of [["1.7b", QWEN3_OWN_BOS], ["4b", QWEN3_OWN_BOS], ["8b", QWEN3_FROM_IM_START]]) {
  assert.deepEqual(byId(`hf-bonsai-${size}`).options, { ...tokens, rope_scaling: {} }, `Bonsai ${size}`);
}
for (const id of ["hf-ternary-bonsai-2-27b-thinking", "hf-ternary-bonsai-2-27b"]) assert.deepEqual(byId(id).options, qwen35, id);
assert.ok(!("rope_scaling" in qwen35) && !("rope_scaling" in QWEN3_OWN_BOS) && !("rope_scaling" in QWEN3_FROM_IM_START));
// T133: Chromium says at most 8 GB: a device at the cap may have any more, so six bits are not asked for there, and
// only a model past 8 GB is warned of
const seven = { name: "7B", hf: {}, converted: 9.2e9 }, three = { name: "3B", hf: {}, converted: 3.6e9 };
assert.equal(weightsFor(three, undefined, 8), undefined, "at the cap: the worker chooses (int8 on a 64-bit memory)");
assert.equal(weightsFor(three, undefined, 4), "int6", "4 GB is told as it is");
assert.equal(memoryWarning(three, 8), "", "3.9 GB on a device of 8 GB or more");
assert.match(memoryWarning(seven, 8), /7B needs about 9,500 MB of memory, and this device has 8 GB or more: it may run out of memory\./);
assert.match(memoryWarning(three, 4), /this device has 4 GB:/);
// T132: a template's {date} is the visitor's day, and {prompt} what was typed (a {date} typed stays as it is)
assert.equal(filled("Current date: {date}\n{prompt}", "a {date} b", new Date(2026, 8, 6)), "Current date: 2026-09-06\na {date} b");
assert.equal(filled(byId("hf-llm-jp-4-8b-instruct").template, "x").includes("{"), false);
// T127's review: a template's strftime_now() is written {date:format}, and is the day the prompt is sent
assert.equal(filled("Today Date: {date:%d %b %Y}\n{prompt}", "{date}", new Date(2026, 8, 6)), "Today Date: 06 Sep 2026\n{date}");
// T138: {prompt:trim} is what was typed without the white space at its ends (a template that trims it); {prompt} keeps it
assert.equal(filled("USER: {prompt:trim} ASSISTANT:", "  x \n"), "USER: x ASSISTANT:");
assert.equal(filled("[{prompt}]", "  x \n"), "[  x \n]");
assert.equal(filled("[{prompt:trim}]", " $' "), "[$']");
// T144: and the white space it takes off is Python's str.strip()'s (Jinja's trim), not JavaScript's trim()'s. These
// are the code points of str.isspace() (Python 3.14; none past the BMP): every other one stays, U+FEFF too
const PYTHON_SPACE = new Set([0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001,
  0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000]);
for (let code = 0; code < 0x10000; code++) {
  if (code >= 0xd800 && code < 0xe000) continue;  // no characters of their own
  const c = String.fromCharCode(code), got = filled("[{prompt:trim}]", `${c}${c}x${c}y${c}${c}`);
  assert.equal(got, PYTHON_SPACE.has(code) ? `[x${c}y]` : `[${c}${c}x${c}y${c}${c}]`, `U+${code.toString(16).padStart(4, "0")}`);
}
assert.equal(filled("{date:%B %d, %Y (%A) %m/%y %%}", "", new Date(2026, 8, 26)), "September 26, 2026 (Saturday) 09/26 %");
for (const typed of ["cost $$5", "a $& b", "x $` y", "y $' z"]) {
  assert.equal(filled("<u>{prompt}</u>", typed), `<u>${typed}</u>`, "what was typed goes in as it is, $ and all");
}
// the line of a redistribution says what it is: a GGUF, or a copy of the same files (the review of T132)
const lineOf = (repo) => listed.find((line) => line.repo === repo).names;
assert.deepEqual(lineOf("bartowski/SmolLM2-135M-Instruct-GGUF"), ["Hugging Face SmolLM2 135M Instruct (GGUF)"]);
assert.deepEqual(lineOf("unsloth/Llama-3.2-1B-Instruct"), ["Meta Llama 3.2 1B Instruct (copy)"]);
assert.ok(lineOf("meta-llama/Llama-3.2-1B-Instruct").includes("Meta Llama 3.2 1B Instruct"), "the original's line has the plain name");
// every GGUF of the list names its original, is under the original's license (its card's, the same: T136) and is
// "(GGUF)" on its line (the review of T136: a copy's word, another license or no original went through before)
for (const entry of MODELS.filter((entry) => entry.hf?.weights?.endsWith(".gguf"))) {
  assert.ok(entry.original, `${entry.id}: a GGUF without its original`);
  assert.deepEqual(LICENSES[entry.hf.repo], LICENSES[entry.original], `${entry.id}: the GGUF's license is not its original's`);
  assert.ok(lineOf(entry.hf.repo).includes(`${entry.name} (GGUF)`), `${entry.id}: the GGUF's line does not say (GGUF)`);
}
// T302 (the owner's choice of 2026-11-26, AGENTS.md's policy 8): the two names that are not their cards'. Nothing else
// holds them: models-check does not compare the list with the cards' words, so a name put back to the card's would pass
assert.equal(LICENSES["openai-community/gpt2"], LICENSES["openai-community/gpt2-xl"], "GPT-2 124M is under OpenAI's one LICENSE, as XL is");
assert.equal(LICENSES["openai-community/gpt2"], "Modified MIT License");
assert.equal(LICENSES["NousResearch/Hermes-3-Llama-3.2-3B"], LICENSES["meta-llama/Llama-3.2-1B-Instruct"], "Hermes 3 is under the license of the Llama 3.2 it is made from");
// T128: the list's order (the owner's): the groups as GROUPS has them, and within each the ones that write Japanese
// from light to heavy, then the English-only ones from light to heavy. The first is tiny-lm, the lightest
assert.equal(MODELS[0].id, "tiny-lm", "the lightest comes first");
// T116, T643.6: the line past which the page asks before it fetches from Hugging Face anew is the owner's 500 MB
// (a second copy: src/models/memory.ts's UNASKED_BYTES is the one the page reads), and only what is past it asks
assert.equal(UNASKED_BYTES, 500e6, "the page asks before it fetches more than 500 MB from Hugging Face anew");
assert.deepEqual([{}, { download: 0 }, { download: 500e6 }, { download: 500e6 + 1 }, { download: 9e9 }].map(asksBefore),
  [false, false, false, true, true], "asksBefore() is the bytes fetched anew past UNASKED_BYTES");
// T511.6: the default is one of the list, named in one place, and small enough to start unasked (remembered.ts and
// list.ts start nothing past UNASKED_BYTES that is not kept; index.astro falls back on the default)
assert.equal(DEFAULT_MODEL?.id, "hf-shisa-v2.1c-lfm2-350m", "the default is Shisa V2.1c LFM2 350M (the owner, 2026-10-15)");
assert.ok((DEFAULT_MODEL.download ?? DEFAULT_MODEL.bytes) <= UNASKED_BYTES, "the default is started unasked: no more than 500 MB");
assert.equal(new Set(MODELS.map(({ id }) => id)).size, MODELS.length, "no model twice");
const groupOf = (entry) => Object.keys(GROUPS).indexOf(entry.group ?? "site");
MODELS.slice(1).forEach((entry, i) => {
  const before = MODELS[i];
  const key = (m) => [groupOf(m), writesJapanese(m) ? 0 : 1, modelBytes(m)];
  const [a, b] = [key(before), key(entry)];
  assert.ok(a[0] < b[0] || (a[0] === b[0] && (a[1] < b[1] || (a[1] === b[1] && a[2] <= b[2]))),
    `${before.id} comes before ${entry.id}, out of the order of T128`);
});
assert.ok(writesJapanese({ japanese: true, note: "English" }) && !writesJapanese({ japanese: false, note: "translates 日本語 ⇄ English" }), "an entry's word, not its note's (T643.17)");
// T537 (the owner's choice of 2026-10-15): a note's languages are its card's (docs/notes/t537-note-languages-2026-10-15.md).
// Spark-X2.5's GGUF cards say English and Chinese, with the thinkingAndNot() note's form. T539 (the owner's "日本語いけるやつは
// 日本語も書こう", 2026-10-15): a model that answered Japanese questions in Japanese here says 日本語 too, whatever its card
// says (docs/notes/t539-japanese-notes-2026-10-15.md): Spark-X2.5 (T343), SmolLM3 (T255), and so among the Japanese ones
for (const id of ["hf-spark-x2.5-1.7b-thinking", "hf-spark-x2.5-1.7b", "hf-spark-x2.5-4b-thinking", "hf-spark-x2.5-4b"]) {
  assert.match(byId(id).note, /^(thinks before it answers|answers at once) · 日本語 \/ English \/ 中文 · fetches /, id);
  assert.ok(writesJapanese(byId(id)), id);
}
for (const id of ["hf-smollm3-3b-thinking", "hf-smollm3-3b"]) {
  assert.match(byId(id).note, /^(thinks before it answers|answers at once) · 日本語 \/ English · fetches /, id);
  assert.ok(writesJapanese(byId(id)), id);
}
// T511.4 (the owner's choice of 2026-10-15): "desktop only" and "Chrome and Firefox" are the page's rules, not a hand's.
// Every note ends with them where the rule says, and with nothing of them where it does not: "desktop only" where a
// device that says 4 GB is warned (memoryWarning()), "Chrome and Firefox" where what is loaded passes 4 GiB
{
  assert.deepEqual(MODELS.filter((entry) => entry.wide).map(({ id }) => id), ["hf-bonsai-27b-thinking", "hf-bonsai-27b"], "the entries said to pass a 32-bit memory by their forward pass (T634.2)");
  // (T289: "desktop only (needs 16 GB of memory)" where the entry says needs, Ternary Bonsai 2 27B's alone)
  assert.deepEqual(MODELS.filter((entry) => entry.needs).map(({ id, needs }) => [id, needs]), [["hf-ternary-bonsai-2-27b-thinking", 16], ["hf-ternary-bonsai-2-27b", 16]], "the entries whose note says the memory they need (T289)");
  const DEVICES = /( · desktop only(?: \(needs \d+ GB of memory\))?)?( · Chrome and Firefox)?$/;
  for (const entry of MODELS) {
    const [, desktop, browsers] = DEVICES.exec(entry.note);
    assert.equal(Boolean(desktop), memoryWarning(entry, 4) !== "", `${entry.id}: "desktop only" where a 4 GB device is warned, and only there`);
    // (T634.2: or where its forward pass at the context passes 4 GiB with it, which its entry says: wide, the 1-bit Bonsai
    // 27B's 4.18 GiB)
    assert.equal(Boolean(browsers), Boolean(entry.wide) || modelBytes(entry) > 2 ** 32, `${entry.id}: "Chrome and Firefox" where it loads more than 4 GiB, and only there`);
    assert.equal(entry.note.split(/ · desktop only(?: \(needs \d+ GB of memory\))?| · Chrome and Firefox/).length, 1 + Boolean(desktop) + Boolean(browsers), `${entry.id}: the words once each, at the note's end`);
  }
  // no part of the list writes them itself (the rule adds them; written by hand, a note would say them twice)
  for (const entry of [...BUILT, ...HF_JAPANESE, ...HF_JAPANESE_LARGE, ...HF_CLASSICS, ...HF_FAMILIES]) {
    assert.ok(!/desktop only|Chrome and Firefox/.test(entry.note), `${entry.id}'s note says "desktop only" or "Chrome and Firefox" by hand: devicesOf() adds them`);
  }
  // the lines a second time, by the entries on either side of each (TASKS.md's T511.4): the largest without and the
  // smallest with, at the sizes the notes say
  const said = (id) => DEVICES.exec(byId(id).note).slice(1).map(Boolean);
  assert.deepEqual(said("hf-gpt2-xl"), [false, false], "1.8 GB: a 4 GB phone is not warned");
  assert.deepEqual(said("hf-japanese-large-lm-1.7b"), [true, false], "1.9 GB: a 4 GB phone is warned");
  assert.deepEqual(said("stories42M"), [false, false], "47 MB (it said desktop only from the days of float32 on NumPy)");
  assert.deepEqual(said("hf-granite-4.2-3b"), [true, false], "4.1 GB: Safari takes it in six bits");
  assert.deepEqual(said("hf-llm-jp-3-3.7b-instruct3"), [true, true], "4.3 GB: past 4 GiB");
  assert.match(byId("hf-ternary-bonsai-2-27b").note, / · desktop only \(needs 16 GB of memory\) · Chrome and Firefox$/, "T289: the owner's words");
}
// T281: the entries that say their model's own context (conversion.longest, which what was kept before T326 is read no
// longer than where a ?context= asks past 4096): the three 27Bs, Qwen3.8 27B's and Bonsai 27B's 262,144. No entry asks
// a context of its own past the page's 4096: only a visit's ?context= does
assert.deepEqual(MODELS.filter((entry) => entry.conversion?.longest).map(({ id, conversion }) => `${id} ${conversion.longest}`).sort(),
  ["hf-bonsai-27b", "hf-bonsai-27b-thinking", "hf-ternary-bonsai-2-27b", "hf-ternary-bonsai-2-27b-thinking", "hf-underdog-saluki-27b",
    "hf-underdog-saluki-27b-thinking"].map((id) => `${id} 262144`));
assert.deepEqual(MODELS.filter((entry) => entry.hf && contextOf(entry) > 4096).map(({ id }) => id), []);
console.log("ok");
