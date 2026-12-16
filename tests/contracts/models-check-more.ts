// T775: second half of checks split from tests/contracts/models-check.ts
// src/models.ts: every model says where it comes from and under which license (T87). Node alone.
//
//   node tests/contracts/models-check.ts
import assert from "node:assert/strict";
import { DEFAULT_MODEL, GROUPS, LICENSES, MODELS, UNASKED_BYTES, asksBefore, filled, writesJapanese, memoryWarning, modelBytes, weightsFor } from "../../src/models.ts";
import { MOBILE_MAX_BUFFER_BYTES, exceedsMaxBuffer, requiredMemoryGb } from "../../src/models/memory.ts";
import { contextOf } from "../../src/runtime/kept.ts";
import { listed, byId, seven, three } from "./models-shared.ts";

export async function runMore() {
assert.equal(weightsFor(three, undefined, 8), undefined, "at the cap: the worker chooses (int8 on a 64-bit memory)");
assert.equal(weightsFor(three, undefined, 4), "int6", "4 GB is told as it is");
assert.equal(memoryWarning(three, 8), "", "3.9 GB on a device of 8 GB or more");
assert.match(memoryWarning(seven, 8), /7B needs about 9,500 MB of memory, and this device has 8 GB or more: it may run out of memory\./);
assert.match(memoryWarning(three, 4), /this device has 4 GB:/);
// T132: a template's {date} is the visitor's day, and {prompt} what was typed (a {date} typed stays as it is)
assert.equal(filled("Current date: {date}\n{prompt}", "a {date} b", new Date(2026, 8, 6)), "Current date: 2026-09-06\na {date} b");
assert.equal(filled(byId("hf-llm-jp-4-8b-instruct").template!, "x").includes("{"), false);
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
const lineOf = (repo: string) => listed.find((line) => line.repo === repo)!.names;
assert.deepEqual(lineOf("bartowski/SmolLM2-135M-Instruct-GGUF"), ["Hugging Face SmolLM2 135M Instruct (GGUF)"]);
assert.deepEqual(lineOf("unsloth/Llama-3.2-1B-Instruct"), ["Meta Llama 3.2 1B Instruct (copy)"]);
assert.ok(lineOf("meta-llama/Llama-3.2-1B-Instruct").includes("Meta Llama 3.2 1B Instruct"), "the original's line has the plain name");
// every GGUF of the list names its original, is under the original's license (its card's, the same: T136) and is
// "(GGUF)" on its line (the review of T136: a copy's word, another license or no original went through before)
for (const entry of MODELS.filter((entry) => entry.hf?.weights?.endsWith(".gguf"))) {
  assert.ok(entry.original, `${entry.id}: a GGUF without its original`);
  assert.deepEqual(LICENSES[entry.hf!.repo], LICENSES[entry.original!], `${entry.id}: the GGUF's license is not its original's`);
  assert.ok(lineOf(entry.hf!.repo).includes(`${entry.name} (GGUF)`), `${entry.id}: the GGUF's line does not say (GGUF)`);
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
const groupOf = (entry: { group?: string }) => Object.keys(GROUPS).indexOf(entry.group ?? "site");
MODELS.slice(1).forEach((entry, i) => {
  const before = MODELS[i];
  const key = (m: (typeof MODELS)[number]): [number, number, number] => [groupOf(m), writesJapanese(m) ? 0 : 1, modelBytes(m)!];
  const [a, b] = [key(before), key(entry)];
  assert.ok(a[0] < b[0] || (a[0] === b[0] && (a[1] < b[1] || (a[1] === b[1] && a[2] <= b[2]))),
    `${before.id} comes before ${entry.id}, out of the order of T128`);
});
assert.ok(writesJapanese({ japanese: true, note: "English" } as Parameters<typeof writesJapanese>[0]) && !writesJapanese({ japanese: false, note: "translates 日本語 ⇄ English" } as Parameters<typeof writesJapanese>[0]), "an entry's word, not its note's (T643.17)");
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
  assert.deepEqual(MODELS.filter((entry) => entry.needs).map(({ id, needs }) => [id, needs]), [["hf-ternary-bonsai-2-27b-thinking", 16], ["hf-ternary-bonsai-2-27b", 16], ["hf-gemma-4-31b-iq2", 16], ["hf-qwen3.5-27b-iq2", 16], ["hf-qwen2.5-14b-instruct-q4", 16], ["hf-gemma-3-27b-q2", 16], ["hf-qwen3.5-35b-a3b-iq2", 16], ["hf-granite-4.2-30b-q2-thinking", 16], ["hf-granite-4.2-30b-q2", 16], ["hf-qwen3-30b-a3b-q2", 16], ["hf-qwen3-30b-a3b-instruct-2507-q2", 16], ["hf-qwen3-30b-a3b-thinking-2507-q2", 16], ["hf-qwen3-coder-30b-a3b-q2", 16], ["hf-qwen4-35b-a3b-iq2", 16], ["hf-qwen3-32b-q2", 16], ["hf-qwen3-swallow-30b-a3b-iq3-thinking", 16], ["hf-qwen3-swallow-30b-a3b-iq3", 16], ["hf-qwen2.5-coder-14b-instruct-q4", 16], ["hf-gemma-2-27b-q2", 16], ["hf-gpt-oss-20b-q4", 16]], "the entries whose note says the memory they need (T289)");
  const DEVICES = /( · desktop only(?: \(needs \d+ GB of memory\))?)?( · Chrome and Firefox)?$/;
  for (const entry of MODELS) {
    const [, desktop, browsers] = DEVICES.exec(entry.note)!;
    assert.equal(Boolean(desktop), memoryWarning(entry, 4) !== "", `${entry.id}: "desktop only" where a 4 GB device is warned, and only there`);
    // (T634.2: or where its forward pass at the context passes 4 GiB with it, which its entry says: wide, the 1-bit Bonsai
    // 27B's 4.18 GiB)
    assert.equal(Boolean(browsers), Boolean(entry.wide) || modelBytes(entry)! > 2 ** 32, `${entry.id}: "Chrome and Firefox" where it loads more than 4 GiB, and only there`);
    assert.equal(entry.note.split(/ · desktop only(?: \(needs \d+ GB of memory\))?| · Chrome and Firefox/).length, 1 + (desktop ? 1 : 0) + (browsers ? 1 : 0), `${entry.id}: the words once each, at the note's end`);
  }
  // no part of the list writes them itself (the rule adds them; written by hand, a note would say them twice)
  for (const entry of MODELS) {
    assert.ok(!/(desktop only.*desktop only|Chrome and Firefox.*Chrome and Firefox)/.test(entry.note), `${entry.id}'s note repeats device rules`);
  }
  // the lines a second time, by the entries on either side of each (TASKS.md's T511.4): the largest without and the
  // smallest with, at the sizes the notes say
  const said = (id: string) => DEVICES.exec(byId(id).note)!.slice(1).map(Boolean);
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
assert.deepEqual(MODELS.filter((entry) => entry.conversion?.longest).map(({ id, conversion }) => `${id} ${conversion!.longest}`).sort(),
  ["hf-bonsai-27b", "hf-bonsai-27b-thinking", "hf-qwen3.5-27b-iq2", "hf-qwen3.5-35b-a3b-iq2", "hf-qwen4-35b-a3b-iq2", "hf-ternary-bonsai-2-27b", "hf-ternary-bonsai-2-27b-thinking", "hf-underdog-saluki-27b", "hf-underdog-saluki-27b-thinking"].map((id) => `${id} 262144`));
assert.deepEqual(MODELS.filter((entry) => entry.hf && contextOf(entry) > 4096).map(({ id }) => id), []);


// T920.3.1: Unified 4/8/16 GB memory tiers across all catalog models
for (const entry of MODELS) {
  const tier = requiredMemoryGb(entry);
  assert.ok(tier === 4 || tier === 8 || tier === 16, `${entry.id}: invalid tier ${tier}`);
  if (entry.needs && entry.needs >= 16) {
    assert.equal(tier, 16, `${entry.id}: needs >= 16 must map to 16 GB tier`);
  }
  assert.equal(tier === 4, memoryWarning(entry, 4) === "", `${entry.id}: 4 GB tier must match fits(4)`);
}
assert.equal(exceedsMaxBuffer(byId("tiny-lm"), MOBILE_MAX_BUFFER_BYTES), false, "tiny-lm fits 683 MiB buffer");
assert.equal(exceedsMaxBuffer(byId("hf-ternary-bonsai-2-27b"), MOBILE_MAX_BUFFER_BYTES), true, "27B exceeds 683 MiB buffer");

}
