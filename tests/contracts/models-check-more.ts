// T775: second half of checks split from tests/contracts/models-check.ts
// T3157.4.1: pure catalog/license/needs/devices/tier contracts moved to
// tests/unit/test_models_and_memory_contracts_t3157.py. This file focuses on
// TS-side runtime behavior of filled(), listed(), weightsFor(), memoryWarning(),
// asksBefore(), writesJapanese(), requiredMemoryGb(), and exceedsMaxBuffer().
//
//   node tests/contracts/models-check.ts
import assert from "node:assert/strict";
import { UNASKED_BYTES, asksBefore, filled, writesJapanese, memoryWarning, weightsFor } from "../../src/models.ts";
import { MOBILE_MAX_BUFFER_BYTES, exceedsMaxBuffer, requiredMemoryGb } from "../../src/models/memory.ts";
import { listed, byId, seven, three } from "./models-shared.ts";

export async function runMore() {
  assert.equal(weightsFor(three, undefined, 8), undefined, "at the cap: the worker chooses (int8 on a 64-bit memory)");
  assert.equal(weightsFor(three, undefined, 4), "int6", "4 GB is told as it is");
  assert.equal(memoryWarning(three, 8), "", "3.9 GB on a device of 8 GB or more");
  assert.match(memoryWarning(seven, 8), /7B needs about 9,500 MB of memory, and this device has 8 GB or more: it may run out of memory\./);
  assert.match(memoryWarning(three, 4), /this device has 4 GB:/);

  // T132: a template's {date} is the visitor's day, and {prompt} what was typed (a {date} typed stays as it is)
  assert.equal(filled("Current date: {date}\n{prompt}", "a {date} b", new Date(2026, 8, 6)), "Current date: 2026-09-06\na {date} b");
  const llmJpTemplate = byId("hf-llm-jp-4-8b-instruct").template;
  assert.equal(typeof llmJpTemplate, "string");
  assert.equal(filled(llmJpTemplate ?? "", "x").includes("{"), false);

  // T127's review: a template's strftime_now() is written {date:format}, and is the day the prompt is sent
  assert.equal(filled("Today Date: {date:%d %b %Y}\n{prompt}", "{date}", new Date(2026, 8, 6)), "Today Date: 06 Sep 2026\n{date}");

  // T138: {prompt:trim} trims Python's str.strip() whitespace; {prompt} keeps it
  assert.equal(filled("USER: {prompt:trim} ASSISTANT:", "  x \n"), "USER: x ASSISTANT:");
  assert.equal(filled("[{prompt}]", "  x \n"), "[  x \n]");
  assert.equal(filled("[{prompt:trim}]", " $' "), "[$']");

  // T144: exact BMP code points of Python 3.14 str.isspace() (U+FEFF stays)
  const PYTHON_SPACE = new Set([0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001,
    0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000]);
  for (let code = 0; code < 0x10000; code++) {
    if (code >= 0xd800 && code < 0xe000) continue;
    const c = String.fromCharCode(code), got = filled("[{prompt:trim}]", `${c}${c}x${c}y${c}${c}`);
    assert.equal(got, PYTHON_SPACE.has(code) ? `[x${c}y]` : `[${c}${c}x${c}y${c}${c}]`, `U+${code.toString(16).padStart(4, "0")}`);
  }
  assert.equal(filled("{date:%B %d, %Y (%A) %m/%y %%}", "", new Date(2026, 8, 26)), "September 26, 2026 (Saturday) 09/26 %");
  for (const typed of ["cost $$5", "a $& b", "x $` y", "y $' z"]) {
    assert.equal(filled("<u>{prompt}</u>", typed), `<u>${typed}</u>`, "what was typed goes in as it is, $ and all");
  }

  // Runtime redistribution label formatting in listed() (T132/T136)
  const lineOf = (repo: string) => listed.find((line) => line.repo === repo)?.names ?? [];
  assert.deepEqual(lineOf("bartowski/SmolLM2-135M-Instruct-GGUF"), [
    "HuggingFaceTB SmolLM2 135M Instruct (Q5_K_M) (GGUF)",
    "HuggingFaceTB SmolLM2 135M Instruct (Q6_K) (GGUF)",
    "Hugging Face SmolLM2 135M Instruct (GGUF)",
    "Hugging Face SmolLM2 135M Instruct (Q4_K_M) (GGUF)",
  ]);
  assert.deepEqual(lineOf("unsloth/Llama-3.2-1B-Instruct"), [
    "Meta Llama 3.2 1B Instruct (Q2_K) (copy)",
    "Meta Llama 3.2 1B Instruct (IQ4_XS) (copy)",
    "Meta Llama 3.2 1B Instruct (Q4_K_S) (copy)",
    "Meta Llama 3.2 1B Instruct (Q4_0) (copy)",
    "Meta Llama 3.2 1B Instruct (Q4_K_M) (copy)",
    "Meta Llama 3.2 1B Instruct (Q5_K_M) (copy)",
    "Meta Llama Guard 3 1B (Q4_K_S) (copy)",
    "Meta Llama Guard 3 1B (Q4_K_M) (copy)",
    "Meta Llama 3.2 1B Instruct (Q6_K) (copy)",
    "Meta Llama 3.2 1B Instruct (copy)",
  ]);
  assert.ok(lineOf("meta-llama/Llama-3.2-1B-Instruct").includes("Meta Llama 3.2 1B Instruct"), "the original's line has the plain name");

  // TS helper behavior for asksBefore(), writesJapanese(), requiredMemoryGb(), exceedsMaxBuffer()
  assert.equal(UNASKED_BYTES, 500e6);
  assert.deepEqual([{}, { download: 0 }, { download: 500e6 }, { download: 500e6 + 1 }, { download: 9e9 }].map(asksBefore),
    [false, false, false, true, true]);
  assert.equal(writesJapanese({ japanese: true }), true);
  assert.equal(writesJapanese({ japanese: false }), false);
  assert.equal(requiredMemoryGb(byId("tiny-lm")), 4);
  assert.equal(requiredMemoryGb(byId("hf-ternary-bonsai-2-27b")), 16);
  assert.equal(exceedsMaxBuffer(byId("tiny-lm"), MOBILE_MAX_BUFFER_BYTES), false, "tiny-lm fits 683 MiB buffer");
  assert.equal(exceedsMaxBuffer(byId("hf-ternary-bonsai-2-27b"), MOBILE_MAX_BUFFER_BYTES), true, "27B exceeds 683 MiB buffer");
}
