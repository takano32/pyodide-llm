import assert from "node:assert/strict";
import { describe, it } from "vitest";
import { LICENSES, MODELS, NOTICES, entryOf } from "../../src/models.ts";

describe("T3022 new catalog models audit", () => {
  const newIds = [
    "hf-gemma-4-31b-iq2",
    "hf-gemma-2-9b",
    "hf-qwen2.5-coder-14b-instruct-q4",
    "hf-qwen3-swallow-30b-a3b-iq3-thinking",
    "hf-qwen3-swallow-30b-a3b-iq3",
  ];

  it("registers all 5 new models with valid licenses, notices, and 40-char revisions", () => {
    for (const id of newIds) {
      const entry = entryOf(id);
      assert.ok(entry, `Missing entry: ${id}`);
      assert.ok(entry.hf, `Missing hf block: ${id}`);
      assert.match(entry.hf.revision, /^[0-9a-f]{40}$/, `${id} revision`);
      assert.ok(LICENSES[entry.hf.repo], `Missing license for ${entry.hf.repo}`);
      if (entry.hf.vocabulary) {
        assert.match(entry.hf.vocabulary.revision, /^[0-9a-f]{40}$/, `${id} vocab revision`);
        assert.ok(LICENSES[entry.hf.vocabulary.repo], `Missing license for ${entry.hf.vocabulary.repo}`);
      }
      if (entry.original) {
        assert.ok(LICENSES[entry.original], `Missing license for ${entry.original}`);
      }
    }
    assert.ok(NOTICES["google/gemma-2-9b-it"]);
    assert.equal(MODELS.length >= 250, true);
  });

  it("keeps symmetric shares and thinking budgets for Qwen3 Swallow 30B-A3B", () => {
    const think = entryOf("hf-qwen3-swallow-30b-a3b-iq3-thinking");
    const noThink = entryOf("hf-qwen3-swallow-30b-a3b-iq3");
    assert.deepEqual(think?.shares, [
      "hf-qwen3-swallow-30b-a3b-iq3-thinking",
      "hf-qwen3-swallow-30b-a3b-iq3",
    ]);
    assert.deepEqual(noThink?.shares, [
      "hf-qwen3-swallow-30b-a3b-iq3-thinking",
      "hf-qwen3-swallow-30b-a3b-iq3",
    ]);
    assert.equal(think?.thinks, true);
    assert.equal(think?.generation.thinking, 3584);
    assert.equal(noThink?.thinks, undefined);
  });
});
