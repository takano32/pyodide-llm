import assert from "node:assert/strict";
import { describe, it } from "vitest";
import { LICENSES, MODELS, NOTICES, entryOf } from "../../src/models.ts";

describe("T3023 new catalog models audit", () => {
  const newIds = [
    "hf-lfm2.5-1.2b-thinking",
    "hf-mistral-nemo-instruct-2407-q4",
    "hf-qwen2.5-14b-instruct-q4",
    "hf-gemma-2-27b-q2",
  ];

  it("registers all 4 new models with valid licenses, notices, and 40-char revisions", () => {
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
    assert.ok(NOTICES["google/gemma-2-27b-it"]);
    assert.equal(MODELS.length >= 254, true);
  });

  it("sets thinking budget for LFM2.5 1.2B Thinking", () => {
    const lfmThink = entryOf("hf-lfm2.5-1.2b-thinking");
    assert.equal(lfmThink?.thinks, true);
    assert.equal(lfmThink?.generation.thinking, 3584);
  });
});
