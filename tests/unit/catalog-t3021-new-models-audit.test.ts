import assert from "node:assert/strict";
import { describe, it } from "vitest";
import { LICENSES, MODELS, entryOf } from "../../src/models.ts";

describe("T3021 new catalog models audit", () => {
  const newIds = [
    "hf-lfm3-1.7b-thinking",
    "hf-lfm3-1.7b",
    "hf-phi-4-mini-reasoning",
    "hf-qwen3-30b-a3b-instruct-2507-q2",
    "hf-qwen3-30b-a3b-thinking-2507-q2",
    "hf-qwen3-coder-30b-a3b-q2",
    "hf-granite-4.2-30b-q2-thinking",
    "hf-granite-4.2-30b-q2",
  ];

  it("registers all 8 new models with valid licenses and 40-char revisions", () => {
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
    assert.equal(MODELS.length >= 245, true);
  });

  it("keeps symmetric shares and thinking budgets", () => {
    const lfm3Think = entryOf("hf-lfm3-1.7b-thinking");
    const lfm3NoThink = entryOf("hf-lfm3-1.7b");
    assert.deepEqual(lfm3Think?.shares, ["hf-lfm3-1.7b-thinking", "hf-lfm3-1.7b"]);
    assert.deepEqual(lfm3NoThink?.shares, ["hf-lfm3-1.7b-thinking", "hf-lfm3-1.7b"]);
    assert.equal(lfm3Think?.thinks, true);
    assert.equal(lfm3Think?.generation.thinking, 3584);
    assert.equal(lfm3NoThink?.thinks, undefined);

    const phi4r = entryOf("hf-phi-4-mini-reasoning");
    assert.equal(phi4r?.thinks, true);
    assert.equal(phi4r?.generation.thinking, 3584);

    const g30Think = entryOf("hf-granite-4.2-30b-q2-thinking");
    const g30NoThink = entryOf("hf-granite-4.2-30b-q2");
    assert.deepEqual(g30Think?.shares, ["hf-granite-4.2-30b-q2-thinking", "hf-granite-4.2-30b-q2"]);
    assert.deepEqual(g30NoThink?.shares, ["hf-granite-4.2-30b-q2-thinking", "hf-granite-4.2-30b-q2"]);
    assert.equal(g30Think?.thinks, true);
    assert.equal(g30Think?.generation.thinking, 3584);
    assert.equal(g30NoThink?.thinks, undefined);
  });
});
