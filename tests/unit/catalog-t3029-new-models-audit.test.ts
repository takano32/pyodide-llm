import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, it } from 'vitest';

const CATALOG = JSON.parse(readFileSync('catalog/models.json', 'utf8'));
const NEW_IDS = [
  "hf-gemma-4-12b-qat-q4",
  "hf-gemma-4-12b-q4",
  "hf-gemma-4-12b",
  "hf-gemma-4-26b-a4b-iq2",
  "hf-gemma-4-26b-a4b-q2",
  "hf-gemma-4-26b-a4b-iq4",
  "hf-lfm3-1.7b-q4",
  "hf-lfm3-1.7b-q8",
  "hf-lfm3-audio-2b-q4",
  "hf-lfm3-audio-2b",
  "hf-lfm3-omni-2b-q4",
  "hf-lfm3-omni-2b",
  "hf-lfm3-vl-2b-q4",
  "hf-lfm3-vl-2b",
  "hf-lfm2.5-vl-450m-q4",
  "hf-lfm2.5-vl-450m",
  "hf-lfm2.5-vl-1.6b-q4",
  "hf-lfm2.5-vl-1.6b",
  "hf-lfm2.5-vl-3b-q4",
  "hf-lfm2.5-vl-3b",
  "hf-lfm2.5-audio-1.5b-jp-q4",
  "hf-lfm2.5-audio-1.5b-jp",
  "hf-lfm2.5-audio-1.5b-q4",
  "hf-lfm2.5-audio-1.5b",
  "hf-gemma-3-12b-qat-q2",
  "hf-deepseek-r1-qwen-14b-q2",
  "hf-qwen2.5-coder-14b-instruct-q2"
];

describe('T3029 new Hugging Face GGUF models audit', () => {
  it('registers all 27 verified T3029 models with valid HF GGUF weights and licenses', () => {
    const byId = new Map<string, Record<string, unknown>>(
      CATALOG.models.map((m: Record<string, unknown>) => [String(m.id), m]),
    );
    for (const id of NEW_IDS) {
      const entry = byId.get(id);
      assert.ok(entry, `missing model ${id}`);
      const hf = entry.hf as { repo: string; weights: string; revision: string };
      assert.ok(hf.weights.endsWith('.gguf'), `${id} must use GGUF weights`);
      assert.ok(hf.revision.length >= 7, `${id} must pin revision`);
      assert.ok(CATALOG.licenses[hf.repo], `${id} repo ${hf.repo} must have license entry`);
    }
  });
});
