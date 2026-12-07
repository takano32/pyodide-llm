// tests/contracts/hf-links-check.ts (T875.1): Unit & contract tests for scripts/check_hf_links.ts
// using mocked fetch responses (no network access required).
//
//   node tests/contracts/hf-links-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { CATALOG_PATH, checkHfTargets, collectHfTargets, formatMarkdownSummary } from "../../scripts/check_hf_links.ts";
import type { CatalogEntry } from "../../scripts/check_hf_links.ts";

// 1. Real catalog target extraction & deduplication
const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as { models: CatalogEntry[] };
const realTargets = collectHfTargets(catalog.models);
assert.ok(realTargets.length >= 200, `expected >= 200 unique HF targets, got ${realTargets.length}`);
assert.ok(realTargets.every((t) => t.url.startsWith("https://huggingface.co/") && t.modelIds.length > 0));

// 2. Synthetic collection + deduplication across weights / config / tokenizer / vocabulary / mmproj
const sample: CatalogEntry[] = [
  {
    id: "m1",
    hf: {
      repo: "org/repo-a",
      revision: "rev1",
      weights: ["a-00001.gguf", "a-00002.gguf"],
      vocabulary: { repo: "org/shared-vocab", revision: "vrev", tokenizer: "tokenizer.json" },
      mmproj: { repo: "org/repo-a", revision: "rev1", file: "mmproj.gguf" },
    },
  },
  {
    id: "m2",
    hf: {
      repo: "org/repo-b",
      revision: "rev2",
      weights: "model.safetensors",
      config: "config.json",
      tokenizer: "tokenizer.json",
      vocabulary: { repo: "org/shared-vocab", revision: "vrev" },
    },
  },
];
const targets = collectHfTargets(sample);
assert.equal(targets.length, 7, "shared vocabulary URL must be deduplicated");
const shared = targets.find((t) => t.repo === "org/shared-vocab");
assert.ok(shared);
assert.deepEqual(shared.modelIds, ["m1", "m2"]);

// 3. Status classification & retry behavior on mocked fetch
let flakyCalls = 0;
const mockFetch = (async (input: string | URL | Request): Promise<Response> => {
  const url = String(input);
  if (url.includes("a-00001")) return new Response(null, { status: 302 });
  if (url.includes("a-00002")) return new Response(null, { status: 403, headers: { "x-error-code": "GatedRepo" } });
  if (url.endsWith("/model.safetensors")) return new Response(null, { status: 404 });
  if (url.endsWith("/model.safetensors.index.json")) return new Response(null, { status: 200 });
  if (url.includes("mmproj")) return new Response(null, { status: 404 });
  if (url.includes("config.json")) {
    flakyCalls++;
    return new Response(null, { status: flakyCalls === 1 ? 429 : 200 });
  }
  return new Response(null, { status: 200 });
}) as typeof fetch;

const outcomes = await checkHfTargets(targets, { concurrency: 4, retries: 2, fetchImpl: mockFetch });
assert.equal(outcomes.length, 7);
assert.equal(outcomes.filter((o) => o.ok).length, 5);
assert.equal(outcomes.find((o) => o.target.file === "a-00002.gguf")?.category, "gated");
assert.equal(outcomes.find((o) => o.target.file === "mmproj.gguf")?.category, "missing");
assert.equal(flakyCalls, 2, "429 should retry and succeed on second attempt");

const md = formatMarkdownSummary(outcomes);
assert.ok(md.includes("GatedRepo") && md.includes("mmproj.gguf"));

console.log(`hf-links-check: ok (${realTargets.length} real HF targets collected, status & retry logic verified)`);
