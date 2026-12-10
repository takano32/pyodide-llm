// tests/contracts/rag-panel-check.ts (T928.3.3): verify end-to-end local document attachment ->
// chunking -> query -> XSS-safe citation card rendering, document removal, and index.html DOM hooks.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

import {
  LocalRagStore,
  renderRagCitationsCard,
  renderRagDocChips,
} from "../../src/page/rag-panel.ts";

// 1. Attach two documents with progress tracking
const store = new LocalRagStore();
const ticks: [number, number][] = [];
const docA = store.addDocument(
  "architecture.md",
  "WebGPU compute shaders run int8 GEMV directly in the browser without a backend server.",
  { onProgress: (done, total) => ticks.push([done, total]) },
);
const docB = store.addDocument(
  "notes.txt",
  "Sourdough bread fermentation requires flour, water, salt, and wild yeast starter.",
);

assert.equal(docA.chunkCount, 1);
assert.equal(docB.chunkCount, 1);
assert.deepEqual(ticks, [[1, 1]]);
assert.equal(store.listDocuments().length, 2);

// 2. Query retrieves the relevant document first
const hits = store.search("WebGPU int8 GEMV shaders", 2);
assert.equal(hits.length, 2);
assert.equal(hits[0].filename, "architecture.md");
assert.ok(hits[0].score >= hits[1].score);

// 3. Render collapsible citation card and verify XSS escaping
const card = renderRagCitationsCard([
  {
    index: 1,
    docId: docA.docId,
    filename: "<script>evil.md</script>",
    chunkIndex: 0,
    score: 0.9123,
    snippet: "<img src=x onerror=alert(1)>",
  },
]);
assert.ok(card.includes('<details class="rag-citations-card">'));
assert.ok(card.includes("score 0.91"));
assert.ok(!card.includes("<script>"));
assert.ok(!card.includes("<img"));
assert.ok(card.includes("&lt;script&gt;evil.md&lt;/script&gt;"));

// 4. Document chip rendering and removal
const chips = renderRagDocChips(store.listDocuments());
assert.ok(chips.includes("architecture.md"));
assert.ok(chips.includes(`data-rag-remove="${docA.docId}"`));

assert.equal(store.removeDocument(docA.docId), 1);
assert.equal(store.listDocuments().length, 1);

// 5. index.html contains all T928.2 DOM hooks
const html = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
for (const hook of [
  'id="rag-bar"',
  'id="rag-attach"',
  'id="rag-file"',
  'id="rag-progress"',
  'id="rag-doc-list"',
  'id="rag-citations"',
]) {
  assert.ok(html.includes(hook), `index.html missing ${hook}`);
}

// 6. T963.2.3: Verify vector, hybrid, and hybrid_rerank search modes
store.addDocument("gpu.md", "WebGPU maxBufferSize 683 MiB on mobile Safari with Qwen3-1.7B.");
for (const mode of ["vector", "hybrid", "hybrid_rerank"] as const) {
  store.setMode(mode);
  assert.equal(store.getMode(), mode);
  const modeHits = store.search("Qwen3-1.7B maxBufferSize", 2);
  assert.equal(modeHits[0].filename, "gpu.md", `mode ${mode} must rank gpu.md first`);
}

console.log("rag-panel-check OK");
