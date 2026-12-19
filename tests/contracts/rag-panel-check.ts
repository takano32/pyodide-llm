// tests/contracts/rag-panel-check.ts (T928.3.3, T1265): verify end-to-end local document attachment ->
// line-tracked chunking -> query -> XSS-safe citation card & click preview rendering,
// mobile narrow-viewport CSS guards, document removal, and index.html DOM hooks.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

import {
  LocalRagStore,
  formatCitationLineRange,
  renderRagCitationPreview,
  renderRagCitationsCard,
  renderRagDocChips,
  splitChunksWithLines,
} from "../../src/page/rag-panel.ts";

// 1. Attach two documents with progress tracking & 1-based line numbers
const store = new LocalRagStore();
const ticks: [number, number][] = [];
const docA = store.addDocument(
  "architecture.md",
  "Line 1: Intro\nLine 2: WebGPU compute shaders run int8 GEMV directly in the browser without a backend server.\nLine 3: Zero server calls.",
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

// 2. Query retrieves the relevant document first with line numbers
const hits = store.search("WebGPU int8 GEMV shaders", 2);
assert.equal(hits.length, 2);
assert.equal(hits[0].filename, "architecture.md");
assert.equal(hits[0].startLine, 1);
assert.equal(hits[0].endLine, 3);
assert.ok(hits[0].score >= hits[1].score);

// 3. Multi-chunk line span calculation & formatting (T1265)
const multiline = Array.from({ length: 12 }, (_, i) => `Line ${i + 1}: chunk payload text`).join("\n");
const spans = splitChunksWithLines(multiline, 90, 20);
assert.ok(spans.length >= 3);
assert.equal(spans[0].startLine, 1);
assert.ok(spans[spans.length - 1].endLine === 12);
assert.equal(formatCitationLineRange({ startLine: 1, endLine: 5 }), "L1–L5");
assert.equal(formatCitationLineRange({ startLine: 4, endLine: 4 }), "L4");
assert.equal(formatCitationLineRange({}), "");

// 4. Render collapsible citation card + interactive preview and verify XSS escaping
const xssCite = {
  index: 1,
  docId: docA.docId,
  filename: "<script>evil.md</script>",
  chunkIndex: 0,
  score: 0.9123,
  snippet: "<img src=x onerror=alert(1)>",
  startLine: 2,
  endLine: 6,
};
const card = renderRagCitationsCard([xssCite]);
assert.ok(card.includes('<details class="rag-citations-card">'));
assert.ok(card.includes('class="rag-citation-toggle"'));
assert.ok(card.includes('aria-expanded="false"'));
assert.ok(card.includes('class="rag-citation-preview"'));
assert.ok(card.includes("L2–L6"));
assert.ok(card.includes("score 0.91"));
assert.ok(!card.includes("<script>"));
assert.ok(!card.includes("<img"));
assert.ok(card.includes("&lt;script&gt;evil.md&lt;/script&gt;"));

const previewHtml = renderRagCitationPreview(xssCite);
assert.ok(previewHtml.includes("L2–L6"));
assert.ok(previewHtml.includes("chunk #1"));
assert.ok(previewHtml.includes('data-rag-preview-close="1"'));
assert.ok(previewHtml.includes('class="rag-preview-body"'));
assert.ok(!previewHtml.includes("<script>"));
assert.ok(!previewHtml.includes("<img"));

// 5. Document chip rendering and removal
const chips = renderRagDocChips(store.listDocuments());
assert.ok(chips.includes("architecture.md"));
assert.ok(chips.includes(`data-rag-remove="${docA.docId}"`));

assert.equal(store.removeDocument(docA.docId), 1);
assert.equal(store.listDocuments().length, 1);

// 6. index.html contains all T928.2 DOM hooks and chat.css contains T1265 mobile-safe citation preview styles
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

const css = readProductionChatCssBundle();
assert.match(css, /\.rag-citation-toggle\b[^}]*min-height:\s*36px/, "citation toggle must have >=36px mobile touch height");
assert.match(css, /\.rag-preview-close\b[^}]*min-width:\s*36px/, "preview close button must have >=36px mobile touch width");
assert.match(css, /\.rag-citations-card\b[^}]*overflow-x:\s*hidden/, "citation card must prevent horizontal overflow");
assert.match(css, /\.rag-preview-body\b[^}]*overflow-wrap|word-break:\s*break-word/, "preview body must wrap long tokens");

// 7. T963.2.3: Verify vector, hybrid, and hybrid_rerank search modes
store.addDocument("gpu.md", "WebGPU maxBufferSize 683 MiB on mobile Safari with Qwen3-1.7B.");
for (const mode of ["vector", "hybrid", "hybrid_rerank"] as const) {
  store.setMode(mode);
  assert.equal(store.getMode(), mode);
  const modeHits = store.search("Qwen3-1.7B maxBufferSize", 2);
  assert.equal(modeHits[0].filename, "gpu.md", `mode ${mode} must rank gpu.md first`);
}

console.log("rag-panel-check OK");
