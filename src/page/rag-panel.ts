// src/page/rag-panel.ts (T928.2, T1265): local document attachment (.md/.txt/code), chunking & embedding
// progress indicator, document removal chips, line-numbered citation cards, and interactive mobile-safe chunk preview.

export type RagSearchMode = "vector" | "hybrid" | "hybrid_rerank";

export interface RagChunk {
  docId: string;
  filename: string;
  chunkIndex: number;
  text: string;
  vector: Float32Array;
  startLine?: number;
  endLine?: number;
}

export interface RagDocumentSummary {
  docId: string;
  filename: string;
  chunkCount: number;
}

export interface RagCitation {
  index: number;
  docId: string;
  filename: string;
  chunkIndex: number;
  score: number;
  snippet: string;
  startLine?: number;
  endLine?: number;
}

export interface ChunkSpan {
  text: string;
  startLine: number;
  endLine: number;
}

const DEFAULT_DIM = 128;

function escapeRagHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fnv1a(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function embedLightweight(text: string, dim = DEFAULT_DIM): Float32Array {
  const vec = new Float32Array(dim);
  const lower = text.toLowerCase().trim();
  if (!lower) return vec;
  const words = lower.match(/[a-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]/g) ?? [];
  for (const w of words) {
    const h = fnv1a(`w:${w}`);
    vec[h % dim] += (h & 1) === 0 ? 2 : -2;
  }
  const compact = lower.replace(/\s+/g, " ");
  for (let i = 0; i + 2 <= compact.length; i += 1) {
    const gram = compact.slice(i, i + 2);
    if (gram.trim()) {
      const h = fnv1a(`g2:${gram}`);
      vec[h % dim] += (h & 1) === 0 ? 1 : -1;
    }
  }
  let normSq = 0;
  for (let i = 0; i < dim; i += 1) normSq += vec[i] * vec[i];
  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    for (let i = 0; i < dim; i += 1) vec[i] /= norm;
  }
  return vec;
}

function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) sum += a[i] * b[i];
  return sum;
}

function countNewlinesBefore(text: string, offset: number): number {
  let lines = 1;
  const limit = Math.min(offset, text.length);
  for (let i = 0; i < limit; i += 1) {
    if (text.charCodeAt(i) === 10) lines += 1;
  }
  return lines;
}

export function splitChunksWithLines(text: string, chunkSize = 400, overlap = 80): ChunkSpan[] {
  if (!text.trim()) return [];
  const size = Math.max(32, chunkSize);
  const stepOverlap = Math.max(0, Math.min(overlap, size - 1));
  const out: ChunkSpan[] = [];
  let start = 0;
  while (start < text.length) {
    const end = Math.min(text.length, start + size);
    const raw = text.slice(start, end);
    const piece = raw.trim();
    if (piece) {
      const leadTrim = raw.length - raw.trimStart().length;
      const trailTrim = raw.length - raw.trimEnd().length;
      const pieceStart = start + leadTrim;
      const pieceEnd = Math.max(pieceStart, end - trailTrim - 1);
      out.push({
        text: piece,
        startLine: countNewlinesBefore(text, pieceStart),
        endLine: countNewlinesBefore(text, pieceEnd),
      });
    }
    if (end >= text.length) break;
    start = Math.max(start + 1, end - stepOverlap);
  }
  return out;
}

export function splitChunks(text: string, chunkSize = 400, overlap = 80): string[] {
  return splitChunksWithLines(text, chunkSize, overlap).map((span) => span.text);
}

/** In-browser local document RAG store for UI attachment, indexing progress, and citation preview */
function tokenizeHybridJs(text: string): string[] {
  const lower = text.toLowerCase();
  const out: string[] = [];
  for (const m of lower.matchAll(/[a-z0-9][a-z0-9_.-]*/g)) {
    const tok = m[0].replace(/^[._-]+|[._-]+$/g, "");
    if (tok) out.push(tok);
  }
  for (const m of lower.matchAll(/[\u3040-\u30ff\u3400-\u9fff]+/g)) {
    const run = m[0];
    if (run.length === 1) {
      out.push(run);
    } else {
      for (let i = 0; i < run.length - 1; i += 1) out.push(run.slice(i, i + 2));
      for (const ch of run) out.push(ch);
    }
  }
  return out;
}

export class LocalRagStore {
  private chunks: RagChunk[] = [];
  private seq = 0;
  private mode: RagSearchMode = "hybrid";

  setMode(mode: RagSearchMode): void {
    this.mode = mode;
  }

  getMode(): RagSearchMode {
    return this.mode;
  }

  addDocument(
    filename: string,
    text: string,
    options?: {
      chunkSize?: number;
      overlap?: number;
      onProgress?: (done: number, total: number) => void;
    },
  ): RagDocumentSummary {
    const docId = `doc_${++this.seq}`;
    const spans = splitChunksWithLines(text, options?.chunkSize ?? 400, options?.overlap ?? 80);
    spans.forEach((span, idx) => {
      this.chunks.push({
        docId,
        filename,
        chunkIndex: idx,
        text: span.text,
        vector: embedLightweight(span.text),
        startLine: span.startLine,
        endLine: span.endLine,
      });
      options?.onProgress?.(idx + 1, spans.length);
    });
    return { docId, filename, chunkCount: spans.length };
  }

  removeDocument(docId: string): number {
    const before = this.chunks.length;
    this.chunks = this.chunks.filter((chunk) => chunk.docId !== docId);
    return before - this.chunks.length;
  }

  listDocuments(): RagDocumentSummary[] {
    const map = new Map<string, RagDocumentSummary>();
    for (const chunk of this.chunks) {
      const entry = map.get(chunk.docId);
      if (entry) entry.chunkCount += 1;
      else map.set(chunk.docId, { docId: chunk.docId, filename: chunk.filename, chunkCount: 1 });
    }
    return [...map.values()];
  }

  search(query: string, topK = 3, modeOverride?: RagSearchMode): RagCitation[] {
    if (!this.chunks.length || !query.trim() || topK <= 0) return [];
    const activeMode = modeOverride ?? this.mode;
    const qVec = embedLightweight(query);
    const vecRanked = this.chunks
      .map((chunk, idx) => ({ idx, chunk, score: dot(qVec, chunk.vector) }))
      .sort((a, b) => b.score - a.score);

    let ordered: Array<{ chunk: RagChunk; score: number }>;
    if (activeMode === "vector") {
      ordered = vecRanked;
    } else {
      const qToks = [...new Set(tokenizeHybridJs(query))];
      const docToks = this.chunks.map((c) => tokenizeHybridJs(c.text));
      const df = new Map<string, number>();
      let totalLen = 0;
      for (const toks of docToks) {
        totalLen += toks.length;
        for (const t of new Set(toks)) df.set(t, (df.get(t) ?? 0) + 1);
      }
      const avgDl = Math.max(totalLen / Math.max(1, docToks.length), 1);
      const nDocs = this.chunks.length;
      const bm25Ranked = this.chunks
        .map((chunk, idx) => {
          const toks = docToks[idx] ?? [];
          const tf = new Map<string, number>();
          for (const t of toks) tf.set(t, (tf.get(t) ?? 0) + 1);
          let score = 0;
          for (const qt of qToks) {
            const f = tf.get(qt) ?? 0;
            if (f <= 0) continue;
            const d = df.get(qt) ?? 0;
            const idf = Math.log(1 + (nDocs - d + 0.5) / (d + 0.5));
            const denom = f + 1.5 * (1 - 0.75 + 0.75 * (toks.length / avgDl));
            score += (idf * f * 2.5) / Math.max(denom, 1e-9);
          }
          return { idx, chunk, score };
        })
        .sort((a, b) => b.score - a.score);

      const rrfScores = new Map<number, number>();
      const k = 60;
      bm25Ranked.forEach((item, rank) => {
        if (item.score > 0) rrfScores.set(item.idx, (rrfScores.get(item.idx) ?? 0) + 0.5 / (k + rank + 1));
      });
      vecRanked.forEach((item, rank) => {
        rrfScores.set(item.idx, (rrfScores.get(item.idx) ?? 0) + 0.5 / (k + rank + 1));
      });
      ordered = this.chunks
        .map((chunk, idx) => ({ chunk, score: rrfScores.get(idx) ?? 0 }))
        .sort((a, b) => b.score - a.score);

      if (activeMode === "hybrid_rerank") {
        const qLower = query.trim().toLowerCase();
        const pool = ordered.slice(0, Math.max(topK * 3, 10));
        ordered = pool
          .map(({ chunk }) => {
            const cLower = chunk.text.toLowerCase();
            const cSet = new Set(tokenizeHybridJs(cLower));
            const cov = qToks.length ? qToks.filter((t) => cSet.has(t)).length / qToks.length : 0;
            const phrase = cLower.includes(qLower) ? 2.0 : 0;
            const logit = -2.5 + 4.0 * cov + phrase;
            const prob = 1 / (1 + Math.exp(-logit));
            return { chunk, score: prob };
          })
          .sort((a, b) => b.score - a.score);
      }
    }

    return ordered.slice(0, topK).map((item, idx) => ({
      index: idx + 1,
      docId: item.chunk.docId,
      filename: item.chunk.filename,
      chunkIndex: item.chunk.chunkIndex,
      score: Math.round(item.score * 10000) / 10000,
      snippet: item.chunk.text,
      startLine: item.chunk.startLine,
      endLine: item.chunk.endLine,
    }));
  }
}

export const localRagStore = new LocalRagStore();

/** Format 1-based line range label (e.g. "L1–L5" or "L3") for citation cards & previews. */
export function formatCitationLineRange(cite: Pick<RagCitation, "startLine" | "endLine">): string {
  if (cite.startLine === undefined || cite.startLine <= 0) return "";
  if (cite.endLine === undefined || cite.endLine <= cite.startLine) {
    return `L${cite.startLine}`;
  }
  return `L${cite.startLine}–L${cite.endLine}`;
}

/** T928.2.2: render attached document chips with chunk count and remove buttons */
export function renderRagDocChips(docs: readonly RagDocumentSummary[]): string {
  return docs
    .map(
      (doc) =>
        `<span class="rag-chip" data-doc-id="${escapeRagHtml(doc.docId)}">` +
        `<span class="rag-chip-name">${escapeRagHtml(doc.filename)}</span>` +
        `<span class="rag-chip-count">${doc.chunkCount} chunks</span>` +
        `<button type="button" class="rag-chip-remove" data-rag-remove="${escapeRagHtml(doc.docId)}" aria-label="Remove ${escapeRagHtml(doc.filename)}">×</button>` +
        "</span>",
    )
    .join("");
}

/** T1265: render XSS-safe interactive source chunk preview (filename, line numbers, full body) */
export function renderRagCitationPreview(cite: RagCitation): string {
  const lineRange = formatCitationLineRange(cite);
  const lineMeta = lineRange ? `<span class="rag-line-badge">${escapeRagHtml(lineRange)}</span>` : "";
  return [
    `<div class="rag-preview-head">`,
    `  <div class="rag-preview-title"><strong>[${cite.index}] ${escapeRagHtml(cite.filename)}</strong>${lineMeta}<span class="rag-score">chunk #${cite.chunkIndex + 1} · score ${cite.score.toFixed(2)}</span></div>`,
    `  <button type="button" class="rag-preview-close" data-rag-preview-close="1" aria-label="Close citation preview">×</button>`,
    `</div>`,
    `<pre class="rag-preview-body">${escapeRagHtml(cite.snippet)}</pre>`,
  ].join("\n");
}

/** T928.2.3 & T1265: render XSS-safe collapsible citation cards with click-to-preview & line numbers */
export function renderRagCitationsCard(citations: readonly RagCitation[]): string {
  if (!citations.length) return "";
  const items = citations
    .map((cite, idx) => {
      const lineRange = formatCitationLineRange(cite);
      const lineBadge = lineRange ? `<span class="rag-line-badge">${escapeRagHtml(lineRange)}</span>` : "";
      return (
        `<li class="rag-citation-item">` +
        `<button type="button" class="rag-citation-toggle" data-rag-cite-idx="${idx}" aria-expanded="false">` +
        `<span class="rag-citation-head"><strong>[${cite.index}] ${escapeRagHtml(cite.filename)}</strong>` +
        `<span class="rag-citation-meta">${lineBadge}<span class="rag-score">score ${cite.score.toFixed(2)}</span></span></span>` +
        `</button>` +
        `<pre class="rag-snippet">${escapeRagHtml(cite.snippet)}</pre>` +
        "</li>"
      );
    })
    .join("");
  return [
    '<details class="rag-citations-card">',
    `  <summary>Referenced local chunks (${citations.length})</summary>`,
    `  <ol class="rag-citations-list">${items}</ol>`,
    '  <div class="rag-citation-preview" role="region" aria-label="Citation source preview" aria-live="polite" hidden></div>',
    "</details>",
  ].join("\n");
}

/** Mount local RAG attachment bar, progress indicator, document removal, and citation preview */
export function mountRagPanelUI(): void {
  const fileInput = document.getElementById("rag-file");
  const progressEl = document.getElementById("rag-progress");
  const listEl = document.getElementById("rag-doc-list");
  const citationsEl = document.getElementById("rag-citations");
  const composerEl = document.getElementById("composer");
  const promptEl = document.getElementById("prompt");

  if (!(fileInput instanceof HTMLInputElement) || !progressEl || !listEl || !citationsEl) {
    return;
  }

  let activeCitations: RagCitation[] = [];
  let selectedCiteIdx: number | null = null;

  // T963.2.3: Search mode switcher (Vector only / Hybrid BM25+Vector / Hybrid + Reranker)
  const ragBar = document.getElementById("rag-bar");
  if (ragBar && !document.getElementById("rag-search-mode")) {
    const modeSelect = document.createElement("select");
    modeSelect.id = "rag-search-mode";
    modeSelect.className = "rag-search-mode";
    modeSelect.setAttribute("aria-label", "RAG search mode");
    const opts: ReadonlyArray<[RagSearchMode, string]> = [
      ["vector", "Vector only"],
      ["hybrid", "Hybrid (BM25+Vector)"],
      ["hybrid_rerank", "Hybrid + Reranker"],
    ];
    for (const [val, label] of opts) {
      const o = document.createElement("option");
      o.value = val;
      o.textContent = label;
      if (val === localRagStore.getMode()) o.selected = true;
      modeSelect.appendChild(o);
    }
    modeSelect.addEventListener("change", () => {
      const v = modeSelect.value;
      if (v === "vector" || v === "hybrid" || v === "hybrid_rerank") {
        localRagStore.setMode(v);
      }
    });
    ragBar.appendChild(modeSelect);
  }

  const updateCitationPreview = (nextIdx: number | null) => {
    selectedCiteIdx = nextIdx;
    const previewEl = citationsEl.querySelector(".rag-citation-preview");
    const toggles = citationsEl.querySelectorAll(".rag-citation-toggle");
    toggles.forEach((btn) => {
      const idxAttr = btn.getAttribute("data-rag-cite-idx");
      const isSelected = nextIdx !== null && idxAttr === String(nextIdx);
      btn.setAttribute("aria-expanded", isSelected ? "true" : "false");
    });
    if (!(previewEl instanceof HTMLElement)) return;
    const cite = nextIdx !== null ? activeCitations[nextIdx] : undefined;
    if (!cite) {
      previewEl.hidden = true;
      previewEl.innerHTML = "";
      return;
    }
    previewEl.innerHTML = renderRagCitationPreview(cite);
    previewEl.hidden = false;
  };

  citationsEl.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof globalThis.Element)) return;
    if (target.closest("[data-rag-preview-close]")) {
      updateCitationPreview(null);
      return;
    }
    const toggle = target.closest(".rag-citation-toggle");
    if (!toggle) return;
    const rawIdx = toggle.getAttribute("data-rag-cite-idx");
    if (rawIdx === null) return;
    const parsed = Number.parseInt(rawIdx, 10);
    if (!Number.isFinite(parsed)) return;
    updateCitationPreview(selectedCiteIdx === parsed ? null : parsed);
  });

  citationsEl.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && selectedCiteIdx !== null) {
      updateCitationPreview(null);
    }
  });

  const refreshList = () => {
    const docs = localRagStore.listDocuments();
    listEl.innerHTML = renderRagDocChips(docs);
    listEl.hidden = docs.length === 0;
    if (docs.length === 0) {
      activeCitations = [];
      selectedCiteIdx = null;
      citationsEl.hidden = true;
      citationsEl.innerHTML = "";
    }
  };

  fileInput.addEventListener("change", async () => {
    const files = fileInput.files;
    if (!files || files.length === 0) return;
    for (let i = 0; i < files.length; i += 1) {
      const file = files.item(i);
      if (!file) continue;
      progressEl.hidden = false;
      progressEl.textContent = `Indexing ${file.name}...`;
      const text = await file.text();
      localRagStore.addDocument(file.name, text, {
        onProgress: (done, total) => {
          progressEl.textContent = `Indexing ${file.name} (${done}/${total} chunks)`;
        },
      });
    }
    progressEl.hidden = true;
    progressEl.textContent = "";
    fileInput.value = "";
    refreshList();
  });

  listEl.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement)) return;
    const docId = target.getAttribute("data-rag-remove");
    if (!docId) return;
    localRagStore.removeDocument(docId);
    refreshList();
  });

  if (composerEl && promptEl instanceof HTMLTextAreaElement) {
    composerEl.addEventListener("submit", () => {
      if (localRagStore.listDocuments().length === 0) return;
      const hits = localRagStore.search(promptEl.value, 3);
      if (!hits.length) return;
      activeCitations = hits;
      selectedCiteIdx = null;
      citationsEl.innerHTML = renderRagCitationsCard(hits);
      citationsEl.hidden = false;
    });
  }
}
