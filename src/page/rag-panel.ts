// src/page/rag-panel.ts (T928.2): local document attachment (.md/.txt/code), chunking & embedding
// progress indicator, document removal chips, and collapsible RAG citation card renderer.

export type RagSearchMode = "vector" | "hybrid" | "hybrid_rerank";

export interface RagChunk {
  docId: string;
  filename: string;
  chunkIndex: number;
  text: string;
  vector: Float32Array;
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

export function splitChunks(text: string, chunkSize = 400, overlap = 80): string[] {
  const clean = text.trim();
  if (!clean) return [];
  const size = Math.max(32, chunkSize);
  const stepOverlap = Math.max(0, Math.min(overlap, size - 1));
  const out: string[] = [];
  let start = 0;
  while (start < clean.length) {
    const end = Math.min(clean.length, start + size);
    const piece = clean.slice(start, end).trim();
    if (piece) out.push(piece);
    if (end >= clean.length) break;
    start = Math.max(start + 1, end - stepOverlap);
  }
  return out;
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
    const pieces = splitChunks(text, options?.chunkSize ?? 400, options?.overlap ?? 80);
    pieces.forEach((piece, idx) => {
      this.chunks.push({
        docId,
        filename,
        chunkIndex: idx,
        text: piece,
        vector: embedLightweight(piece),
      });
      options?.onProgress?.(idx + 1, pieces.length);
    });
    return { docId, filename, chunkCount: pieces.length };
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
    }));
  }
}

export const localRagStore = new LocalRagStore();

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

/** T928.2.3: render XSS-safe collapsible citation chunks and similarity scores */
export function renderRagCitationsCard(citations: readonly RagCitation[]): string {
  if (!citations.length) return "";
  const items = citations
    .map(
      (cite) =>
        `<li class="rag-citation-item">` +
        `<div class="rag-citation-head"><strong>[${cite.index}] ${escapeRagHtml(cite.filename)}</strong>` +
        `<span class="rag-score">score ${cite.score.toFixed(2)}</span></div>` +
        `<pre class="rag-snippet">${escapeRagHtml(cite.snippet)}</pre>` +
        "</li>",
    )
    .join("");
  return [
    '<details class="rag-citations-card">',
    `  <summary>Referenced local chunks (${citations.length})</summary>`,
    `  <ol class="rag-citations-list">${items}</ol>`,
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

  const refreshList = () => {
    const docs = localRagStore.listDocuments();
    listEl.innerHTML = renderRagDocChips(docs);
    listEl.hidden = docs.length === 0;
    if (docs.length === 0) {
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
      citationsEl.innerHTML = renderRagCitationsCard(hits);
      citationsEl.hidden = false;
    });
  }
}
