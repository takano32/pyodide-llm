// src/page/rag-panel.ts (T928.2): local document attachment (.md/.txt/code), chunking & embedding
// progress indicator, document removal chips, and collapsible RAG citation card renderer.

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

function escapeHtml(text: string): string {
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
export class LocalRagStore {
  private chunks: RagChunk[] = [];
  private seq = 0;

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

  search(query: string, topK = 3): RagCitation[] {
    if (!this.chunks.length || !query.trim() || topK <= 0) return [];
    const qVec = embedLightweight(query);
    const scored = this.chunks.map((chunk) => ({ chunk, score: dot(qVec, chunk.vector) }));
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK).map((item, idx) => ({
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
        `<span class="rag-chip" data-doc-id="${escapeHtml(doc.docId)}">` +
        `<span class="rag-chip-name">${escapeHtml(doc.filename)}</span>` +
        `<span class="rag-chip-count">${doc.chunkCount} chunks</span>` +
        `<button type="button" class="rag-chip-remove" data-rag-remove="${escapeHtml(doc.docId)}" aria-label="Remove ${escapeHtml(doc.filename)}">×</button>` +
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
        `<div class="rag-citation-head"><strong>[${cite.index}] ${escapeHtml(cite.filename)}</strong>` +
        `<span class="rag-score">score ${cite.score.toFixed(2)}</span></div>` +
        `<pre class="rag-snippet">${escapeHtml(cite.snippet)}</pre>` +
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
