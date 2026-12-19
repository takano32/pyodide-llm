// src/page/rag-panel.ts (T928.2, T1265, T3157.1.2): thin DOM glue for local RAG attachment,
// chunk preview, and citation cards. Python SSOT: src/python/ui/rag_panel.py.
import { getDomElement, type DomId } from "./dom-registry.ts";

export type RagSearchMode = "vector" | "hybrid" | "hybrid_rerank";
export type PdfIngestMode = "auto" | "rag" | "vision";
export const PDF_SCAN_MIN_CHARS_PER_PAGE = 24;

export interface PdfIngestDecision {
  selectedMode: "rag" | "vision";
  recommendedMode: "rag" | "vision";
  isScanned: boolean;
  nonWsChars: number;
  charsPerPage: number;
  needsVisionModel: boolean;
  message: string;
}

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
  estimatedTokens?: number;
  byteSize?: number;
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

export type RagDocListKeyAction =
  | { handled: false; action: "none" }
  | { handled: true; action: "focus"; targetIndex: number }
  | { handled: true; action: "remove"; targetIndex: number };

export interface RagWorkerSearchRequest {
  type: "rag_search";
  requestId: string;
  query: string;
  topK: number;
  mode: RagSearchMode;
}

export interface RagWorkerSearchResponse {
  type: "rag_search_result";
  requestId: string;
  citations?: RagCitation[];
  error?: string;
}

export interface RagWorkerTransport {
  postMessage(message: RagWorkerSearchRequest): void;
  addEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
  removeEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
}

const DEFAULT_DIM = 128;
let workerReqSeq = 0;

/** T1258: Return true when a file is a PDF by MIME type or .pdf extension. */
export function isPdfFile(file: { name?: string; type?: string }): boolean {
  if ((file.type ?? "").trim().toLowerCase() === "application/pdf") return true;
  return (file.name ?? "").trim().toLowerCase().endsWith(".pdf");
}

function unescapePdf(raw: string, expandControls: boolean): string {
  const base = raw.replaceAll("\\(", "(").replaceAll("\\)", ")").replaceAll("\\\\", "\\");
  return expandControls ? base.replaceAll("\\n", "\n").replaceAll("\\r", " ").replaceAll("\\t", " ") : base;
}

/** T1258: Lightweight zero-dependency PDF literal text extractor for scan vs text detection. */
export function extractPdfPlainText(rawBytes: Uint8Array): { text: string; pageCount: number } {
  const latin = new TextDecoder("latin1").decode(rawBytes);
  const pageCount = Math.max(1, latin.match(/\/Type\s*\/Page\b(?!s)/g)?.length ?? 1);
  const chunks: string[] = [];
  for (const m of latin.matchAll(/\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj/g)) {
    const s = unescapePdf(m[1] ?? "", true).trim();
    if (s) chunks.push(s);
  }
  for (const m of latin.matchAll(/\[([^\]]+)\]\s*TJ/g)) {
    const parts: string[] = [];
    for (const p of (m[1] ?? "").matchAll(/\(([^()\\]*(?:\\.[^()\\]*)*)\)/g)) {
      const seg = unescapePdf(p[1] ?? "", false);
      if (seg) parts.push(seg);
    }
    const joined = parts.join("").trim();
    if (joined) chunks.push(joined);
  }
  return { text: chunks.join("\n"), pageCount };
}

/** T1258: Decide whether an attached PDF routes to Vision page-image input or RAG text indexing. */
export function decidePdfIngestMode(
  extractedText: string,
  pageCount = 1,
  options: { preferredMode?: PdfIngestMode; hasVisionModel?: boolean; minCharsPerPage?: number } = {},
): PdfIngestDecision {
  const safePages = Math.max(1, Math.floor(pageCount));
  const threshold = Math.max(1, options.minCharsPerPage ?? PDF_SCAN_MIN_CHARS_PER_PAGE);
  const preferred = options.preferredMode ?? "auto";
  const hasVision = options.hasVisionModel ?? true;
  const nonWsChars = extractedText.replace(/\s+/g, "").length;
  const charsPerPage = Math.round((nonWsChars / safePages) * 100) / 100;
  const isScanned = nonWsChars === 0 || charsPerPage < threshold;
  const base = { isScanned, nonWsChars, charsPerPage };

  if (preferred === "vision") {
    return {
      ...base,
      selectedMode: "vision",
      recommendedMode: "vision",
      needsVisionModel: !hasVision,
      message: hasVision
        ? "Routing PDF pages as Vision image input."
        : "Vision input selected for PDF, but the active model does not support Vision. Switch to a Vision model.",
    };
  }
  if (preferred === "rag") {
    return {
      ...base,
      selectedMode: "rag",
      recommendedMode: isScanned ? "vision" : "rag",
      needsVisionModel: false,
      message: isScanned
        ? "PDF has little extractable text (likely scanned). Switch PDF mode to Vision for page-image OCR."
        : "Indexing PDF text into RAG.",
    };
  }
  if (isScanned) {
    return {
      ...base,
      selectedMode: "vision",
      recommendedMode: "vision",
      needsVisionModel: !hasVision,
      message: hasVision
        ? "Scanned PDF detected (no extractable text) — switch to Vision page-image attachment for accurate OCR."
        : "Scanned PDF detected (no extractable text) — select a Vision-capable model to read pages as images.",
    };
  }
  return {
    ...base,
    selectedMode: "rag",
    recommendedMode: "rag",
    needsVisionModel: false,
    message: "Text PDF detected — indexing extracted text into RAG.",
  };
}

/** T1281: Estimate approximate LLM token count (CJK ~1 tok/char, Latin ~1 tok/4 chars). */
export function estimateRagTokens(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  let cjk = 0;
  let other = 0;
  for (const ch of trimmed) {
    const cp = ch.codePointAt(0) ?? 0;
    if ((cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x3400 && cp <= 0x9fff) || (cp >= 0xac00 && cp <= 0xd7af)) {
      cjk += 1;
    } else if (!/\s/.test(ch)) {
      other += 1;
    }
  }
  return Math.max(1, cjk + Math.ceil(other / 4));
}

const escapeRagHtml = (text: string): string =>
  text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");

function fnv1a(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) h = Math.imul(h ^ str.charCodeAt(i), 16777619);
  return h >>> 0;
}

function embedLightweight(text: string, dim = DEFAULT_DIM): Float32Array {
  const vec = new Float32Array(dim);
  const lower = text.toLowerCase().trim();
  if (!lower) return vec;
  for (const w of lower.match(/[a-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]/g) ?? []) {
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
  if (norm > 1e-12) for (let i = 0; i < dim; i += 1) vec[i] /= norm;
  return vec;
}

function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0, n = Math.min(a.length, b.length); i < n; i += 1) sum += a[i] * b[i];
  return sum;
}

function countLinesBefore(text: string, offset: number): number {
  let lines = 1;
  for (let i = 0, limit = Math.min(offset, text.length); i < limit; i += 1) {
    if (text.charCodeAt(i) === 10) lines += 1;
  }
  return lines;
}

export function splitChunksWithLines(text: string, chunkSize = 400, overlap = 80): ChunkSpan[] {
  if (!text.trim()) return [];
  const size = Math.max(32, chunkSize);
  const stepOverlap = Math.max(0, Math.min(overlap, size - 1));
  const out: ChunkSpan[] = [];
  for (let start = 0; start < text.length; ) {
    const end = Math.min(text.length, start + size);
    const raw = text.slice(start, end);
    const piece = raw.trim();
    if (piece) {
      const pieceStart = start + (raw.length - raw.trimStart().length);
      const pieceEnd = Math.max(pieceStart, end - (raw.length - raw.trimEnd().length) - 1);
      out.push({ text: piece, startLine: countLinesBefore(text, pieceStart), endLine: countLinesBefore(text, pieceEnd) });
    }
    if (end >= text.length) break;
    start = Math.max(start + 1, end - stepOverlap);
  }
  return out;
}

export const splitChunks = (text: string, chunkSize = 400, overlap = 80): string[] =>
  splitChunksWithLines(text, chunkSize, overlap).map((span) => span.text);

function tokenizeHybrid(text: string): string[] {
  const lower = text.toLowerCase();
  const out: string[] = [];
  for (const m of lower.matchAll(/[a-z0-9][a-z0-9_.-]*/g)) {
    const tok = m[0].replace(/^[._-]+|[._-]+$/g, "");
    if (tok) out.push(tok);
  }
  for (const m of lower.matchAll(/[\u3040-\u30ff\u3400-\u9fff]+/g)) {
    const run = m[0];
    if (run.length === 1) out.push(run);
    else {
      for (let i = 0; i < run.length - 1; i += 1) out.push(run.slice(i, i + 2));
      for (const ch of run) out.push(ch);
    }
  }
  return out;
}

function toCitations(ordered: readonly { chunk: RagChunk; score: number }[], topK: number): RagCitation[] {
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

/** In-browser local document RAG store mirroring src/python/ui/rag_panel.py. */
export class LocalRagStore {
  private chunks: RagChunk[] = [];
  private docByteSizes = new Map<string, number>();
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
    options?: { chunkSize?: number; overlap?: number; byteSize?: number; onProgress?: (done: number, total: number) => void },
  ): RagDocumentSummary {
    const docId = `doc_${++this.seq}`;
    const byteSize = options?.byteSize ?? new TextEncoder().encode(text).length;
    this.docByteSizes.set(docId, byteSize);
    const spans = splitChunksWithLines(text, options?.chunkSize ?? 400, options?.overlap ?? 80);
    spans.forEach((span, idx) => {
      this.chunks.push({ docId, filename, chunkIndex: idx, text: span.text, vector: embedLightweight(span.text), startLine: span.startLine, endLine: span.endLine });
      options?.onProgress?.(idx + 1, spans.length);
    });
    return { docId, filename, chunkCount: spans.length, estimatedTokens: spans.reduce((acc, s) => acc + estimateRagTokens(s.text), 0), byteSize };
  }

  removeDocument(docId: string): number {
    const before = this.chunks.length;
    this.chunks = this.chunks.filter((chunk) => chunk.docId !== docId);
    this.docByteSizes.delete(docId);
    return before - this.chunks.length;
  }

  clearAll(): number {
    const removed = this.chunks.length;
    this.chunks = [];
    this.docByteSizes.clear();
    return removed;
  }

  listDocuments(): RagDocumentSummary[] {
    const map = new Map<string, RagDocumentSummary>();
    for (const c of this.chunks) {
      const tok = estimateRagTokens(c.text);
      const entry = map.get(c.docId);
      if (entry) {
        entry.chunkCount += 1;
        entry.estimatedTokens = (entry.estimatedTokens ?? 0) + tok;
      } else {
        map.set(c.docId, { docId: c.docId, filename: c.filename, chunkCount: 1, estimatedTokens: tok, byteSize: this.docByteSizes.get(c.docId) ?? 0 });
      }
    }
    return [...map.values()];
  }

  getTotalStats(): { docCount: number; chunkCount: number; estimatedTokens: number; totalBytes: number } {
    const docs = this.listDocuments();
    return docs.reduce(
      (acc, d) => ({
        docCount: acc.docCount + 1,
        chunkCount: acc.chunkCount + d.chunkCount,
        estimatedTokens: acc.estimatedTokens + (d.estimatedTokens ?? 0),
        totalBytes: acc.totalBytes + (d.byteSize ?? 0),
      }),
      { docCount: 0, chunkCount: 0, estimatedTokens: 0, totalBytes: 0 },
    );
  }

  search(query: string, topK = 3, modeOverride?: RagSearchMode): RagCitation[] {
    if (!this.chunks.length || !query.trim() || topK <= 0) return [];
    const activeMode = modeOverride ?? this.mode;
    const qVec = embedLightweight(query);
    const vecRanked = this.chunks.map((chunk, idx) => ({ idx, chunk, score: dot(qVec, chunk.vector) })).sort((a, b) => b.score - a.score);
    if (activeMode === "vector") return toCitations(vecRanked, topK);

    const qToks = [...new Set(tokenizeHybrid(query))];
    const docToks = this.chunks.map((c) => tokenizeHybrid(c.text));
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
          score += (Math.log(1 + (nDocs - d + 0.5) / (d + 0.5)) * f * 2.5) / Math.max(f + 1.5 * (0.25 + 0.75 * (toks.length / avgDl)), 1e-9);
        }
        return { idx, score };
      })
      .sort((a, b) => b.score - a.score);

    const rrf = new Map<number, number>();
    bm25Ranked.forEach((item, rank) => {
      if (item.score > 0) rrf.set(item.idx, (rrf.get(item.idx) ?? 0) + 0.5 / (61 + rank));
    });
    vecRanked.forEach((item, rank) => rrf.set(item.idx, (rrf.get(item.idx) ?? 0) + 0.5 / (61 + rank)));
    let ordered = this.chunks.map((chunk, idx) => ({ chunk, idx, score: rrf.get(idx) ?? 0 })).sort((a, b) => b.score - a.score);

    if (activeMode === "hybrid_rerank") {
      const qLower = query.trim().toLowerCase();
      ordered = ordered
        .slice(0, Math.max(topK * 3, 10))
        .map(({ chunk, idx }) => {
          const cSet = new Set(docToks[idx] ?? []);
          const cov = qToks.length ? qToks.filter((t) => cSet.has(t)).length / qToks.length : 0;
          const phrase = chunk.text.toLowerCase().includes(qLower) ? 2.0 : 0;
          return { chunk, idx, score: 1 / (1 + Math.exp(-(-2.5 + 4.0 * cov + phrase))) };
        })
        .sort((a, b) => b.score - a.score);
    }
    return toCitations(ordered, topK);
  }

  /** T1290: Time-sliced async search yielding to the event loop between chunk batches. */
  async searchChunkedAsync(
    query: string,
    topK = 4,
    options?: { batchSize?: number; signal?: AbortSignal; yieldFn?: () => Promise<void> },
  ): Promise<RagCitation[]> {
    if (!this.chunks.length || topK <= 0) return [];
    const batchSize = Math.max(16, Math.floor(options?.batchSize ?? 128));
    const yieldStep = options?.yieldFn ?? (() => new Promise<void>((resolve) => setTimeout(resolve, 0)));
    const qVec = embedLightweight(query);
    const scored: { chunk: RagChunk; score: number }[] = [];
    for (let i = 0; i < this.chunks.length; i += batchSize) {
      if (options?.signal?.aborted) throw new Error("RAG search cancelled");
      const end = Math.min(this.chunks.length, i + batchSize);
      for (let j = i; j < end; j += 1) {
        const chunk = this.chunks[j];
        if (chunk) scored.push({ chunk, score: dot(qVec, chunk.vector) });
      }
      if (end < this.chunks.length) await yieldStep();
    }
    scored.sort((a, b) => b.score - a.score);
    return toCitations(scored, topK);
  }
}

function isRagWorkerSearchResponse(data: unknown): data is RagWorkerSearchResponse {
  return typeof data === "object" && data !== null && "type" in data && data.type === "rag_search_result" && "requestId" in data && typeof data.requestId === "string";
}

/** T1290: Dispatch RAG search asynchronously to a Web Worker so main-thread blocking stays 0ms. */
export function searchOffMainThread(
  transport: RagWorkerTransport,
  query: string,
  options?: { topK?: number; mode?: RagSearchMode; signal?: AbortSignal },
): Promise<RagCitation[]> {
  if (options?.signal?.aborted) return Promise.reject(new Error("RAG worker search aborted"));
  const requestId = `rag_req_${++workerReqSeq}`;
  return new Promise<RagCitation[]>((resolve, reject) => {
    const cleanup = () => {
      transport.removeEventListener("message", onMessage);
      options?.signal?.removeEventListener("abort", onAbort);
    };
    const onAbort = () => {
      cleanup();
      reject(new Error("RAG worker search aborted"));
    };
    const onMessage = (event: { data: unknown }) => {
      if (!isRagWorkerSearchResponse(event.data) || event.data.requestId !== requestId) return;
      cleanup();
      if (event.data.error) reject(new Error(event.data.error));
      else resolve(event.data.citations ?? []);
    };
    transport.addEventListener("message", onMessage);
    options?.signal?.addEventListener("abort", onAbort, { once: true });
    transport.postMessage({ type: "rag_search", requestId, query, topK: options?.topK ?? 4, mode: options?.mode ?? "hybrid" });
  });
}

export const localRagStore = new LocalRagStore();

export function formatCitationLineRange(cite: Pick<RagCitation, "startLine" | "endLine">): string {
  if (cite.startLine === undefined || cite.startLine <= 0) return "";
  return cite.endLine === undefined || cite.endLine <= cite.startLine ? `L${cite.startLine}` : `L${cite.startLine}–L${cite.endLine}`;
}

export function formatRagByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatRagDocSummary(docs: readonly RagDocumentSummary[]): string {
  if (docs.length === 0) return "";
  let chunks = 0, tokens = 0, bytes = 0;
  for (const doc of docs) {
    chunks += doc.chunkCount;
    tokens += doc.estimatedTokens ?? 0;
    bytes += doc.byteSize ?? 0;
  }
  const parts = [`${docs.length} ${docs.length === 1 ? "doc" : "docs"}`, `${chunks} ${chunks === 1 ? "chunk" : "chunks"}`];
  if (bytes > 0) parts.push(formatRagByteSize(bytes));
  if (tokens > 0) parts.push(`~${tokens} tok`);
  return parts.join(" · ");
}

export function handleRagDocListKeydown(key: string, currentIndex: number, itemCount: number, isRemoveButton: boolean): RagDocListKeyAction {
  if (itemCount <= 0 || currentIndex < 0 || currentIndex >= itemCount) return { handled: false, action: "none" };
  if (key === "ArrowRight" || key === "ArrowDown") return { handled: true, action: "focus", targetIndex: (currentIndex + 1) % itemCount };
  if (key === "ArrowLeft" || key === "ArrowUp") return { handled: true, action: "focus", targetIndex: (currentIndex - 1 + itemCount) % itemCount };
  if (key === "Home") return { handled: true, action: "focus", targetIndex: 0 };
  if (key === "End") return { handled: true, action: "focus", targetIndex: itemCount - 1 };
  if ((key === "Delete" || key === "Backspace") && isRemoveButton) return { handled: true, action: "remove", targetIndex: currentIndex };
  return { handled: false, action: "none" };
}

export function renderRagDocChips(docs: readonly RagDocumentSummary[]): string {
  if (docs.length === 0) return "";
  const chips = docs
    .map((doc) => {
      const safeName = escapeRagHtml(doc.filename);
      const safeId = escapeRagHtml(doc.docId);
      const sizeLabel = (doc.byteSize ?? 0) > 0 ? ` · ${formatRagByteSize(doc.byteSize ?? 0)}` : "";
      const tokenLabel = (doc.estimatedTokens ?? 0) > 0 ? ` · ~${doc.estimatedTokens} tok` : "";
      return (
        `<span class="rag-chip" role="listitem" data-doc-id="${safeId}">` +
        `<span class="rag-chip-name" title="${safeName}">${safeName}</span>` +
        `<span class="rag-chip-count">${doc.chunkCount} chunks${sizeLabel}${tokenLabel}</span>` +
        `<button type="button" class="rag-chip-remove" data-rag-remove="${safeId}" aria-label="Remove ${safeName}" aria-keyshortcuts="Delete Backspace" title="Remove ${safeName} (Delete)">×</button></span>`
      );
    })
    .join("");
  return (
    chips +
    `<span class="rag-doc-summary" role="status" aria-live="polite" aria-label="Attached documents summary">${escapeRagHtml(formatRagDocSummary(docs))}</span>` +
    `<button type="button" class="rag-clear-all" data-rag-clear-all="1" aria-label="Clear all attached documents" title="Clear all ${docs.length} attached documents">Clear all</button>`
  );
}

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

export function renderRagCitationsCard(citations: readonly RagCitation[]): string {
  if (!citations.length) return "";
  const items = citations
    .map((cite, idx) => {
      const lineRange = formatCitationLineRange(cite);
      const lineBadge = lineRange ? `<span class="rag-line-badge">${escapeRagHtml(lineRange)}</span>` : "";
      return (
        `<li class="rag-citation-item"><button type="button" class="rag-citation-toggle" data-rag-cite-idx="${idx}" aria-expanded="false">` +
        `<span class="rag-citation-head"><strong>[${cite.index}] ${escapeRagHtml(cite.filename)}</strong>` +
        `<span class="rag-citation-meta">${lineBadge}<span class="rag-score">score ${cite.score.toFixed(2)}</span></span></span></button>` +
        `<pre class="rag-snippet">${escapeRagHtml(cite.snippet)}</pre></li>`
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

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className: string, attrs?: Record<string, string>, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (attrs) for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function buildRagDocChipNodes(docs: readonly RagDocumentSummary[]): Node[] {
  if (docs.length === 0) return [];
  const nodes: Node[] = docs.map((doc) => {
    const sizeLabel = (doc.byteSize ?? 0) > 0 ? ` · ${formatRagByteSize(doc.byteSize ?? 0)}` : "";
    const tokenLabel = (doc.estimatedTokens ?? 0) > 0 ? ` · ~${doc.estimatedTokens} tok` : "";
    const chip = el("span", "rag-chip", { role: "listitem", "data-doc-id": doc.docId });
    const nameEl = el("span", "rag-chip-name", undefined, doc.filename);
    nameEl.title = doc.filename;
    const removeBtn = el("button", "rag-chip-remove", { "data-rag-remove": doc.docId, "aria-label": `Remove ${doc.filename}`, "aria-keyshortcuts": "Delete Backspace" }, "×");
    removeBtn.type = "button";
    removeBtn.title = `Remove ${doc.filename} (Delete)`;
    chip.append(nameEl, el("span", "rag-chip-count", undefined, `${doc.chunkCount} chunks${sizeLabel}${tokenLabel}`), removeBtn);
    return chip;
  });
  nodes.push(el("span", "rag-doc-summary", { role: "status", "aria-live": "polite", "aria-label": "Attached documents summary" }, formatRagDocSummary(docs)));
  const clearBtn = el("button", "rag-clear-all", { "data-rag-clear-all": "1", "aria-label": "Clear all attached documents" }, "Clear all");
  clearBtn.type = "button";
  clearBtn.title = `Clear all ${docs.length} attached documents`;
  nodes.push(clearBtn);
  return nodes;
}

function buildRagCitationPreviewNodes(cite: RagCitation): Node[] {
  const head = el("div", "rag-preview-head");
  const title = el("div", "rag-preview-title");
  title.appendChild(el("strong", "", undefined, `[${cite.index}] ${cite.filename}`));
  const lineRange = formatCitationLineRange(cite);
  if (lineRange) title.appendChild(el("span", "rag-line-badge", undefined, lineRange));
  title.appendChild(el("span", "rag-score", undefined, `chunk #${cite.chunkIndex + 1} · score ${cite.score.toFixed(2)}`));
  const closeBtn = el("button", "rag-preview-close", { "data-rag-preview-close": "1", "aria-label": "Close citation preview" }, "×");
  closeBtn.type = "button";
  head.append(title, closeBtn);
  return [head, el("pre", "rag-preview-body", undefined, cite.snippet)];
}

function buildRagCitationsCardNodes(citations: readonly RagCitation[]): Node[] {
  if (!citations.length) return [];
  const details = el("details", "rag-citations-card");
  const list = el("ol", "rag-citations-list");
  citations.forEach((cite, idx) => {
    const li = el("li", "rag-citation-item");
    const btn = el("button", "rag-citation-toggle", { "data-rag-cite-idx": String(idx), "aria-expanded": "false" });
    btn.type = "button";
    const headSpan = el("span", "rag-citation-head");
    const metaSpan = el("span", "rag-citation-meta");
    const lineRange = formatCitationLineRange(cite);
    if (lineRange) metaSpan.appendChild(el("span", "rag-line-badge", undefined, lineRange));
    metaSpan.appendChild(el("span", "rag-score", undefined, `score ${cite.score.toFixed(2)}`));
    headSpan.append(el("strong", "", undefined, `[${cite.index}] ${cite.filename}`), metaSpan);
    btn.appendChild(headSpan);
    li.append(btn, el("pre", "rag-snippet", undefined, cite.snippet));
    list.appendChild(li);
  });
  const preview = el("div", "rag-citation-preview", { role: "region", "aria-label": "Citation source preview", "aria-live": "polite" });
  preview.hidden = true;
  details.append(el("summary", "", undefined, `Referenced local chunks (${citations.length})`), list, preview);
  return [details];
}

function appendSelect<T extends string>(parent: HTMLElement, id: DomId, ariaLabel: string, opts: ReadonlyArray<readonly [T, string]>, initial: T, onPick: (val: T) => void): void {
  if (getDomElement(id)) return;
  const select = el("select", id, { "aria-label": ariaLabel });
  select.id = id;
  for (const [val, label] of opts) {
    const opt = el("option", "", undefined, label);
    opt.value = val;
    if (val === initial) opt.selected = true;
    select.appendChild(opt);
  }
  select.addEventListener("change", () => {
    const match = opts.find(([val]) => val === select.value);
    if (match) onPick(match[0]);
  });
  parent.appendChild(select);
}

/** Mount local RAG attachment bar, progress indicator, document removal, and citation preview */
export function mountRagPanelUI(): void {
  const fileInput = getDomElement("rag-file");
  const progressEl = getDomElement("rag-progress");
  const listEl = getDomElement("rag-doc-list");
  const citationsEl = getDomElement("rag-citations");
  const composerEl = getDomElement("composer");
  const promptEl = getDomElement("prompt");
  if (!(fileInput instanceof HTMLInputElement) || !progressEl || !listEl || !citationsEl) return;

  if (!listEl.hasAttribute("role")) listEl.setAttribute("role", "list");
  if (!listEl.hasAttribute("aria-label")) listEl.setAttribute("aria-label", "Attached documents");

  let activeCitations: RagCitation[] = [];
  let selectedCiteIdx: number | null = null;
  let pdfIngestMode: PdfIngestMode = "auto";
  const ragBar = getDomElement("rag-bar");
  if (ragBar) {
    appendSelect<RagSearchMode>(
      ragBar,
      "rag-search-mode",
      "RAG search mode",
      [["vector", "Vector only"], ["hybrid", "Hybrid (BM25+Vector)"], ["hybrid_rerank", "Hybrid + Reranker"]],
      localRagStore.getMode(),
      (v) => localRagStore.setMode(v),
    );
    appendSelect<PdfIngestMode>(
      ragBar,
      "rag-pdf-mode",
      "PDF ingest mode",
      [["auto", "PDF: Auto (Scan→Vision)"], ["rag", "PDF: Text (RAG)"], ["vision", "PDF: Page Image (Vision)"]],
      pdfIngestMode,
      (v) => { pdfIngestMode = v; },
    );
  }

  const updateCitationPreview = (nextIdx: number | null) => {
    selectedCiteIdx = nextIdx;
    citationsEl.querySelectorAll(".rag-citation-toggle").forEach((btn) => {
      btn.setAttribute("aria-expanded", nextIdx !== null && btn.getAttribute("data-rag-cite-idx") === String(nextIdx) ? "true" : "false");
    });
    const previewEl = citationsEl.querySelector(".rag-citation-preview");
    if (!(previewEl instanceof HTMLElement)) return;
    const cite = nextIdx !== null ? activeCitations[nextIdx] : undefined;
    previewEl.hidden = !cite;
    previewEl.replaceChildren(...(cite ? buildRagCitationPreviewNodes(cite) : []));
  };

  const refreshList = () => {
    const docs = localRagStore.listDocuments();
    listEl.replaceChildren(...buildRagDocChipNodes(docs));
    listEl.hidden = docs.length === 0;
    if (docs.length === 0) {
      activeCitations = [];
      selectedCiteIdx = null;
      citationsEl.hidden = true;
      citationsEl.replaceChildren();
    }
  };

  citationsEl.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof globalThis.Element)) return;
    if (target.closest("[data-rag-preview-close]")) { updateCitationPreview(null); return; }
    const rawIdx = target.closest(".rag-citation-toggle")?.getAttribute("data-rag-cite-idx") ?? null;
    if (rawIdx === null) return;
    const parsed = Number.parseInt(rawIdx, 10);
    if (Number.isFinite(parsed)) updateCitationPreview(selectedCiteIdx === parsed ? null : parsed);
  });

  citationsEl.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && selectedCiteIdx !== null) updateCitationPreview(null);
  });

  fileInput.addEventListener("change", async () => {
    const files = fileInput.files;
    if (!files || files.length === 0) return;
    for (let i = 0; i < files.length; i += 1) {
      const file = files.item(i);
      if (!file) continue;
      progressEl.hidden = false;
      progressEl.textContent = `Indexing ${file.name}...`;
      let text = "", keepNotice = "";
      if (isPdfFile(file)) {
        const extracted = extractPdfPlainText(new Uint8Array(await file.arrayBuffer()));
        const visionBar = getDomElement("vision");
        const decision = decidePdfIngestMode(extracted.text, extracted.pageCount, { preferredMode: pdfIngestMode, hasVisionModel: Boolean(visionBar && !visionBar.hidden) });
        if (decision.selectedMode === "vision") { progressEl.textContent = `${file.name}: ${decision.message}`; continue; }
        text = extracted.text;
        if (decision.isScanned) keepNotice = `${file.name}: ${decision.message}`;
      } else {
        text = await file.text();
      }
      localRagStore.addDocument(file.name, text, { byteSize: file.size, onProgress: (done, total) => { progressEl.textContent = `Indexing ${file.name} (${done}/${total} chunks)`; } });
      if (keepNotice) progressEl.textContent = keepNotice;
    }
    if (!progressEl.textContent || progressEl.textContent.startsWith("Indexing ")) {
      progressEl.hidden = true;
      progressEl.textContent = "";
    }
    fileInput.value = "";
    refreshList();
  });

  listEl.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement)) return;
    if (target.getAttribute("data-rag-clear-all") === "1") {
      localRagStore.clearAll();
      refreshList();
      fileInput.focus();
      return;
    }
    const docId = target.getAttribute("data-rag-remove");
    if (docId) { localRagStore.removeDocument(docId); refreshList(); }
  });

  listEl.addEventListener("keydown", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement)) return;
    const buttons = Array.from(listEl.querySelectorAll<HTMLButtonElement>("button.rag-chip-remove, button.rag-clear-all"));
    const action = handleRagDocListKeydown(event.key, buttons.indexOf(target), buttons.length, target.hasAttribute("data-rag-remove"));
    if (!action.handled) return;
    event.preventDefault();
    if (action.action === "focus") { buttons[action.targetIndex]?.focus(); return; }
    const docId = target.getAttribute("data-rag-remove");
    if (!docId) return;
    localRagStore.removeDocument(docId);
    refreshList();
    const nextButtons = Array.from(listEl.querySelectorAll<HTMLButtonElement>("button.rag-chip-remove, button.rag-clear-all"));
    if (nextButtons.length === 0) fileInput.focus();
    else nextButtons[Math.min(action.targetIndex, nextButtons.length - 1)]?.focus();
  });

  if (composerEl && promptEl instanceof HTMLTextAreaElement) {
    composerEl.addEventListener("submit", () => {
      if (localRagStore.listDocuments().length === 0) return;
      const hits = localRagStore.search(promptEl.value, 3);
      if (!hits.length) return;
      activeCitations = hits;
      selectedCiteIdx = null;
      citationsEl.replaceChildren(...buildRagCitationsCardNodes(hits));
      citationsEl.hidden = false;
    });
  }
}
