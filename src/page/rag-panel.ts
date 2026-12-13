// src/page/rag-panel.ts (T928.2, T1265): local document attachment (.md/.txt/code), chunking & embedding
// progress indicator, document removal chips, line-numbered citation cards, and interactive mobile-safe chunk preview.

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

/** T1258: Return true when a file is a PDF by MIME type or .pdf extension. */
export function isPdfFile(file: { name?: string; type?: string }): boolean {
  const mime = (file.type ?? "").trim().toLowerCase();
  if (mime === "application/pdf") return true;
  return (file.name ?? "").trim().toLowerCase().endsWith(".pdf");
}

/** T1258: Lightweight zero-dependency PDF literal text extractor for scan vs text detection. */
export function extractPdfPlainText(rawBytes: Uint8Array): { text: string; pageCount: number } {
  const latin = new TextDecoder("latin1").decode(rawBytes);
  const pageMatches = latin.match(/\/Type\s*\/Page\b(?!s)/g);
  const pageCount = Math.max(1, pageMatches ? pageMatches.length : 1);

  const chunks: string[] = [];
  const tjRegex = /\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj/g;
  for (const m of latin.matchAll(tjRegex)) {
    const raw = m[1] ?? "";
    const unescaped = raw
      .replaceAll("\\(", "(")
      .replaceAll("\\)", ")")
      .replaceAll("\\\\", "\\")
      .replaceAll("\\n", "\n")
      .replaceAll("\\r", " ")
      .replaceAll("\\t", " ")
      .trim();
    if (unescaped) chunks.push(unescaped);
  }
  const tjArrayRegex = /\[([^\]]+)\]\s*TJ/g;
  for (const m of latin.matchAll(tjArrayRegex)) {
    const inner = m[1] ?? "";
    const parts: string[] = [];
    for (const p of inner.matchAll(/\(([^()\\]*(?:\\.[^()\\]*)*)\)/g)) {
      const seg = (p[1] ?? "")
        .replaceAll("\\(", "(")
        .replaceAll("\\)", ")")
        .replaceAll("\\\\", "\\");
      if (seg) parts.push(seg);
    }
    const joined = parts.join("").trim();
    if (joined) chunks.push(joined);
  }
  return { text: chunks.join("\n"), pageCount };
}

/** T1258: Decide whether an attached PDF should route to Vision page-image input or RAG text indexing. */
export function decidePdfIngestMode(
  extractedText: string,
  pageCount = 1,
  options: {
    preferredMode?: PdfIngestMode;
    hasVisionModel?: boolean;
    minCharsPerPage?: number;
  } = {},
): PdfIngestDecision {
  const safePages = Math.max(1, Math.floor(pageCount));
  const threshold = Math.max(1, options.minCharsPerPage ?? PDF_SCAN_MIN_CHARS_PER_PAGE);
  const preferred = options.preferredMode ?? "auto";
  const hasVision = options.hasVisionModel ?? true;
  const nonWsChars = extractedText.replace(/\s+/g, "").length;
  const charsPerPage = Math.round((nonWsChars / safePages) * 100) / 100;
  const isScanned = nonWsChars === 0 || charsPerPage < threshold;

  if (preferred === "vision") {
    return {
      selectedMode: "vision",
      recommendedMode: "vision",
      isScanned,
      nonWsChars,
      charsPerPage,
      needsVisionModel: !hasVision,
      message: hasVision
        ? "Routing PDF pages as Vision image input."
        : "Vision input selected for PDF, but the active model does not support Vision. Switch to a Vision model.",
    };
  }
  if (preferred === "rag") {
    return {
      selectedMode: "rag",
      recommendedMode: isScanned ? "vision" : "rag",
      isScanned,
      nonWsChars,
      charsPerPage,
      needsVisionModel: false,
      message: isScanned
        ? "PDF has little extractable text (likely scanned). Switch PDF mode to Vision for page-image OCR."
        : "Indexing PDF text into RAG.",
    };
  }
  if (isScanned) {
    return {
      selectedMode: "vision",
      recommendedMode: "vision",
      isScanned: true,
      nonWsChars,
      charsPerPage,
      needsVisionModel: !hasVision,
      message: hasVision
        ? "Scanned PDF detected (no extractable text) — switch to Vision page-image attachment for accurate OCR."
        : "Scanned PDF detected (no extractable text) — select a Vision-capable model to read pages as images.",
    };
  }
  return {
    selectedMode: "rag",
    recommendedMode: "rag",
    isScanned: false,
    nonWsChars,
    charsPerPage,
    needsVisionModel: false,
    message: "Text PDF detected — indexing extracted text into RAG.",
  };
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

/** T1281: Estimate approximate LLM token count for a RAG chunk/document (CJK ~1 tok/char, Latin ~1 tok/4 chars). */
export function estimateRagTokens(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  let cjk = 0;
  let other = 0;
  for (const ch of trimmed) {
    const cp = ch.codePointAt(0) ?? 0;
    if (
      (cp >= 0x3040 && cp <= 0x30ff) ||
      (cp >= 0x3400 && cp <= 0x9fff) ||
      (cp >= 0xac00 && cp <= 0xd7af)
    ) {
      cjk += 1;
    } else if (!/\s/.test(ch)) {
      other += 1;
    }
  }
  return Math.max(1, cjk + Math.ceil(other / 4));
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
    options?: {
      chunkSize?: number;
      overlap?: number;
      byteSize?: number;
      onProgress?: (done: number, total: number) => void;
    },
  ): RagDocumentSummary {
    const docId = `doc_${++this.seq}`;
    const byteSize = options?.byteSize ?? new TextEncoder().encode(text).length;
    this.docByteSizes.set(docId, byteSize);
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
    const estimatedTokens = spans.reduce((acc, span) => acc + estimateRagTokens(span.text), 0);
    return { docId, filename, chunkCount: spans.length, estimatedTokens, byteSize };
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
    for (const chunk of this.chunks) {
      const tok = estimateRagTokens(chunk.text);
      const entry = map.get(chunk.docId);
      if (entry) {
        entry.chunkCount += 1;
        entry.estimatedTokens = (entry.estimatedTokens ?? 0) + tok;
      } else {
        map.set(chunk.docId, {
          docId: chunk.docId,
          filename: chunk.filename,
          chunkCount: 1,
          estimatedTokens: tok,
          byteSize: this.docByteSizes.get(chunk.docId) ?? 0,
        });
      }
    }
    return [...map.values()];
  }

  getTotalStats(): { docCount: number; chunkCount: number; estimatedTokens: number; totalBytes: number } {
    const docs = this.listDocuments();
    let chunkCount = 0;
    let estimatedTokens = 0;
    let totalBytes = 0;
    for (const d of docs) {
      chunkCount += d.chunkCount;
      estimatedTokens += d.estimatedTokens ?? 0;
      totalBytes += d.byteSize ?? 0;
    }
    return { docCount: docs.length, chunkCount, estimatedTokens, totalBytes };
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

  /** T1290: Time-sliced async search that yields to the event loop between chunk batches. */
  async searchChunkedAsync(
    query: string,
    topK = 4,
    options?: {
      batchSize?: number;
      signal?: AbortSignal;
      yieldFn?: () => Promise<void>;
    },
  ): Promise<RagCitation[]> {
    if (!this.chunks.length || topK <= 0) return [];
    const batchSize = Math.max(16, Math.floor(options?.batchSize ?? 128));
    const yieldStep =
      options?.yieldFn ?? (() => new Promise<void>((resolve) => setTimeout(resolve, 0)));
    const qVec = embedLightweight(query);
    const scored: { chunk: RagChunk; score: number }[] = [];

    for (let i = 0; i < this.chunks.length; i += batchSize) {
      if (options?.signal?.aborted) {
        throw new Error("RAG search cancelled");
      }
      const end = Math.min(this.chunks.length, i + batchSize);
      for (let j = i; j < end; j += 1) {
        const chunk = this.chunks[j];
        if (!chunk) continue;
        scored.push({ chunk, score: dot(qVec, chunk.vector) });
      }
      if (end < this.chunks.length) {
        await yieldStep();
      }
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK).map((item, idx) => ({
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
  addEventListener(
    type: "message",
    listener: (event: { data: unknown }) => void,
  ): void;
  removeEventListener(
    type: "message",
    listener: (event: { data: unknown }) => void,
  ): void;
}

let workerReqSeq = 0;

function isRagWorkerSearchResponse(data: unknown): data is RagWorkerSearchResponse {
  if (typeof data !== "object" || data === null) return false;
  return (
    "type" in data &&
    data.type === "rag_search_result" &&
    "requestId" in data &&
    typeof data.requestId === "string"
  );
}

/** T1290: Dispatch RAG search asynchronously to a Web Worker so main-thread blocking stays 0ms. */
export function searchOffMainThread(
  transport: RagWorkerTransport,
  query: string,
  options?: {
    topK?: number;
    mode?: RagSearchMode;
    signal?: AbortSignal;
  },
): Promise<RagCitation[]> {
  const requestId = `rag_req_${++workerReqSeq}`;
  const topK = options?.topK ?? 4;
  const mode = options?.mode ?? "hybrid";

  if (options?.signal?.aborted) {
    return Promise.reject(new Error("RAG worker search aborted"));
  }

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
      if (!isRagWorkerSearchResponse(event.data)) return;
      if (event.data.requestId !== requestId) return;
      cleanup();
      if (event.data.error) {
        reject(new Error(event.data.error));
      } else {
        resolve(event.data.citations ?? []);
      }
    };
    transport.addEventListener("message", onMessage);
    options?.signal?.addEventListener("abort", onAbort, { once: true });
    transport.postMessage({
      type: "rag_search",
      requestId,
      query,
      topK,
      mode,
    });
  });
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

/** T2830: Format byte sizes for attached RAG documents in human-readable units. */
export function formatRagByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** T2830: Format aggregate attached document summary (docs, chunks, bytes, tokens). */
export function formatRagDocSummary(docs: readonly RagDocumentSummary[]): string {
  if (docs.length === 0) return "";
  let totalChunks = 0;
  let totalTokens = 0;
  let totalBytes = 0;
  for (const doc of docs) {
    totalChunks += doc.chunkCount;
    totalTokens += doc.estimatedTokens ?? 0;
    totalBytes += doc.byteSize ?? 0;
  }
  const parts: string[] = [
    `${docs.length} ${docs.length === 1 ? "doc" : "docs"}`,
    `${totalChunks} ${totalChunks === 1 ? "chunk" : "chunks"}`,
  ];
  if (totalBytes > 0) parts.push(formatRagByteSize(totalBytes));
  if (totalTokens > 0) parts.push(`~${totalTokens} tok`);
  return parts.join(" · ");
}

export type RagDocListKeyAction =
  | { handled: false; action: "none" }
  | { handled: true; action: "focus"; targetIndex: number }
  | { handled: true; action: "remove"; targetIndex: number };

/** T2830: Keyboard navigation & deletion handler for attached RAG document controls. */
export function handleRagDocListKeydown(
  key: string,
  currentIndex: number,
  itemCount: number,
  isRemoveButton: boolean,
): RagDocListKeyAction {
  if (itemCount <= 0 || currentIndex < 0 || currentIndex >= itemCount) {
    return { handled: false, action: "none" };
  }
  if (key === "ArrowRight" || key === "ArrowDown") {
    return { handled: true, action: "focus", targetIndex: (currentIndex + 1) % itemCount };
  }
  if (key === "ArrowLeft" || key === "ArrowUp") {
    return { handled: true, action: "focus", targetIndex: (currentIndex - 1 + itemCount) % itemCount };
  }
  if (key === "Home") {
    return { handled: true, action: "focus", targetIndex: 0 };
  }
  if (key === "End") {
    return { handled: true, action: "focus", targetIndex: itemCount - 1 };
  }
  if ((key === "Delete" || key === "Backspace") && isRemoveButton) {
    return { handled: true, action: "remove", targetIndex: currentIndex };
  }
  return { handled: false, action: "none" };
}

/** T928.2.2 / T1281 / T2830: render attached document chips with ARIA listitem roles, size/chunk/token summary, and clear-all button */
export function renderRagDocChips(docs: readonly RagDocumentSummary[]): string {
  if (docs.length === 0) return "";
  const chips = docs
    .map((doc) => {
      const tok = doc.estimatedTokens ?? 0;
      const bytes = doc.byteSize ?? 0;
      const sizeLabel = bytes > 0 ? ` · ${formatRagByteSize(bytes)}` : "";
      const tokenLabel = tok > 0 ? ` · ~${tok} tok` : "";
      const safeName = escapeRagHtml(doc.filename);
      const safeId = escapeRagHtml(doc.docId);
      return (
        `<span class="rag-chip" role="listitem" data-doc-id="${safeId}">` +
        `<span class="rag-chip-name" title="${safeName}">${safeName}</span>` +
        `<span class="rag-chip-count">${doc.chunkCount} chunks${sizeLabel}${tokenLabel}</span>` +
        `<button type="button" class="rag-chip-remove" data-rag-remove="${safeId}" aria-label="Remove ${safeName}" aria-keyshortcuts="Delete Backspace" title="Remove ${safeName} (Delete)">×</button>` +
        "</span>"
      );
    })
    .join("");
  const totalSummary = formatRagDocSummary(docs);
  return (
    chips +
    `<span class="rag-doc-summary" role="status" aria-live="polite" aria-label="Attached documents summary">${escapeRagHtml(totalSummary)}</span>` +
    `<button type="button" class="rag-clear-all" data-rag-clear-all="1" aria-label="Clear all attached documents" title="Clear all ${docs.length} attached documents">Clear all</button>`
  );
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
  if (!listEl.hasAttribute("role")) {
    listEl.setAttribute("role", "list");
  }
  if (!listEl.hasAttribute("aria-label")) {
    listEl.setAttribute("aria-label", "Attached documents");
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

  let pdfIngestMode: PdfIngestMode = "auto";
  if (ragBar && !document.getElementById("rag-pdf-mode")) {
    const pdfSelect = document.createElement("select");
    pdfSelect.id = "rag-pdf-mode";
    pdfSelect.className = "rag-pdf-mode";
    pdfSelect.setAttribute("aria-label", "PDF ingest mode");
    const pdfOpts: ReadonlyArray<[PdfIngestMode, string]> = [
      ["auto", "PDF: Auto (Scan→Vision)"],
      ["rag", "PDF: Text (RAG)"],
      ["vision", "PDF: Page Image (Vision)"],
    ];
    for (const [val, label] of pdfOpts) {
      const o = document.createElement("option");
      o.value = val;
      o.textContent = label;
      if (val === pdfIngestMode) o.selected = true;
      pdfSelect.appendChild(o);
    }
    pdfSelect.addEventListener("change", () => {
      const v = pdfSelect.value;
      if (v === "auto" || v === "rag" || v === "vision") {
        pdfIngestMode = v;
      }
    });
    ragBar.appendChild(pdfSelect);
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
      let text = "";
      let keepNotice = "";
      if (isPdfFile(file)) {
        const bytes = new Uint8Array(await file.arrayBuffer());
        const extracted = extractPdfPlainText(bytes);
        const visionBar = document.getElementById("vision");
        const hasVisionModel = Boolean(visionBar && !visionBar.hidden);
        const decision = decidePdfIngestMode(extracted.text, extracted.pageCount, {
          preferredMode: pdfIngestMode,
          hasVisionModel,
        });
        if (decision.selectedMode === "vision") {
          keepNotice = `${file.name}: ${decision.message}`;
          progressEl.textContent = keepNotice;
          continue;
        }
        text = extracted.text;
        if (decision.isScanned) {
          keepNotice = `${file.name}: ${decision.message}`;
        }
      } else {
        text = await file.text();
      }
      localRagStore.addDocument(file.name, text, {
        byteSize: file.size,
        onProgress: (done, total) => {
          progressEl.textContent = `Indexing ${file.name} (${done}/${total} chunks)`;
        },
      });
      if (keepNotice) {
        progressEl.textContent = keepNotice;
      }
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
    if (!docId) return;
    localRagStore.removeDocument(docId);
    refreshList();
  });

  listEl.addEventListener("keydown", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement)) return;
    const buttons = Array.from(
      listEl.querySelectorAll<HTMLButtonElement>("button.rag-chip-remove, button.rag-clear-all"),
    );
    const idx = buttons.indexOf(target);
    const isRemove = target.hasAttribute("data-rag-remove");
    const action = handleRagDocListKeydown(event.key, idx, buttons.length, isRemove);
    if (!action.handled) return;
    event.preventDefault();
    if (action.action === "focus") {
      buttons[action.targetIndex]?.focus();
      return;
    }
    const docId = target.getAttribute("data-rag-remove");
    if (!docId) return;
    localRagStore.removeDocument(docId);
    refreshList();
    const nextButtons = Array.from(
      listEl.querySelectorAll<HTMLButtonElement>("button.rag-chip-remove, button.rag-clear-all"),
    );
    if (nextButtons.length === 0) {
      fileInput.focus();
    } else {
      const nextIdx = Math.min(action.targetIndex, nextButtons.length - 1);
      nextButtons[nextIdx]?.focus();
    }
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
