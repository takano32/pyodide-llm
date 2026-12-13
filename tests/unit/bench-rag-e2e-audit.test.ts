// tests/unit/bench-rag-e2e-audit.test.ts (T2400): End-to-end RAG latency breakdown (chunk + embed + hybrid search + generate),
// boundary handling (empty doc / large chunk corpus), and JSON schema contract tests.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { describe, expect, it } from "vitest";
import {
  LocalRagStore,
  type RagCitation,
  type RagSearchMode,
  estimateRagTokens,
  renderRagCitationsCard,
  splitChunksWithLines,
} from "../../src/page/rag-panel.ts";

interface RagStageLatenciesMs {
  chunkMs: number;
  embedMs: number;
  hybridSearchMs: number;
  generateMs: number;
}

interface RagE2EBenchmarkReport {
  schemaVersion: 1;
  mode: RagSearchMode;
  docChars: number;
  chunkCount: number;
  estimatedTokens: number;
  topK: number;
  hitCount: number;
  stages: RagStageLatenciesMs;
  totalMs: number;
  wallMs: number;
  generatedTokens: number;
  citations: Array<{
    index: number;
    filename: string;
    chunkIndex: number;
    score: number;
    startLine: number | null;
    endLine: number | null;
  }>;
}

function roundMs(value: number): number {
  return Math.round(Math.max(0, value) * 1000) / 1000;
}

function measureRagE2ELatency(params: {
  filename: string;
  documentText: string;
  query: string;
  mode?: RagSearchMode;
  topK?: number;
  chunkSize?: number;
  overlap?: number;
  now?: () => number;
  generate?: (query: string, citations: readonly RagCitation[]) => string;
}): RagE2EBenchmarkReport {
  const mode = params.mode ?? "hybrid";
  const topK = params.topK ?? 3;
  const chunkSize = params.chunkSize ?? 400;
  const overlap = params.overlap ?? 80;
  const now = params.now ?? (() => performance.now());
  const runGenerate =
    params.generate ??
    ((query: string, citations: readonly RagCitation[]) => {
      const ctx = citations.map((c) => `[${c.index}] ${c.snippet}`).join("\n");
      const card = renderRagCitationsCard(citations);
      return `Answer for "${query}" grounded in ${citations.length} chunk(s):\n${ctx}\n${card}`;
    });

  const wallStart = now();

  // Stage 1: Chunking
  const tChunk0 = now();
  const spans = splitChunksWithLines(params.documentText, chunkSize, overlap);
  const tChunk1 = now();

  // Stage 2: Embedding & indexing
  const store = new LocalRagStore();
  store.setMode(mode);
  let progressCalls = 0;
  const tEmbed0 = now();
  const summary = store.addDocument(params.filename, params.documentText, {
    chunkSize,
    overlap,
    onProgress: () => {
      progressCalls += 1;
    },
  });
  const tEmbed1 = now();
  if (progressCalls !== spans.length) {
    throw new Error(`Chunk/embed count mismatch: spans=${spans.length}, progress=${progressCalls}`);
  }

  // Stage 3: Hybrid (BM25 + vector RRF / rerank) retrieval
  const tSearch0 = now();
  const citations = store.search(params.query, topK, mode);
  const tSearch1 = now();

  // Stage 4: Grounded generation
  const tGen0 = now();
  const output = runGenerate(params.query, citations);
  const tGen1 = now();

  const wallEnd = now();

  const chunkMs = roundMs(tChunk1 - tChunk0);
  const embedMs = roundMs(tEmbed1 - tEmbed0);
  const hybridSearchMs = roundMs(tSearch1 - tSearch0);
  const generateMs = roundMs(tGen1 - tGen0);
  const totalMs = roundMs(chunkMs + embedMs + hybridSearchMs + generateMs);
  const wallMs = roundMs(wallEnd - wallStart);

  return {
    schemaVersion: 1,
    mode,
    docChars: params.documentText.length,
    chunkCount: summary.chunkCount,
    estimatedTokens: summary.estimatedTokens ?? 0,
    topK,
    hitCount: citations.length,
    stages: {
      chunkMs,
      embedMs,
      hybridSearchMs,
      generateMs,
    },
    totalMs,
    wallMs,
    generatedTokens: estimateRagTokens(output),
    citations: citations.map((c) => ({
      index: c.index,
      filename: c.filename,
      chunkIndex: c.chunkIndex,
      score: c.score,
      startLine: c.startLine ?? null,
      endLine: c.endLine ?? null,
    })),
  };
}

const SAMPLE_DOC = [
  "# Pyodide-LLM Architecture Guide",
  "WebGPU compute shaders execute quantized int4 and int8 matrix-vector products on the browser GPU.",
  "Fallback WASM SIMD kernels support both wasm32 and memory64 linear heaps for models larger than 4 GiB.",
  "",
  "## Hybrid RAG Retrieval",
  "ハイブリッド検索は BM25 の語彙一致スコアと密ベクトル類似度を Reciprocal Rank Fusion (RRF) で統合します。",
  "再ランキング (hybrid_rerank) によりクエリ語彙カバレッジとフレーズ一致を優先して上位チャンクを精選します。",
  "",
  "## Storage & OPFS",
  "Converted checkpoints are cached in OPFS with SHA-256 integrity checks and automatic garbage collection.",
].join("\n");

describe("T2400 RAG E2E 4-stage latency breakdown and total timing", () => {
  it("measures all 4 stages accurately with a deterministic monotonic clock", () => {
    // 10 timestamps: wallStart, chunk0, chunk1, embed0, embed1, search0, search1, gen0, gen1, wallEnd
    const ticks = [100, 100, 101.5, 101.5, 105.75, 105.75, 107.75, 107.75, 120.0, 120.0];
    let idx = 0;
    const report = measureRagE2ELatency({
      filename: "guide.md",
      documentText: SAMPLE_DOC,
      query: "Reciprocal Rank Fusion ハイブリッド検索",
      mode: "hybrid_rerank",
      topK: 2,
      chunkSize: 180,
      overlap: 30,
      now: () => ticks[idx++] ?? 120.0,
    });

    expect(report.stages).toEqual({
      chunkMs: 1.5,
      embedMs: 4.25,
      hybridSearchMs: 2.0,
      generateMs: 12.25,
    });
    expect(report.totalMs).toBe(20.0);
    expect(report.wallMs).toBe(20.0);
    expect(report.chunkCount).toBeGreaterThanOrEqual(2);
    expect(report.hitCount).toBeGreaterThanOrEqual(1);
    expect(report.citations[0]?.filename).toBe("guide.md");
  });

  it("produces finite non-negative live latencies across vector, hybrid, and hybrid_rerank modes", () => {
    const modes: readonly RagSearchMode[] = ["vector", "hybrid", "hybrid_rerank"];
    for (const mode of modes) {
      const report = measureRagE2ELatency({
        filename: "arch.md",
        documentText: SAMPLE_DOC,
        query: "OPFS SHA-256 garbage collection",
        mode,
        topK: 3,
        chunkSize: 200,
        overlap: 40,
      });

      expect(report.stages.chunkMs).toBeGreaterThanOrEqual(0);
      expect(report.stages.embedMs).toBeGreaterThanOrEqual(0);
      expect(report.stages.hybridSearchMs).toBeGreaterThanOrEqual(0);
      expect(report.stages.generateMs).toBeGreaterThanOrEqual(0);
      expect(Number.isFinite(report.totalMs)).toBe(true);
      expect(report.totalMs).toBeCloseTo(
        report.stages.chunkMs + report.stages.embedMs + report.stages.hybridSearchMs + report.stages.generateMs,
        3,
      );
      expect(report.hitCount).toBeGreaterThan(0);
      expect(report.generatedTokens).toBeGreaterThan(0);
    }
  });
});

describe("T2400 empty document and large-chunk corpus boundary handling", () => {
  it("handles empty documents, whitespace-only queries, and topK=0 without throwing", () => {
    for (const emptyDoc of ["", "   \n\t\n  "]) {
      const report = measureRagE2ELatency({
        filename: "empty.txt",
        documentText: emptyDoc,
        query: "anything",
        mode: "hybrid",
        topK: 3,
      });
      expect(report.chunkCount).toBe(0);
      expect(report.estimatedTokens).toBe(0);
      expect(report.hitCount).toBe(0);
      expect(report.citations).toEqual([]);
      expect(report.totalMs).toBeGreaterThanOrEqual(0);
    }

    const zeroTopK = measureRagE2ELatency({
      filename: "guide.md",
      documentText: SAMPLE_DOC,
      query: "WebGPU",
      topK: 0,
    });
    expect(zeroTopK.hitCount).toBe(0);

    const blankQuery = measureRagE2ELatency({
      filename: "guide.md",
      documentText: SAMPLE_DOC,
      query: "   ",
      topK: 3,
    });
    expect(blankQuery.hitCount).toBe(0);
  });

  it("handles a large 500+ chunk corpus cleanly and yields during async chunked search", async () => {
    const sections: string[] = [];
    for (let i = 0; i < 520; i++) {
      if (i === 377) {
        sections.push(
          `Section ${i}: UNIQUE_NEEDLE_QUANTUM_KV_COMPRESSION reduces browser KV cache memory footprint by 4x using symmetric Q8_0 blocks.`,
        );
      } else {
        sections.push(
          `Section ${i}: Routine telemetry log entry covering browser worker scheduling, tensor stride alignment, and frame buffer recycling #${i}.`,
        );
      }
    }
    const largeDoc = sections.join("\n\n");

    const report = measureRagE2ELatency({
      filename: "large-corpus.md",
      documentText: largeDoc,
      query: "UNIQUE_NEEDLE_QUANTUM_KV_COMPRESSION Q8_0 blocks",
      mode: "hybrid",
      topK: 3,
      chunkSize: 160,
      overlap: 20,
    });

    expect(report.chunkCount).toBeGreaterThanOrEqual(500);
    expect(report.hitCount).toBe(3);
    expect(report.totalMs).toBeLessThan(5_000);

    // Verify time-sliced async search yields across batches on the large corpus
    const store = new LocalRagStore();
    store.addDocument("large-corpus.md", largeDoc, { chunkSize: 160, overlap: 20 });
    let yields = 0;
    const asyncHits = await store.searchChunkedAsync("UNIQUE_NEEDLE_QUANTUM_KV_COMPRESSION", 3, {
      batchSize: 128,
      yieldFn: async () => {
        yields += 1;
      },
    });
    expect(yields).toBeGreaterThanOrEqual(3);
    expect(asyncHits.length).toBe(3);
    expect(asyncHits.some((h) => h.snippet.includes("UNIQUE_NEEDLE_QUANTUM_KV_COMPRESSION"))).toBe(true);
  });
});

describe("T2400 JSON report schema integrity and Python RAG pipeline contract", () => {
  it("serializes and parses the E2E benchmark report losslessly with valid numeric fields", () => {
    const report = measureRagE2ELatency({
      filename: "schema.md",
      documentText: SAMPLE_DOC,
      query: "memory64 WASM SIMD",
      mode: "hybrid",
      topK: 2,
    });

    const json = JSON.stringify(report);
    expect(json).not.toContain("NaN");
    expect(json).not.toContain("Infinity");

    const parsed = JSON.parse(json);
    expect(parsed).toEqual(report);
    expect(parsed.schemaVersion).toBe(1);
    expect(Object.keys(parsed.stages).sort()).toEqual(["chunkMs", "embedMs", "generateMs", "hybridSearchMs"]);
  });

  it("confirms Python RAG backend exposes matching chunking, embedding, hybrid retrieval, and prompt building stages", () => {
    const root = process.cwd();
    const ragPy = readFileSync(resolve(root, "src/python/engine/rag.py"), "utf8");
    const hybridPy = readFileSync(resolve(root, "src/python/engine/rag_hybrid.py"), "utf8");

    expect(ragPy).toContain("def chunk_text(");
    expect(ragPy).toContain("class VectorIndex:");
    expect(ragPy).toContain("def build_rag_prompt(");
    expect(hybridPy).toContain("class BM25Index:");
    expect(hybridPy).toContain("def reciprocal_rank_fusion(");
    expect(hybridPy).toContain("class HybridRagRetriever:");
    expect(hybridPy).toContain("class CrossEncoderReranker:");
  });
});
