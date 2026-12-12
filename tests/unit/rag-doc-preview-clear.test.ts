// T1281: Verify per-document chunk & estimated token count preview and one-click clear-all UX in RAG panel.

import { describe, expect, it } from "vitest";
import {
  LocalRagStore,
  estimateRagTokens,
  renderRagDocChips,
} from "../../src/page/rag-panel.ts";

describe("RAG attached document chunk/token preview and clear-all button (T1281)", () => {
  it("estimates tokens for English, Japanese, and empty text deterministically", () => {
    expect(estimateRagTokens("")).toBe(0);
    expect(estimateRagTokens("   \n\t")).toBe(0);
    expect(estimateRagTokens("WebGPU shader dispatch")).toBeGreaterThanOrEqual(4);
    expect(estimateRagTokens("日本語のテキスト抽出テスト")).toBeGreaterThanOrEqual(12);
  });

  it("renders per-document chunk count, estimated token count, total summary, and Clear all button", () => {
    const store = new LocalRagStore();
    const docA = store.addDocument("guide.md", "Local WebGPU inference architecture guide. ".repeat(15));
    const docB = store.addDocument("notes.txt", "日本語の議事録サンプルデータです。".repeat(8));

    expect(docA.chunkCount).toBeGreaterThanOrEqual(1);
    expect(docA.estimatedTokens).toBeGreaterThan(0);
    expect(docB.estimatedTokens).toBeGreaterThan(0);

    const stats = store.getTotalStats();
    expect(stats.docCount).toBe(2);
    expect(stats.chunkCount).toBe(docA.chunkCount + docB.chunkCount);
    expect(stats.estimatedTokens).toBe((docA.estimatedTokens ?? 0) + (docB.estimatedTokens ?? 0));

    const html = renderRagDocChips(store.listDocuments());
    expect(html).toContain("guide.md");
    expect(html).toContain("notes.txt");
    expect(html).toContain("chunks");
    expect(html).toContain("tok");
    expect(html).toContain('data-rag-clear-all="1"');
    expect(html).toContain('aria-label="Clear all attached documents"');
    expect(html).toContain("Clear all");

    // Clearing all removes every chunk and yields empty chip HTML
    const removed = store.clearAll();
    expect(removed).toBe(stats.chunkCount);
    expect(store.listDocuments()).toEqual([]);
    expect(renderRagDocChips(store.listDocuments())).toBe("");
  });
});
