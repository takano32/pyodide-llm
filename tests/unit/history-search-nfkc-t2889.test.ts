import { describe, expect, it } from "vitest";
import {
  type HistoryStorageBackend,
  type PersistedHistoryBundle,
  ThreadStore,
  buildHistoryHighlightSegments,
  findHistoryHighlightRanges,
  matchesHistoryQuery,
  normalizeHistorySearchText,
} from "../../src/page/history.ts";

function createMemoryBackend(): HistoryStorageBackend {
  let stored: PersistedHistoryBundle | null = null;
  return {
    async read(): Promise<PersistedHistoryBundle | null> {
      return stored;
    },
    async write(bundle: PersistedHistoryBundle): Promise<void> {
      stored = bundle;
    },
  };
}

describe("T2889: history search NFKC/kana normalization and safe highlight segments", () => {
  it("normalizes fullwidth/halfwidth, case, katakana/hiragana, and small/large kana", () => {
    expect(normalizeHistorySearchText("ＷｅｂＧＰＵ　１２３")).toBe("webgpu 123");
    expect(normalizeHistorySearchText("ﾊﾟｿｺﾝ")).toBe(normalizeHistorySearchText("パソコン"));
    expect(normalizeHistorySearchText("ｶﾞｲﾄﾞ")).toBe(normalizeHistorySearchText("がいど"));
    expect(normalizeHistorySearchText("プログラミング")).toBe(
      normalizeHistorySearchText("ぷろぐらみんぐ"),
    );
    expect(normalizeHistorySearchText("チュートリアル")).toBe(
      normalizeHistorySearchText("ちゆーとりある"),
    );
    expect(normalizeHistorySearchText("キャノン")).toBe(normalizeHistorySearchText("キヤノン"));
  });

  it("matches queries across Japanese and ASCII width/case/kana variations", () => {
    expect(matchesHistoryQuery("ＷｅｂＧＰＵのﾁｭｰﾄﾘｱﾙ", "webgpu")).toBe(true);
    expect(matchesHistoryQuery("ローカルﾊﾟｿｺﾝ設定ガイド", "パソコン")).toBe(true);
    expect(matchesHistoryQuery("ローカルパソコン設定ガイド", "ﾊﾟｿｺﾝ")).toBe(true);
    expect(matchesHistoryQuery("ローカル環境での推論", "ちゅう")).toBe(false);
    expect(matchesHistoryQuery("ローカル環境での推論", "   ")).toBe(false);
  });

  it("maps normalized highlight ranges back to exact original string indices", () => {
    const text = "新しいﾊﾟｿｺﾝとＷｅｂＧＰＵで推論する";
    const segments = buildHistoryHighlightSegments(text, "パソコン");
    expect(segments).toEqual([
      { text: "新しい", matched: false },
      { text: "ﾊﾟｿｺﾝ", matched: true },
      { text: "とＷｅｂＧＰＵで推論する", matched: false },
    ]);
    expect(segments.map((s) => s.text).join("")).toBe(text);

    const webgpuRanges = findHistoryHighlightRanges(text, "webgpu");
    expect(webgpuRanges.length).toBe(1);
    const first = webgpuRanges[0];
    expect(first).toBeDefined();
    if (first) {
      expect(text.slice(first.start, first.end)).toBe("ＷｅｂＧＰＵ");
    }
  });

  it("highlights multiple occurrences and never injects raw HTML", () => {
    const raw = '<script>alert(1)</script> WebGPU & ｗｅｂｇｐｕ';
    const segments = buildHistoryHighlightSegments(raw, "WEBGPU");
    expect(segments).toEqual([
      { text: "<script>alert(1)</script> ", matched: false },
      { text: "WebGPU", matched: true },
      { text: " & ", matched: false },
      { text: "ｗｅｂｇｐｕ", matched: true },
    ]);
    expect(segments.map((s) => s.text).join("")).toBe(raw);
  });

  it("handles empty or non-matching queries safely in highlight helpers", () => {
    const text = "日本語テキスト";
    expect(findHistoryHighlightRanges(text, "")).toEqual([]);
    expect(buildHistoryHighlightSegments(text, "   ")).toEqual([{ text, matched: false }]);
    expect(buildHistoryHighlightSegments("", "test")).toEqual([]);
  });

  it("filters ThreadStore threads and builds highlight matches across title and messages", async () => {
    const store = new ThreadStore(createMemoryBackend());
    await store.init();

    await store.createThread("ＷｅｂＧＰＵ ﾁｭｰﾄﾘｱﾙ");
    await store.appendMessage("user", "ﾊﾟｿｺﾝでローカル推論を実行したい");
    await store.appendMessage("assistant", "ﾊﾟｿｺﾝ向けのWebGPU設定を確認します");

    await store.createThread("Python サンプル");
    await store.appendMessage("user", "NumPy の行列演算について");

    const hitsByWidth = store.search("webgpu");
    expect(hitsByWidth.map((t) => t.title)).toEqual(["ＷｅｂＧＰＵ ﾁｭｰﾄﾘｱﾙ"]);

    const hitsByKana = store.search("パソコン");
    expect(hitsByKana.map((t) => t.title)).toEqual(["ＷｅｂＧＰＵ ﾁｭｰﾄﾘｱﾙ"]);

    const hitsBySmallKana = store.search("ちゆーとりある");
    expect(hitsBySmallKana.map((t) => t.title)).toEqual(["ＷｅｂＧＰＵ ﾁｭｰﾄﾘｱﾙ"]);

    const highlighted = store.searchWithHighlights("webgpu");
    expect(highlighted).toHaveLength(1);
    expect(highlighted[0]?.titleSegments).toEqual([
      { text: "ＷｅｂＧＰＵ", matched: true },
      { text: " ﾁｭｰﾄﾘｱﾙ", matched: false },
    ]);
    expect(highlighted[0]?.matchedMessageCount).toBe(1);

    expect(store.search("   ")).toHaveLength(store.threads.value.length);
  });
});
