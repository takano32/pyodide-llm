import { describe, expect, it } from "vitest";
import {
  type HistoryStorageBackend,
  type PersistedHistoryBundle,
  ThreadStore,
  titleFromPrompt,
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

describe("T2888: local conversation auto-title generation (titleFromPrompt)", () => {
  it("handles empty, whitespace-only, and URL-only prompts gracefully", () => {
    expect(titleFromPrompt("")).toBe("New chat");
    expect(titleFromPrompt("   \n\t\r\n  ")).toBe("New chat");
    expect(titleFromPrompt("https://example.com/docs/reference?v=1")).toBe("New chat");
  });

  it("handles code-only fenced blocks gracefully and extracts prose when mixed with fences", () => {
    expect(titleFromPrompt("```python\nprint('hello')\n```")).toBe("Code (python)");
    expect(titleFromPrompt("```\nconst x = 1;\n```")).toBe("Code snippet");
    expect(titleFromPrompt("~~~rust\nfn main() {}\n~~~")).toBe("Code (rust)");
    expect(titleFromPrompt("```ts\nconst partial = true;")).toBe("Code (ts)");

    const mixed = [
      "```ts",
      "const broken = fetch('/api');",
      "```",
      "Why does this fetch call fail in a Service Worker?",
    ].join("\n");
    expect(titleFromPrompt(mixed, 60)).toBe("Why does this fetch call fail in a Service Worker?");
    expect(titleFromPrompt(mixed)).toBe("Why does this fetch call fail in a Service…");
  });

  it("strips Markdown syntax, link URLs, bare URLs, and excess whitespace", () => {
    const prompt = [
      "## **Fix** [WebGPU shader](https://example.com/wgsl) bug",
      "> Please inspect `matmul.wgsl` and see https://github.com/org/repo/issues/12",
      "- check   alignment",
    ].join("\n");

    const title = titleFromPrompt(prompt, 80);
    expect(title).toBe("Fix WebGPU shader bug Please inspect matmul.wgsl and see check alignment");
    expect(title).not.toContain("https://");
    expect(title).not.toContain("##");
    expect(title).not.toContain("**");
    expect(title).not.toContain("`");
  });

  it("truncates English prompts at clean word boundaries without cutting words mid-token", () => {
    const prompt = "Explain how WebGPU compute shader subgroup reductions improve matrix multiplication";
    const title = titleFromPrompt(prompt, 40);
    expect(title.endsWith("…")).toBe(true);
    expect(title.length).toBeLessThanOrEqual(41);
    // Should not cut "subgroup" into "subgr…"
    expect(title).toBe("Explain how WebGPU compute shader…");
  });

  it("preserves Japanese/CJK boundaries and avoids splitting UTF-16 surrogate pairs", () => {
    const jaShort = "日本語の議事録を3つの箇条書きで要約してください";
    expect(titleFromPrompt(jaShort)).toBe(jaShort);

    const jaLong =
      "ローカル環境でWebGPU推論のパフォーマンスを計測してボトルネックを特定するための手順を教えてください";
    const truncated = titleFromPrompt(jaLong, 24);
    expect(truncated).toBe(`${jaLong.slice(0, 24)}…`);

    // Emoji surrogate pair right across the 12-char boundary (11 ASCII chars + 2-code-unit emoji)
    const withEmoji = "Hello world🚀 launches today";
    const emojiTitle = titleFromPrompt(withEmoji, 12);
    expect(emojiTitle).toBe("Hello world…");
    // Ensure no lone UTF-16 high surrogate remains
    for (let i = 0; i < emojiTitle.length; i += 1) {
      const code = emojiTitle.charCodeAt(i);
      expect(code < 0xd800 || code > 0xdbff).toBe(true);
    }
  });

  it("auto-generates cleaned thread titles on the first user message in ThreadStore", async () => {
    const store = new ThreadStore(createMemoryBackend());
    await store.init();

    const first = await store.appendMessage(
      "user",
      '```json\n{"a":1}\n```\nSummarize [this report](https://example.com/r) in Japanese',
    );
    expect(first.title).toBe("Summarize this report in Japanese");

    // Subsequent messages must not overwrite the established title
    const second = await store.appendMessage("assistant", "Here is the summary...");
    expect(second.title).toBe("Summarize this report in Japanese");

    // Explicitly named threads keep their custom title
    await store.createThread("Custom Title");
    const custom = await store.appendMessage("user", "Another prompt");
    expect(custom.title).toBe("Custom Title");
  });
});
