// tests/unit/expanded-prompt-preview.test.ts (T1377)
import { describe, expect, it } from "vitest";
import {
  buildExpandedPromptPreview,
  ExpandedPromptPreviewStore,
  renderExpandedPromptPreviewHtml,
} from "../../src/page/diagnostics.ts";

describe("T1377 diagnostics expanded prompt preview", () => {
  it("counts special tokens, visualizes control chars, and escapes HTML safely", () => {
    const raw = "<|im_start|>user\nHello <script>alert(1)</script>\x00<|im_end|>\n<|im_start|>assistant\n";
    const preview = buildExpandedPromptPreview(raw, { modelId: "qwen3.5", now: 1_700_000_000_000 });
    expect(preview.specialTokenCount).toBe(3);
    expect(preview.previewText).toContain("\\x00");
    expect(preview.truncated).toBe(false);

    const htmlJa = renderExpandedPromptPreviewHtml(preview, "ja");
    expect(htmlJa).toContain("展開済みプロンプト");
    expect(htmlJa).toContain("&lt;script&gt;alert(1)&lt;/script&gt;");
    expect(htmlJa).not.toContain("<script>");

    const htmlEn = renderExpandedPromptPreviewHtml(preview, "en");
    expect(htmlEn).toContain("Expanded Prompt");
  });

  it("truncates long prompts cleanly and maintains bounded ring-buffer history", () => {
    const store = new ExpandedPromptPreviewStore(2);
    store.record("first", { modelId: "m1" });
    store.record("second", { modelId: "m2" });
    const latest = store.record("x".repeat(500), { modelId: "m3", maxChars: 100 });

    expect(latest.truncated).toBe(true);
    expect(latest.previewText).toHaveLength(100);
    expect(store.list().map((e) => e.modelId)).toEqual(["m2", "m3"]);
    expect(store.latest()?.modelId).toBe("m3");

    const html = renderExpandedPromptPreviewHtml(latest, "ja");
    expect(html).toContain("表示上限");

    store.clear();
    expect(store.list()).toHaveLength(0);
  });
});
