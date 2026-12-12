// tests/unit/one-click-translation-handoff.test.ts (T1372)
import { describe, expect, it } from "vitest";
import {
  buildOneClickTranslationHandoff,
  detectTranslationDirection,
  formatOneClickTranslateLabel,
} from "../../src/page/translating.ts";

describe("T1372 one-click JA<->EN translation handoff", () => {
  it("routes English documents and replies to en-to-ja and Japanese text to ja-to-en", () => {
    expect(detectTranslationDirection("WebGPU compute shaders run locally in the browser.")).toBe("en-to-ja");
    expect(detectTranslationDirection("ブラウザ上でローカル推論を実行します。WebGPU対応。")).toBe("ja-to-en");
    expect(detectTranslationDirection("   ")).toBe("en-to-ja");
  });

  it("builds bounded handoff payloads with preferred model id and truncation flag", () => {
    const en = buildOneClickTranslationHandoff("Hello world.\r\nSecond line.");
    expect(en.direction).toBe("en-to-ja");
    expect(en.preferredModelId).toBe("firefox-en-ja");
    expect(en.prompt).toBe("Hello world.\nSecond line.");
    expect(en.truncated).toBe(false);

    const longText = "word ".repeat(100);
    const clipped = buildOneClickTranslationHandoff(longText, { maxChars: 150 });
    expect(clipped.truncated).toBe(true);
    expect(clipped.prompt.length).toBeLessThanOrEqual(150);
    expect(clipped.originalChars).toBe(longText.trim().length);
  });

  it("provides synchronized ja/en accessible labels and aria-labels", () => {
    const ja = formatOneClickTranslateLabel("en-to-ja", "ja");
    expect(ja.label).toContain("日本語");
    expect(ja.ariaLabel).toContain("オフライン");

    const en = formatOneClickTranslateLabel("ja-to-en", "en");
    expect(en.label).toBe("Translate to English");
    expect(en.ariaLabel).toContain("Japanese");
  });
});
