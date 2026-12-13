// T2886: Unit tests for partial-selection translation extraction & shortcut helpers in src/page/translating.ts

import { describe, expect, it } from "vitest";
import {
  buildSelectionTranslationShortcut,
  extractSelectedTextForTranslation,
} from "../../src/page/translating.ts";

describe("T2886: extractSelectedTextForTranslation", () => {
  it("normalizes line endings, strips zero-width/control chars, and collapses excess blank lines", () => {
    const raw = "  Hello\u200b world!\r\n\r\n\r\n\r\nSecond\u0007 paragraph.\ufeff  ";
    const extracted = extractSelectedTextForTranslation(raw);
    expect(extracted.empty).toBe(false);
    expect(extracted.truncated).toBe(false);
    expect(extracted.text).toBe("Hello world!\n\nSecond paragraph.");
    expect(extracted.originalChars).toBe(extracted.text.length);
  });

  it("returns empty=true for whitespace-only or control-only selections", () => {
    expect(extractSelectedTextForTranslation("   \r\n\t \u200b  ")).toEqual({
      text: "",
      truncated: false,
      originalChars: 0,
      empty: true,
    });
  });

  it("truncates safely without splitting trailing UTF-16 surrogate pairs", () => {
    const text = "abcd😀efgh";
    // '😀' occupies indices 4 and 5; cutting at 5 must drop the lone high surrogate
    const extracted = extractSelectedTextForTranslation(text, 5);
    expect(extracted.truncated).toBe(true);
    expect(extracted.text).toBe("abcd");
    expect(extracted.originalChars).toBe(text.length);
  });

  it("throws Error when maxChars is non-positive or non-integer", () => {
    expect(() => extractSelectedTextForTranslation("hello", 0)).toThrow("maxChars must be a positive integer");
    expect(() => extractSelectedTextForTranslation("hello", -5)).toThrow("maxChars must be a positive integer");
    expect(() => extractSelectedTextForTranslation("hello", 1.5)).toThrow("maxChars must be a positive integer");
  });
});

describe("T2886: buildSelectionTranslationShortcut", () => {
  it("routes English chat excerpts to EN->JA translation with optional Japanese form", () => {
    const shortcut = buildSelectionTranslationShortcut(
      "Speculative decoding verifies draft tokens in a single target forward pass.",
      { form: "polite", locale: "ja" },
    );
    expect(shortcut.ok).toBe(true);
    expect(shortcut.direction).toBe("en-to-ja");
    expect(shortcut.preferredModelId).toBe("firefox-en-ja");
    expect(shortcut.request).toEqual({ target: "ja", form: "polite" });
    expect(shortcut.buttonLabel).toBe("日本語に翻訳");
    expect(shortcut.buttonAriaLabel).toContain("日本語に翻訳");
  });

  it("routes Japanese chat excerpts to JA->EN translation and drops inapplicable Japanese form", () => {
    const shortcut = buildSelectionTranslationShortcut(
      "投機的デコーディングはドラフトモデルで候補トークンを先読みします。",
      { form: "plain", locale: "en" },
    );
    expect(shortcut.ok).toBe(true);
    expect(shortcut.direction).toBe("ja-to-en");
    expect(shortcut.preferredModelId).toBe("firefox-ja-en");
    expect(shortcut.request).toEqual({ target: "en" });
    expect(shortcut.buttonLabel).toBe("Translate to English");
  });

  it("marks empty selections ok=false so UI shortcuts do not fire on blank ranges", () => {
    const shortcut = buildSelectionTranslationShortcut("  \n\u200d  ");
    expect(shortcut.ok).toBe(false);
    expect(shortcut.text).toBe("");
    expect(shortcut.originalChars).toBe(0);
  });

  it("honors explicit direction override and maxChars truncation", () => {
    const shortcut = buildSelectionTranslationShortcut("Mixed 日本語 and English", {
      direction: "en-to-ja",
      maxChars: 10,
      locale: "en",
    });
    expect(shortcut.ok).toBe(true);
    expect(shortcut.truncated).toBe(true);
    expect(shortcut.text.length).toBeLessThanOrEqual(10);
    expect(shortcut.direction).toBe("en-to-ja");
    expect(shortcut.buttonLabel).toBe("Translate to Japanese");
  });
});
