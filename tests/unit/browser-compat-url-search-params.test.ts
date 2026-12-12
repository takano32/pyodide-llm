// tests/unit/browser-compat-url-search-params.test.ts (T2796):
// Cross-browser compatibility tests for URL searchParams Japanese & long query encode/decode round-trip.

import { describe, expect, it } from "vitest";
import { addressWith } from "../../src/page/parameters.ts";
import {
  buildPresetShareUrl,
  readPresetFromSearch,
  PRESET_SCHEMA_VERSION,
  PresetValidationError,
} from "../../src/page/presets.ts";

describe("Cross-browser URL searchParams Japanese & long query round-trip (T2796)", () => {
  it("round-trips Japanese, emoji, and reserved URL chars (+, &, =, %, #) via addressWith()", () => {
    const promptText = "日本語プロンプト + 記号 & = % # 🚀 改行\nテスト";
    const nextHref = addressWith("https://example.test/pyodide-llm/", {
      prompt: promptText,
      model: "llm-jp-3-150m",
    });
    const parsed = new URL(nextHref);
    expect(parsed.searchParams.get("prompt")).toBe(promptText);
    expect(parsed.searchParams.get("model")).toBe("llm-jp-3-150m");

    // Removing a parameter leaves the other intact
    const cleared = new URL(addressWith(nextHref, { prompt: null }));
    expect(cleared.searchParams.get("prompt")).toBeNull();
    expect(cleared.searchParams.get("model")).toBe("llm-jp-3-150m");
  });

  it("round-trips long Japanese system prompts (~2,500 chars) via buildPresetShareUrl / readPresetFromSearch", () => {
    const longPrompt = "あなたは正確な日本語で回答する技術アシスタントです。".repeat(80);
    const preset = {
      schema_version: PRESET_SCHEMA_VERSION,
      name: "長文日本語テスト",
      model: "gemma-2b",
      system_prompt: longPrompt,
      temperature: 0.6,
      top_p: 0.9,
      top_k: 40,
      max_tokens: 512,
      repeat_penalty: 1.05,
    };

    const shareUrl = buildPresetShareUrl("https://example.test/pyodide-llm/", preset);
    const parsedUrl = new URL(shareUrl);
    const restored = readPresetFromSearch(parsedUrl.search);
    expect(restored).not.toBeNull();
    expect(restored?.name).toBe(preset.name);
    expect(restored?.system_prompt).toBe(longPrompt);
  });

  it("rejects oversized preset query strings exceeding MAX_ENCODED_QUERY_LENGTH", () => {
    const huge = `?preset=${"A".repeat(20_000)}`;
    expect(() => readPresetFromSearch(huge)).toThrow(PresetValidationError);
  });
});
