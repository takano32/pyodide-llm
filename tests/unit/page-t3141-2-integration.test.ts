import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  createLocalClient,
  formatCapabilityBadges,
  OpenAICompatError,
} from "../../src/page/public-api.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T3141.2: UI module wiring, capability badges & public OpenAI client entry", () => {
  it("wires all 5 previously unwired UI modules and public-api into src/page/main.ts", () => {
    const mainSrc = fs.readFileSync(path.join(ROOT, "src/page/main.ts"), "utf8");
    for (const mod of [
      "catalog-cache.ts",
      "prewarm.ts",
      "chat-windowing.ts",
      "asr-panel.ts",
      "tool-card.ts",
      "public-api.ts",
    ]) {
      expect(mainSrc).toContain(mod);
    }
  });

  it("formats and deduplicates support_report.py capability badges", () => {
    const badges = formatCapabilityBadges(["text", "vision", "Vision", "seq2seq", "translate", "custom_cap"]);
    expect(badges).toEqual([
      { id: "text", label: "Text" },
      { id: "vision", label: "Vision" },
      { id: "seq2seq", label: "Seq2Seq" },
      { id: "translate", label: "Translate" },
      { id: "custom_cap", label: "CUSTOM_CAP" },
    ]);
  });

  it("re-exports createLocalClient and OpenAICompatError from public-api.ts", () => {
    expect(typeof createLocalClient).toBe("function");
    expect(typeof OpenAICompatError).toBe("function");
  });
});
