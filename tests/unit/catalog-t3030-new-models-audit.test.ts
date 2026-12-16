import { describe, expect, it } from "vitest";
import { LICENSES, MODELS, memoryWarning, modelBytes } from "../../src/models.ts";

const T3030_SPOT_IDS = [
  "hf-qwen3.8-27b-iq2m",
  "hf-qwen3.6-35b-a3b-iq2m",
  "hf-qwen2.5-14b-instruct-1m-q4",
  "hf-deepseek-coder-1.3b-instruct-q4",
  "hf-deepseek-r1-qwen-32b-iq2m",
  "hf-qwq-bakeneko-32b-iq3xxs",
  "hf-gpt-oss-swallow-20b-rl-v0.1-iq4xs",
  "hf-llm-jp-4-33b-thinking-iq3xxs",
  "hf-ezo2.5-gemma-3-12b-it-preview-q4",
  "hf-elyza-thinking-1.0-qwen-32b-iq3xxs",
  "hf-cat-translate-3.3b-beta-q4",
] as const;

describe("T3030: Qwen / DeepSeek & Japanese GGUF expansion audit", () => {
  it("registers representative T3030 models with pinned commits, licenses, and valid note suffixes", () => {
    const byId = new Map(MODELS.map((m) => [m.id, m]));
    expect(MODELS.length).toBeGreaterThanOrEqual(473);

    for (const id of T3030_SPOT_IDS) {
      const entry = byId.get(id);
      if (!entry) throw new Error(`missing ${id}`);
      expect(entry.hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(entry.hf?.vocabulary?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(LICENSES[entry.hf?.repo ?? ""]).toBeTruthy();
      expect(LICENSES[entry.hf?.vocabulary?.repo ?? ""]).toBeTruthy();

      const needsDesktop = memoryWarning(entry, 4) !== "";
      expect(entry.note.includes(" · desktop only")).toBe(needsDesktop);
      const bytes = modelBytes(entry);
      const needsWideBrowsers = Boolean(entry.wide) || (bytes !== undefined && bytes > 2 ** 32);
      expect(entry.note.includes(" · Chrome and Firefox")).toBe(needsWideBrowsers);
    }
  });
});
