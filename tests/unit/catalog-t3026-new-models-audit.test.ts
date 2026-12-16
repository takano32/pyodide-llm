import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

interface CatalogModel {
  id: string;
  family?: string;
  architecture?: string;
  japanese?: boolean;
  needs?: number;
  thinks?: boolean;
  hf?: { repo?: string; weights?: string; vocabulary?: { repo?: string } };
}

const T3026_IDS = [
  "hf-shisa-v2-qwen2.5-7b-q4",
  "hf-shisa-v2-llama3.1-8b-q4",
  "hf-ezo-common-9b-gemma-2-q4",
  "hf-llm-jp-3-13b-instruct3-q4",
  "hf-sarashina2-13b-q4",
  "hf-deepseek-r1-qwen-32b-japanese-q2",
  "hf-rakutenai-2.0-8x7b-instruct-iq2",
  "hf-granite-3.3-2b-instruct-q4",
  "hf-granite-3.3-2b-instruct",
  "hf-llama-3.2-3b-instruct-q4",
  "hf-llama-3.1-8b-instruct-q4",
  "hf-gemma-2-9b-q4",
  "hf-gemma-3-12b-q4",
  "hf-gemma-3-27b-iq2",
  "hf-yi-1.5-6b-chat-q4",
  "hf-yi-1.5-6b-chat",
  "hf-yi-1.5-9b-chat-q4",
  "hf-yi-1.5-9b-chat",
  "hf-qwen3-0.6b-base",
  "hf-qwen2.5-math-1.5b-instruct",
  "hf-qwen3-1.7b-base",
  "hf-qwen1.5-1.8b-chat",
  "hf-qwen1.5-4b-chat",
  "hf-qwen3-4b-base",
  "hf-qwen2.5-math-7b-instruct",
  "hf-qwen1.5-7b-chat",
  "hf-qwen3-8b-base",
  "hf-deepseek-v2-lite-chat-q4",
  "hf-qwen2.5-32b-instruct-q2",
] as const;

describe("T3026: 29 new catalog models audit", () => {
  const raw = JSON.parse(readFileSync("catalog/models.json", "utf8")) as { models: CatalogModel[] };
  const byId = new Map(raw.models.map((m) => [m.id, m]));

  it("registers all 29 T3026 models in catalog/models.json with valid HF GGUF repos", () => {
    for (const id of T3026_IDS) {
      const m = byId.get(id);
      expect(m, `${id} missing from catalog/models.json`).toBeDefined();
      expect(m?.hf?.repo).toBeTruthy();
      expect(m?.hf?.weights).toMatch(/\.gguf$/i);
    }
  });

  it("keeps japanese, thinking, and memory requirements consistent", () => {
    expect(byId.get("hf-deepseek-r1-qwen-32b-japanese-q2")?.japanese).toBe(true);
    expect(byId.get("hf-deepseek-r1-qwen-32b-japanese-q2")?.thinks).toBe(true);
    expect(byId.get("hf-deepseek-r1-qwen-32b-japanese-q2")?.needs).toBe(16);
    expect(byId.get("hf-rakutenai-2.0-8x7b-instruct-iq2")?.needs).toBe(16);
    expect(byId.get("hf-gemma-3-27b-iq2")?.needs).toBe(16);
    expect(byId.get("hf-deepseek-v2-lite-chat-q4")?.needs).toBe(16);
    expect(byId.get("hf-qwen2.5-32b-instruct-q2")?.needs).toBe(16);
  });
});
