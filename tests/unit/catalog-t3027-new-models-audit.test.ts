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

const T3027_IDS = [
  "hf-lfm2-1.2b-q4",
  "hf-lfm2-1.2b",
  "hf-lfm2.5-1.2b-instruct-q4",
  "hf-sarashina2.2-3b-instruct-q4",
  "hf-llm-jp-3-3.7b-instruct3-q4",
  "hf-llm-jp-3-7.2b-instruct3-q4",
  "hf-rakutenai-7b-instruct-q4",
  "hf-llama-3.1-swallow-8b-q4",
  "hf-llama-3-elyza-jp-8b-q4",
  "hf-qwen3-swallow-8b-rl-q4",
  "hf-qwen2.5-0.5b-instruct-q4",
  "hf-qwen2.5-1.5b-instruct-q4",
  "hf-qwen2.5-3b-instruct-q4",
  "hf-qwen2.5-7b-instruct-q4",
  "hf-qwen2.5-coder-3b-instruct-q4",
  "hf-qwen2.5-coder-7b-instruct-q4",
  "hf-qwen3-0.6b-q4",
  "hf-qwen3-1.7b-q4",
  "hf-qwen3-4b-q4",
  "hf-qwen3-8b-q4",
  "hf-qwen3-32b-iq2",
  "hf-qwen3.5-2b-q4",
  "hf-qwen3.5-4b-q4",
  "hf-qwen3.5-9b-q4",
  "hf-gemma-3-270m-q4",
  "hf-gemma-3-1b-q4",
  "hf-gemma-3-4b-q4",
  "hf-gemma-3-12b-iq2",
  "hf-gemma-2-2b-q4",
  "hf-llama-3.2-1b-instruct-q4",
  "hf-smollm2-1.7b-instruct-q4",
  "hf-smollm3-3b-q4",
  "hf-mistral-7b-instruct-v0.2-q4",
  "hf-mistral-7b-instruct-v0.3-q4",
  "hf-zephyr-7b-beta-q4",
  "hf-mixtral-8x7b-instruct-iq2",
  "hf-phi-3.5-mini-instruct-q4",
  "hf-phi-4-mini-instruct-q4",
  "hf-phi-3-medium-128k-instruct-q4",
  "hf-granite-3.1-2b-instruct-q4",
  "hf-granite-3.1-2b-instruct",
  "hf-granite-3.1-8b-instruct-q4",
  "hf-granite-3.2-2b-instruct-q4",
  "hf-granite-3.2-2b-instruct",
  "hf-granite-3.2-8b-instruct-q4",
  "hf-deepseek-coder-6.7b-instruct-q4",
  "hf-deepseek-coder-6.7b-instruct",
  "hf-deepseek-coder-v2-lite-instruct-q4",
  "hf-deepseek-r1-qwen-1.5b-q4",
  "hf-deepseek-r1-qwen-7b-q4",
  "hf-deepseek-r1-llama-8b-q4",
  "hf-deepseek-r1-0528-qwen3-8b-q4",
] as const;

describe("T3027: 52 new catalog models audit", () => {
  const raw = JSON.parse(readFileSync("catalog/models.json", "utf8")) as { models: CatalogModel[] };
  const byId = new Map(raw.models.map((m) => [m.id, m]));

  it("registers all 52 T3027 models in catalog/models.json with valid HF GGUF repos", () => {
    for (const id of T3027_IDS) {
      const m = byId.get(id);
      expect(m, `${id} missing from catalog/models.json`).toBeDefined();
      expect(m?.hf?.repo).toBeTruthy();
      expect(m?.hf?.weights).toMatch(/\.gguf$/i);
    }
  });

  it("keeps japanese, thinking, and memory requirements consistent", () => {
    expect(byId.get("hf-qwen3-swallow-8b-rl-q4")?.japanese).toBe(true);
    expect(byId.get("hf-qwen3-swallow-8b-rl-q4")?.thinks).toBe(true);
    expect(byId.get("hf-qwen3-32b-iq2")?.needs).toBe(16);
    expect(byId.get("hf-mixtral-8x7b-instruct-iq2")?.needs).toBe(16);
    expect(byId.get("hf-phi-3-medium-128k-instruct-q4")?.needs).toBe(16);
    expect(byId.get("hf-deepseek-coder-v2-lite-instruct-q4")?.needs).toBe(16);
  });
});
