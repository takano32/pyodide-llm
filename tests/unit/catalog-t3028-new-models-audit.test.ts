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

const T3028_IDS = [
  "hf-lfm2-350m-q4",
  "hf-lfm2-350m",
  "hf-lfm2-700m-q4",
  "hf-lfm2.5-1.2b-thinking-q4",
  "hf-qwen2.5-coder-0.5b-instruct-q4",
  "hf-qwen2.5-coder-1.5b-instruct-q4",
  "hf-qwen2.5-math-1.5b-instruct-q4",
  "hf-qwen2.5-math-7b-instruct-q4",
  "hf-qwen3-4b-instruct-2507-q4",
  "hf-qwen3-4b-thinking-2507-q4",
  "hf-qwen3-30b-a3b-iq2",
  "hf-qwen3-30b-a3b-instruct-2507-iq2",
  "hf-qwen3-30b-a3b-thinking-2507-iq2",
  "hf-qwq-32b-iq2",
  "hf-qwen3.5-0.8b-q4",
  "hf-smollm2-135m-instruct-q4",
  "hf-smollm2-360m-instruct-q4",
  "hf-ministral-8b-instruct-2410-q4",
  "hf-mathstral-7b-v0.1-q4",
  "hf-codestral-22b-v0.1-q2",
  "hf-phi-4-mini-reasoning-q4",
  "hf-phi-4-mini-reasoning-q8",
  "hf-phi-4-reasoning-q4",
  "hf-phi-4-reasoning-plus-q4",
  "hf-deepseek-r1-qwen-14b-q4",
] as const;

describe("T3028: 25 new catalog models audit", () => {
  const raw = JSON.parse(readFileSync("catalog/models.json", "utf8")) as { models: CatalogModel[] };
  const byId = new Map(raw.models.map((m) => [m.id, m]));

  it("registers all 25 T3028 models in catalog/models.json with valid HF GGUF repos", () => {
    for (const id of T3028_IDS) {
      const m = byId.get(id);
      expect(m, `${id} missing from catalog/models.json`).toBeDefined();
      expect(m?.hf?.repo).toBeTruthy();
      expect(m?.hf?.weights).toMatch(/\.gguf$/i);
    }
  });

  it("keeps thinking and memory requirements consistent", () => {
    expect(byId.get("hf-lfm2.5-1.2b-thinking-q4")?.thinks).toBe(true);
    expect(byId.get("hf-qwq-32b-iq2")?.thinks).toBe(true);
    expect(byId.get("hf-qwq-32b-iq2")?.needs).toBe(16);
    expect(byId.get("hf-codestral-22b-v0.1-q2")?.needs).toBe(16);
    expect(byId.get("hf-phi-4-reasoning-q4")?.needs).toBe(16);
    expect(byId.get("hf-deepseek-r1-qwen-14b-q4")?.needs).toBe(16);
  });
});
