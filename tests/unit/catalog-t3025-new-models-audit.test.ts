import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

interface CatalogModel {
  id: string;
  family?: string;
  architecture?: string;
  japanese?: boolean;
  needs?: number;
  hf?: { repo?: string; weights?: string; vocabulary?: { repo?: string } };
}

const T3025_IDS = [
  "hf-plamo-3-translate-31b-q2",
  "hf-gemma-2-2b",
  "hf-phi-3.5-mini-instruct",
  "hf-granite-3.3-8b-instruct",
  "hf-phi-4",
  "hf-mistral-small-24b-2501-q2",
  "hf-qwen2.5-coder-32b-instruct-q2",
  "hf-deepseek-r1-qwen-32b-q2",
] as const;

describe("T3025: 8 new catalog models audit", () => {
  const raw = JSON.parse(readFileSync("catalog/models.json", "utf8")) as { models: CatalogModel[] };
  const byId = new Map(raw.models.map((m) => [m.id, m]));

  it("registers all 8 T3025 models in catalog/models.json with valid HF repos", () => {
    for (const id of T3025_IDS) {
      const m = byId.get(id);
      expect(m, `${id} missing from catalog/models.json`).toBeDefined();
      expect(m?.hf?.repo).toBeTruthy();
      expect(m?.hf?.weights).toMatch(/\.gguf$/);
    }
  });

  it("keeps japanese flag and memory requirements consistent", () => {
    expect(byId.get("hf-plamo-3-translate-31b-q2")?.japanese).toBe(true);
    expect(byId.get("hf-phi-4")?.needs).toBe(16);
    expect(byId.get("hf-qwen2.5-coder-32b-instruct-q2")?.needs).toBe(16);
    expect(byId.get("hf-deepseek-r1-qwen-32b-q2")?.needs).toBe(16);
  });
});
