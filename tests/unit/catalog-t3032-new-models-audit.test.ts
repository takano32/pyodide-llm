import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

interface HfSource {
  repo: string;
  revision: string;
  weights: string;
  vocabulary?: {
    repo: string;
    revision: string;
    tokenizer: string;
  };
}

interface CatalogEntry {
  id: string;
  name: string;
  group: string;
  note: string;
  japanese: boolean;
  thinks?: boolean;
  original?: string;
  hf?: HfSource;
  generation?: {
    thinking?: number;
  };
}

interface CatalogFile {
  models: CatalogEntry[];
  licenses: Record<string, string>;
}

const CATALOG_PATH = path.resolve("catalog/models.json");
const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as CatalogFile;
const byId = new Map(catalog.models.map((entry) => [entry.id, entry]));

const SAMPLE_T3032_IDS = [
  "hf-hyperclovax-seed-1.5b-q4",
  "hf-eurollm-9b-instruct-q4",
  "hf-kanana-2-3b-instruct-q4",
  "hf-tinyswallow-1.5b-instruct-q4",
  "hf-cat-translate-7b-q4",
  "hf-llm-jp-4-8b-thinking-q4",
  "hf-qwen3-swallow-8b-sft-v0.2-q4",
  "hf-openthinker3-7b-q4",
  "hf-s1.1-32b-iq2m",
  "hf-olympiccoder-7b-q4",
  "hf-acemath-7b-instruct-q4",
  "hf-deepcoder-14b-preview-q4",
  "hf-seed-coder-8b-instruct-q4",
  "hf-qwen3-coder-30b-a3b-iq2m",
];

describe("T3032: Wave 2 batch 1 catalog expansion audit", () => {
  it("contains at least 636 models including all sampled T3032 additions", () => {
    expect(catalog.models.length).toBeGreaterThanOrEqual(636);
    for (const id of SAMPLE_T3032_IDS) {
      const entry = byId.get(id);
      expect(entry, `missing ${id}`).toBeDefined();
      if (!entry) continue;
      expect(entry.group).toBe("hf");
      expect(entry.hf?.weights.endsWith(".gguf")).toBe(true);
      expect(entry.hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(entry.hf?.vocabulary?.revision).toMatch(/^[0-9a-f]{40}$/);
      const repo = entry.hf?.repo;
      expect(repo ? catalog.licenses[repo] : undefined).toBeTruthy();
    }
  });

  it("enforces thinking metadata consistency on T3032 reasoning models", () => {
    const thinkingIds = [
      "hf-llm-jp-4-8b-thinking-q4",
      "hf-cat-thinking-8b-q4",
      "hf-elyza-thinking-1.0-qwen-32b-q2",
      "hf-openthinker3-7b-q4",
      "hf-s1.1-32b-iq2m",
      "hf-deepscaler-1.5b-preview-q4",
    ];
    for (const id of thinkingIds) {
      const entry = byId.get(id);
      expect(entry, `missing ${id}`).toBeDefined();
      if (!entry) continue;
      expect(entry.thinks).toBe(true);
      expect(entry.generation?.thinking).toBe(3584);
      expect(entry.note.startsWith("thinks")).toBe(true);
    }
  });
});
