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
const catalog: CatalogFile = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8"));
const byId = new Map(catalog.models.map((entry) => [entry.id, entry]));

const SAMPLE_T3045_IDS = [
  "hf-llama-3.1-8b-instruct-q4ks",
  "hf-gpt-oss-20b-richarderkhov-heresy-q4",
];

describe("T3045: Wave 8 batch 2 catalog expansion audit (1700+ milestone)", () => {
  it("contains at least 1721 models including sampled T3045 additions", () => {
    expect(catalog.models.length).toBeGreaterThanOrEqual(1721);
    for (const id of SAMPLE_T3045_IDS) {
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
});
