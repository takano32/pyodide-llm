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
const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as CatalogFile;
const byId = new Map(catalog.models.map((entry) => [entry.id, entry]));

const SAMPLE_T3037_IDS = [
  "hf-granite-3.0-8b-instruct-q80",
  "hf-translategemma-4b-it-q4",
];

describe("T3037: Wave 4 batch 2 catalog expansion audit (1000+ milestone)", () => {
  it("contains at least 1067 models including sampled T3037 additions", () => {
    expect(catalog.models.length).toBeGreaterThanOrEqual(1067);
    for (const id of SAMPLE_T3037_IDS) {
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
