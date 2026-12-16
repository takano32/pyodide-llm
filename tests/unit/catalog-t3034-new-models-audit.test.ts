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

const SAMPLE_T3034_IDS = [
  "hf-qwen-sea-lion-v5-9b-q4",
  "hf-gemma-sea-lion-v5-e2b-q4",
  "hf-seallm-7b-v2-q80",
  "hf-llama-3.2-korean-bllossom-3b-q4",
  "hf-kanana-1.5-15.7b-a3b-instruct-q4",
  "hf-occiglot-7b-eu5-instruct-q4",
  "hf-marco-o1-q4",
  "hf-sky-t1-32b-flash-iq2m",
  "hf-bespoke-stratos-7b-q4",
  "hf-fin-r1-q4",
  "hf-huatuogpt-o1-7b-q4",
  "hf-xlam-2-3b-fc-r-q4",
  "hf-eurus-2-7b-prime-q4",
  "hf-deepseek-r1-0528-qwen3-8b-iq4xs",
];

describe("T3034: Wave 3 batch 1 catalog expansion audit", () => {
  it("contains at least 811 models including all sampled T3034 additions", () => {
    expect(catalog.models.length).toBeGreaterThanOrEqual(811);
    for (const id of SAMPLE_T3034_IDS) {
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

  it("enforces thinking metadata consistency on T3034 reasoning models", () => {
    for (const id of ["hf-marco-o1-q4", "hf-sky-t1-32b-flash-iq2m", "hf-fin-r1-q4", "hf-huatuogpt-o1-7b-q4"]) {
      const entry = byId.get(id);
      expect(entry, `missing ${id}`).toBeDefined();
      if (!entry) continue;
      expect(entry.thinks).toBe(true);
      expect(entry.generation?.thinking).toBe(3584);
      expect(entry.note.startsWith("thinks")).toBe(true);
    }
  });
});
