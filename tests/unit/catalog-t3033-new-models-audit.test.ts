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

const SAMPLE_T3033_IDS = [
  "hf-arcee-blitz-24b-iq4xs",
  "hf-hermes-2-pro-llama-3-8b-q4",
  "hf-deephermes-3-mistral-24b-iq4xs",
  "hf-neural-chat-7b-v3-3-q4",
  "hf-llama-3.1-tulu-3.1-8b-q4",
  "hf-gemma-4-12b-q4km",
  "hf-gemma-4-26b-a4b-q3km",
  "hf-lfm2-1.2b-rag-q4",
  "hf-lfm2.5-1.2b-jp-q8",
  "hf-smollm3-3b-iq4",
  "hf-granite-4.1-8b-q8",
  "hf-phi-4-reasoning-q2",
  "hf-minicpm4.1-8b-q8",
  "hf-pythia-12b-deduped-q8",
  "hf-stablelm-2-1.6b-chat-q4",
  "hf-qwen1.5-4b-chat-q4",
];

describe("T3033: Wave 2 batch 2 catalog expansion audit", () => {
  it("contains at least 725 models including all sampled T3033 additions", () => {
    expect(catalog.models.length).toBeGreaterThanOrEqual(725);
    for (const id of SAMPLE_T3033_IDS) {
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

  it("preserves Japanese and thinking flags on T3033 specialized models", () => {
    const lfmJp = byId.get("hf-lfm2.5-1.2b-jp-q8");
    expect(lfmJp?.japanese).toBe(true);
    expect(lfmJp?.note.includes("日本語")).toBe(true);

    for (const id of ["hf-phi-4-mini-reasoning-q2", "hf-phi-4-reasoning-q2"]) {
      const entry = byId.get(id);
      expect(entry?.thinks).toBe(true);
      expect(entry?.generation?.thinking).toBe(3584);
      expect(entry?.note.startsWith("thinks")).toBe(true);
    }
  });
});
