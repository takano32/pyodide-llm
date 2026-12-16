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

const SAMPLE_T3035_IDS = [
  "hf-gemma-2-ataraxy-9b-q4",
  "hf-medgemma-2-26b-a4b-it-q3",
  "hf-dolphin3.0-llama3.1-8b-q4",
  "hf-solar-10.7b-instruct-v1.0-q4",
  "hf-functionary-small-v3.2-q4",
  "hf-nexusraven-v2-13b-q4",
  "hf-mistral-small-3.2-24b-instruct-2506-q4",
  "hf-biomistral-7b-q4",
  "hf-saul-7b-instruct-v1-q4",
  "hf-granite-4.0-micro-q4",
  "hf-lfm2.5-1.2b-jp-202606-q4",
  "hf-h2o-danube3-4b-chat-q4",
  "hf-stable-code-instruct-3b-q4",
  "hf-fox-1-1.6b-instruct-q4",
  "hf-phi-4-reasoning-plus-q3",
  "hf-gpt-oss-20b-q3",
];

describe("T3035: Wave 3 batch 2 catalog expansion audit", () => {
  it("contains at least 896 models including all sampled T3035 additions", () => {
    expect(catalog.models.length).toBeGreaterThanOrEqual(896);
    for (const id of SAMPLE_T3035_IDS) {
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

  it("preserves Japanese and thinking flags on T3035 specialized models", () => {
    const lfmJp = byId.get("hf-lfm2.5-1.2b-jp-202606-q4");
    expect(lfmJp?.japanese).toBe(true);
    expect(lfmJp?.note.includes("日本語")).toBe(true);

    for (const id of ["hf-phi-4-mini-reasoning-q3", "hf-phi-4-reasoning-plus-q3", "hf-phi-4-reasoning-iq4xs"]) {
      const entry = byId.get(id);
      expect(entry?.thinks).toBe(true);
      expect(entry?.generation?.thinking).toBe(3584);
      expect(entry?.note.startsWith("thinks")).toBe(true);
    }
  });
});
