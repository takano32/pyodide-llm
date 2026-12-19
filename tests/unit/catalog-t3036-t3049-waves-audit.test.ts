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

interface WaveSpec {
  describeTitle: string;
  testTitle: string;
  minModels: number;
  sampleIds: readonly string[];
}

const CATALOG_PATH = path.resolve("catalog/models.json");
const catalog: CatalogFile = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8"));
const byId = new Map(catalog.models.map((entry) => [entry.id, entry]));

const WAVE_SPECS: readonly WaveSpec[] = [
  {
    describeTitle: "T3036: Wave 4 batch 1 catalog expansion audit",
    testTitle: "contains at least 981 models including sampled T3036 additions",
    minModels: 981,
    sampleIds: ["hf-llama-3.1-swallow-8b-v0.5-q4", "hf-arctic-text2sql-r1-7b-q4"],
  },
  {
    describeTitle: "T3037: Wave 4 batch 2 catalog expansion audit (1000+ milestone)",
    testTitle: "contains at least 1067 models including sampled T3037 additions",
    minModels: 1067,
    sampleIds: ["hf-granite-3.0-8b-instruct-q80", "hf-translategemma-4b-it-q4"],
  },
  {
    describeTitle: "T3038: Wave 5 batch 1 catalog expansion audit",
    testTitle: "contains at least 1122 models including sampled T3038 additions",
    minModels: 1122,
    sampleIds: ["hf-qwen3-swallow-32b-rl-v0.2-iq3m", "hf-tinyswallow-1.5b-instruct-q5"],
  },
  {
    describeTitle: "T3039: Wave 5 batch 2 catalog expansion audit (1200+ milestone)",
    testTitle: "contains at least 1207 models including sampled T3039 additions",
    minModels: 1207,
    sampleIds: ["hf-llama-3.1-8b-stheno-v3.4-q4", "hf-hermes-2-theta-llama-3-8b-q4"],
  },
  {
    describeTitle: "T3040: Wave 6 batch 1 catalog expansion audit",
    testTitle: "contains at least 1295 models including sampled T3040 additions",
    minModels: 1295,
    sampleIds: ["hf-qwen3-ezo-8b-yoyo-slerp-q4", "hf-ezo-humanities-9b-gemma-2-it-q4"],
  },
  {
    describeTitle: "T3041: Wave 6 batch 2 catalog expansion audit",
    testTitle: "contains at least 1380 models including sampled T3041 additions",
    minModels: 1380,
    sampleIds: ["hf-foundation-sec-1.1-8b-instruct-q4", "hf-llama-3.1-nemotron-8b-ultralong-2m-instruct-q4"],
  },
  {
    describeTitle: "T3042: Wave 7 batch 1 catalog expansion audit",
    testTitle: "contains at least 1468 models including sampled T3042 additions",
    minModels: 1468,
    sampleIds: ["hf-gemma-2-baku-2b-q4", "hf-llm-jp-4-8b-instruct-q5"],
  },
  {
    describeTitle: "T3043: Wave 7 batch 2 catalog expansion audit (1500+ milestone)",
    testTitle: "contains at least 1557 models including sampled T3043 additions",
    minModels: 1557,
    sampleIds: ["hf-toolace-2-llama-3.1-8b-q4", "hf-llama-xlam-2-8b-fc-r-q4"],
  },
  {
    describeTitle: "T3044: Wave 8 batch 1 catalog expansion audit",
    testTitle: "contains at least 1644 models including sampled T3044 additions",
    minModels: 1644,
    sampleIds: ["hf-qwen3.5-0.8b-japanese-sft-v2-q4", "hf-qwen-2.5-3b-text-to-sql-q4"],
  },
  {
    describeTitle: "T3045: Wave 8 batch 2 catalog expansion audit (1700+ milestone)",
    testTitle: "contains at least 1721 models including sampled T3045 additions",
    minModels: 1721,
    sampleIds: ["hf-llama-3.1-8b-instruct-q4ks", "hf-gpt-oss-20b-richarderkhov-heresy-q4"],
  },
  {
    describeTitle: "T3046: Wave 9 batch 1 catalog expansion audit (1800+ milestone)",
    testTitle: "contains at least 1821 models including sampled T3046 additions",
    minModels: 1821,
    sampleIds: ["hf-qwen3.5-0.8b-japanese-sft-v2-q4ks", "hf-qwen-4b-thai-reasoning-opus4.6-distilled-q5"],
  },
  {
    describeTitle: "T3047: Wave 9 batch 2 catalog expansion audit (1900+ milestone)",
    testTitle: "contains at least 1921 models including sampled T3047 additions",
    minModels: 1921,
    sampleIds: ["hf-cogito-v1-preview-llama-3b-q4", "hf-stablelm-2-zephyr-1-6b-q40"],
  },
  {
    describeTitle: "T3048: Wave 10 batch 1 catalog expansion audit (2000+ milestone)",
    testTitle: "contains at least 2021 models including sampled T3048 additions",
    minModels: 2021,
    sampleIds: ["hf-llama-3.1-swallow-8b-instruct-v0.5-q4ks", "hf-qwen3.5-9b-kimi-k3-distilled-q80"],
  },
  {
    describeTitle: "T3049: Wave 10 batch 2 catalog expansion audit (2100+ milestone)",
    testTitle: "contains at least 2121 models including sampled T3049 additions",
    minModels: 2121,
    sampleIds: ["hf-llama3-openbiollm-8b-q4ks", "hf-minicpm5-2b-q6k"],
  },
];

for (const spec of WAVE_SPECS) {
  describe(spec.describeTitle, () => {
    it(spec.testTitle, () => {
      expect(catalog.models.length).toBeGreaterThanOrEqual(spec.minModels);
      for (const id of spec.sampleIds) {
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
}
