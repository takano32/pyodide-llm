// T2524: Audit & regression tests for catalog models `hf-elyza-japanese-llama-2-7b-instruct`
// and `hf-elyza-japanese-llama-2-7b-fast-instruct` — split catalog consistency, pinned Hugging Face
// GGUF & vocabulary fetch URLs, Llama 2 Community License attribution, byte estimates,
// ELYZA Llama-2 template/tokenizer config, and desktop/Chrome-Firefox memory & WebGPU limits.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { ELYZA_LLAMA2 } from "../../src/models/formats.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, MODELS, sourceOf, sources } from "../../src/models/listed.ts";
import {
  asksBefore,
  devicesOf,
  exceedsMaxBuffer,
  fits,
  MOBILE_MAX_BUFFER_BYTES,
  memoryWarning,
  modelBytes,
  PAGE_MEMORY,
  requiredMemoryGb,
  SIX_OF_EIGHT,
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const EXPECTED_LICENSE = "Llama 2 Community License";

interface ElyzaModelSpec {
  id: string;
  name: string;
  download: number;
  downloadGbLabel: string;
  converted: number;
  convertedGbLabel: string;
  totalMbLabel: string;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weights: string;
  vocabRev: string;
  tokenizer: string;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
  };
}

const TARGET_MODELS: readonly ElyzaModelSpec[] = [
  {
    id: "hf-elyza-japanese-llama-2-7b-instruct",
    name: "ELYZA-japanese-Llama-2 7B instruct",
    download: 7_161_089_920,
    downloadGbLabel: "7.2 GB",
    converted: 7_600_000_000,
    convertedGbLabel: "7.6 GB",
    totalMbLabel: "7,900 MB",
    originalRepo: "elyza/ELYZA-japanese-Llama-2-7b-instruct",
    ggufRepo: "mmnga/ELYZA-japanese-Llama-2-7b-instruct-gguf",
    ggufRev: "2d708f9c52bde588049a494e95b986f5bedba76f",
    weights: "ELYZA-japanese-Llama-2-7b-instruct-q8_0.gguf",
    vocabRev: "48fa08b3098a23d3671e09565499a4cfbaff1923",
    tokenizer: "tokenizer.model",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
  },
  {
    id: "hf-elyza-japanese-llama-2-7b-fast-instruct",
    name: "ELYZA-japanese-Llama-2 7B fast instruct",
    download: 7_274_877_600,
    downloadGbLabel: "7.3 GB",
    converted: 7_700_000_000,
    convertedGbLabel: "7.7 GB",
    totalMbLabel: "8,000 MB",
    originalRepo: "elyza/ELYZA-japanese-Llama-2-7b-fast-instruct",
    ggufRepo: "mmnga/ELYZA-japanese-Llama-2-7b-fast-instruct-gguf",
    ggufRev: "0f0072a80fd0bebc6a49ee2f970df726513c10c6",
    weights: "ELYZA-japanese-Llama-2-7b-fast-instruct-q8_0.gguf",
    vocabRev: "89de33d1ad568855853196802aeaecd799c6586f",
    tokenizer: "tokenizer.json",
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.9,
      repetition_penalty: 1,
    },
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (!isRecord(parsed) || !Array.isArray(parsed.models) || !isRecord(parsed.licenses)) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return { model: found, licenses: parsed.licenses };
}

describe.each(TARGET_MODELS)("T2524: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const raw = loadRawCatalogModel(spec.id);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === spec.id)).toBe(true);
    expect(entryOf(spec.id)).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.family).toBe("elyza");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(7.0);
    expect(entry.context_length).toBe(8192);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(spec.download);
    expect(raw.model.converted).toBe(spec.converted);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${spec.downloadGbLabel} (GGUF)`);
    expect(entry.note).toContain(`int8 ${spec.convertedGbLabel}`);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and vocabulary fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRev,
      weights: spec.weights,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRev,
        tokenizer: spec.tokenizer,
      },
    });
    expect(sourceOf(entry)).toBe(spec.ggufRepo);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${spec.originalRepo}/resolve/${spec.vocabRev}/${spec.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.originalRepo}/resolve/${spec.vocabRev}/${spec.tokenizer}`,
    );
  });

  it("maintains consistent Llama 2 Community License attribution across both repos and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const grouped = allSources.find((item) => item.repo === repo);
      expect(grouped).toBeDefined();
      expect(grouped?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(grouped?.names).toContain(expectedLabel);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(spec.ggufRepo);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("elyza");
    expect(pickerMeta.familyId).toBe("elyza");
  });

  it("configures ELYZA Llama-2 instruction template, tokenizer, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(spec.tokenizer);
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(ELYZA_LLAMA2);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain("[INST] <<SYS>>\nあなたは誠実で優秀な日本人のアシスタントです。\n<</SYS>>");
    expect(rendered.endsWith(`${entry.prompt} [/INST] `)).toBe(true);
  });

  it("verifies download confirmation, desktop/Chrome-Firefox tier, and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(spec.converted * SIX_OF_EIGHT, 0);

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Total footprint (7,900 MB / 8,000 MB) exceeds <=4 GB half-budgets, fits at DEVICE_MEMORY_CAP (8 GB) & 16 GB.
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(4 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(spec.totalMbLabel);
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
  });
});
