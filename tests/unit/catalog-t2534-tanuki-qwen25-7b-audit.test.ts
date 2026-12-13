// T2534: Audit & regression tests for catalog models `hf-tanuki-8b-dpo-v1.0`
// (Matsuo Lab Tanuki 8B) and `hf-qwen2.5-7b-instruct` (Alibaba Qwen2.5 7B Instruct) —
// split catalog consistency, pinned Hugging Face GGUF & vocabulary fetch URLs,
// Apache License 2.0 attribution, byte estimates, converter-managed template/tokenizer
// config, and 16 GB desktop / Chrome-Firefox memory & WebGPU maxBufferSize limits.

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
const EXPECTED_LICENSE = "Apache License 2.0";

interface ModelAuditSpec {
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
  vocab?: {
    repo: string;
    revision: string;
    tokenizer: string;
  };
  family: string;
  architecture: string;
  paramsB: number;
  contextLength: number;
  makerId: string;
  exceeds8GiBBuffer: boolean;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
  };
}

const TARGET_MODELS: readonly ModelAuditSpec[] = [
  {
    id: "hf-tanuki-8b-dpo-v1.0",
    name: "Matsuo Lab Tanuki 8B",
    download: 7_984_193_888,
    downloadGbLabel: "8.0 GB",
    converted: 8_500_000_000,
    convertedGbLabel: "8.5 GB",
    totalMbLabel: "8,800 MB",
    originalRepo: "weblab-GENIAC/Tanuki-8B-dpo-v1.0",
    ggufRepo: "team-hatakeyama-phase2/Tanuki-8B-dpo-v1.0-GGUF",
    ggufRev: "d3e6436bf6256612bf9c7f8647826b326f7e07e8",
    weights: "Tanuki-8B-dpo-v1.0-Q8_0.gguf",
    vocab: {
      repo: "weblab-GENIAC/Tanuki-8B-dpo-v1.0",
      revision: "e2f8d17243f709043b18c24d88c3d7853749859c",
      tokenizer: "tokenizer.json",
    },
    family: "tanuki",
    architecture: "llama",
    paramsB: 8.0,
    contextLength: 4096,
    makerId: "matsuo-lab",
    exceeds8GiBBuffer: false,
    generation: {
      steps: 0,
      temperature: 0.5,
      topp: 1,
      repetition_penalty: 1,
    },
  },
  {
    id: "hf-qwen2.5-7b-instruct",
    name: "Alibaba Qwen2.5 7B Instruct",
    download: 8_098_525_888,
    downloadGbLabel: "8.1 GB",
    converted: 8_600_000_000,
    convertedGbLabel: "8.6 GB",
    totalMbLabel: "8,900 MB",
    originalRepo: "Qwen/Qwen2.5-7B-Instruct",
    ggufRepo: "bartowski/Qwen2.5-7B-Instruct-GGUF",
    ggufRev: "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031",
    weights: "Qwen2.5-7B-Instruct-Q8_0.gguf",
    family: "qwen2.5",
    architecture: "qwen2",
    paramsB: 7.0,
    contextLength: 32768,
    makerId: "alibaba",
    exceeds8GiBBuffer: true,
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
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

describe.each(TARGET_MODELS)("T2534: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);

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

  it("pins valid Hugging Face GGUF weights and optional vocabulary fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual(
      spec.vocab
        ? {
            repo: spec.ggufRepo,
            revision: spec.ggufRev,
            weights: spec.weights,
            vocabulary: spec.vocab,
          }
        : {
            repo: spec.ggufRepo,
            revision: spec.ggufRev,
            weights: spec.weights,
          },
    );
    expect(sourceOf(entry)).toBe(spec.ggufRepo);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );

    if (spec.vocab) {
      expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
      expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
      expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);
      const vocabUrl = new URL(
        `https://huggingface.co/${spec.vocab.repo}/resolve/${spec.vocab.revision}/${spec.vocab.tokenizer}`,
      );
      expect(vocabUrl.protocol).toBe("https:");
      expect(vocabUrl.hostname).toBe("huggingface.co");
      expect(vocabUrl.pathname).toBe(
        `/${spec.vocab.repo}/resolve/${spec.vocab.revision}/${spec.vocab.tokenizer}`,
      );
    } else {
      expect(entry.hf?.vocabulary).toBeUndefined();
    }
  });

  it("maintains consistent Apache License 2.0 attribution across both repos and sources()", () => {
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
    expect(pickerMeta.makerId).toBe(spec.makerId);
    expect(pickerMeta.familyId).toBe(spec.family);
  });

  it("uses converter-supplied chat template, clean options, and verified sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual(spec.generation);
    // Both GGUF entries rely on the converter-extracted GGUF chat template rather than a static override.
    expect(entry.template).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies download confirmation, 16 GB desktop/Chrome-Firefox tier, and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(spec.converted * SIX_OF_EIGHT, 0);

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Total footprint (8,800 MB / 8,900 MB) exceeds 8 GiB (8,589 MB), so <=8 GB warns and 16 GB fits.
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4, 8]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(spec.totalMbLabel);
    }
    for (const lowGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }
    for (const memGb of [8, 16, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    for (const okGb of [16, undefined]) {
      expect(fits(entry, okGb, true)).toBe(true);
      expect(fits(entry, okGb, false)).toBe(true);
      expect(memoryWarning(entry, okGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(spec.exceeds8GiBBuffer);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
  });
});
