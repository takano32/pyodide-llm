// T2533: Audit & regression tests for catalog models `hf-rakutenai-7b` (RakutenAI 7B)
// and `hf-cat-translate-7b` (CyberAgent CAT-Translate 7B) — split catalog consistency,
// pinned Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 / MIT license attribution,
// byte estimates, tokenizer/template/generation config, and 16 GB tier (> 8 GiB total footprint)
// / Chrome & Firefox (> 4 GiB weights) WebGPU buffer compatibility.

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

interface TargetModelSpec {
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
  license: string;
  makerId: string;
  family: string;
  architecture: string;
  paramsB: number;
  contextLength: number;
  generation: {
    steps: number;
    temperature: number;
    topp?: number;
    repetition_penalty?: number;
  };
  prompt: string;
  placeholder: string;
}

const TARGET_MODELS: readonly TargetModelSpec[] = [
  {
    id: "hf-rakutenai-7b",
    name: "RakutenAI 7B",
    download: 7_835_495_872,
    downloadGbLabel: "7.8 GB",
    converted: 8_300_000_000,
    convertedGbLabel: "8.3 GB",
    totalMbLabel: "8,600 MB",
    originalRepo: "Rakuten/RakutenAI-7B",
    ggufRepo: "mradermacher/RakutenAI-7B-GGUF",
    ggufRev: "1923f28f1f2fc603cd661999c93090a090296a0b",
    weights: "RakutenAI-7B.Q8_0.gguf",
    vocabRev: "eb61524c1ab1a7c656457bd68be4a423371cbacb",
    tokenizer: "tokenizer.model",
    license: "Apache License 2.0",
    makerId: "rakuten",
    family: "rakutenai",
    architecture: "mistral",
    paramsB: 7.0,
    contextLength: 32768,
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    prompt: "これからの流行りは",
    placeholder: "文章の書き出しを入力（例: 富士山は、）",
  },
  {
    id: "hf-cat-translate-7b",
    name: "CyberAgent CAT-Translate 7B",
    download: 7_955_662_016,
    downloadGbLabel: "8.0 GB",
    converted: 8_400_000_000,
    convertedGbLabel: "8.4 GB",
    totalMbLabel: "8,700 MB",
    originalRepo: "cyberagent/CAT-Translate-7b",
    ggufRepo: "mradermacher/CAT-Translate-7b-GGUF",
    ggufRev: "cd7d970bc61657ad36b7f7f392c1bd9527dfe4ad",
    weights: "CAT-Translate-7b.Q8_0.gguf",
    vocabRev: "e36edfc6858a9a6ba41f8d9fa34427f3d8461eca",
    tokenizer: "tokenizer.json",
    license: "MIT License",
    makerId: "cyberagent",
    family: "cat-translate",
    architecture: "qwen3",
    paramsB: 7.0,
    contextLength: 32768,
    generation: {
      steps: 0,
      temperature: 0,
    },
    prompt:
      "Translate the following Japanese text into English.\n\n富士山は日本でいちばん高い山で、夏には多くの人が登ります。",
    placeholder:
      "Translate the following Japanese text into English.\n\n{日本語の文} (or English into Japanese)",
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

describe.each(TARGET_MODELS)("T2533: catalog model $id ($name) audit", (spec) => {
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

  it("maintains consistent license attribution across original repo, GGUF repo, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(spec.license);
      expect(raw.licenses[repo]).toBe(spec.license);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const grouped = allSources.find((item) => item.repo === repo);
      expect(grouped).toBeDefined();
      expect(grouped?.license).toBe(spec.license);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(grouped?.names).toContain(expectedLabel);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(spec.ggufRepo);
    expect(pickerMeta.license).toBe(spec.license);
    expect(pickerMeta.makerId).toBe(spec.makerId);
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures tokenizer, template, prompt, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(spec.tokenizer);
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBeUndefined();
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);
    expect(filled("{prompt}", entry.prompt)).toBe(spec.prompt);
  });

  it("verifies download confirmation, 16 GB tier (> 8 GiB total footprint), and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Total footprint (8,600 MB / 8,700 MB) exceeds 8 GiB (8,589,934,592 B), so 8 GB warns and 16 GB fits.
    expect(spec.converted).toBeGreaterThan(4 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(16 * 1024 ** 3);

    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(spec.totalMbLabel);
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }

    // At DEVICE_MEMORY_CAP (8 GB), fits() is false (> 8 GiB), while weightsFor leaves dtype to worker (undefined).
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain(spec.totalMbLabel);
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(weightsFor(entry, null, 8)).toBeUndefined();

    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();
  });
});
