// T2574: Audit & regression tests for catalog models `hf-qwen2.5-coder-3b-instruct`
// (Alibaba Qwen2.5 Coder 3B Instruct) and `hf-llama-3.2-3b-instruct`
// (Meta Llama 3.2 3B Instruct) — split catalog consistency, pinned Hugging Face
// Q8_0 GGUF & external vocabulary fetch URLs, Qwen Research / Llama 3.2 Community
// License attribution, byte estimates, ChatML vs. GGUF-extracted template &
// tokenizer config, and 8 GB desktop-only memory & 4 GiB WebGPU maxBufferSize fit.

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

interface ModelAuditSpec {
  id: string;
  name: string;
  license: string;
  download: number;
  downloadGbLabel: string;
  converted: number;
  convertedGbLabel: string;
  totalMbLabel: string;
  note: string;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weights: string;
  vocab: {
    repo: string;
    revision: string;
    tokenizer: string;
  };
  family: string;
  architecture: string;
  paramsB: number;
  contextLength: number;
  makerId: string;
  options: Record<string, unknown>;
  template?: string;
  prompt: string;
  placeholder: string;
}

const TARGET_MODELS: readonly ModelAuditSpec[] = [
  {
    id: "hf-qwen2.5-coder-3b-instruct",
    name: "Alibaba Qwen2.5 Coder 3B Instruct",
    license: "Qwen Research License Agreement",
    download: 3_285_476_608,
    downloadGbLabel: "3.3 GB",
    converted: 3_500_000_000,
    convertedGbLabel: "3.5 GB",
    totalMbLabel: "3,800 MB",
    note: "writes code · English · fetches 3.3 GB (GGUF) → int8 3.5 GB · desktop only",
    originalRepo: "Qwen/Qwen2.5-Coder-3B-Instruct",
    ggufRepo: "bartowski/Qwen2.5-Coder-3B-Instruct-GGUF",
    ggufRev: "7c137640ef0332dfedb229f2504c58d83ed4307a",
    weights: "Qwen2.5-Coder-3B-Instruct-Q8_0.gguf",
    vocab: {
      repo: "Qwen/Qwen2.5-Coder-3B-Instruct",
      revision: "488639f1ff808d1d3d0ba301aef8c11461451ec5",
      tokenizer: "tokenizer.json",
    },
    family: "qwen2.5",
    architecture: "qwen2",
    paramsB: 3.0,
    contextLength: 32768,
    makerId: "alibaba",
    options: {
      bos: 151643,
      stop_tokens: [151643, 151645],
    },
    template:
      "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    prompt: "Write a Python function that reverses a string.",
    placeholder: "Ask for code (e.g. Write a Python function that sorts a list.)",
  },
  {
    id: "hf-llama-3.2-3b-instruct",
    name: "Meta Llama 3.2 3B Instruct",
    license: "Llama 3.2 Community License",
    download: 3_421_899_296,
    downloadGbLabel: "3.4 GB",
    converted: 3_600_000_000,
    convertedGbLabel: "3.6 GB",
    totalMbLabel: "3,900 MB",
    note: "answers instructions · English · fetches 3.4 GB (GGUF) → int8 3.6 GB · desktop only",
    originalRepo: "meta-llama/Llama-3.2-3B-Instruct",
    ggufRepo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
    ggufRev: "5ab33fa94d1d04e903623ae72c95d1696f09f9e8",
    weights: "Llama-3.2-3B-Instruct-Q8_0.gguf",
    vocab: {
      repo: "unsloth/Llama-3.2-3B-Instruct",
      revision: "006f5dcd1393c3add266de40994ba96225e9689d",
      tokenizer: "tokenizer.json",
    },
    family: "llama-3.2",
    architecture: "llama",
    paramsB: 3.0,
    contextLength: 131072,
    makerId: "meta",
    options: {},
    prompt: "What will be popular next? Name three things.",
    placeholder: "Ask or instruct (e.g. What is the capital of Japan?)",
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

describe.each(TARGET_MODELS)("T2574: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.loaded).toBeUndefined();
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);
    expect(entry.thinks).toBeUndefined();

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.japanese).toBe(false);
    expect(raw.model.download).toBe(spec.download);
    expect(raw.model.converted).toBe(spec.converted);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toBe(spec.note);
    expect(entry.note).toContain(`${spec.downloadGbLabel} (GGUF)`);
    expect(entry.note).toContain(`int8 ${spec.convertedGbLabel}`);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).not.toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and external vocabulary fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRev,
      weights: spec.weights,
      vocabulary: spec.vocab,
    });
    expect(sourceOf(entry)).toBe(spec.ggufRepo);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/Q8_0\.gguf$/);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );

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
  });

  it("maintains consistent license attribution across all referenced repos and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    const licensedRepos = Array.from(
      new Set([spec.originalRepo, spec.ggufRepo, spec.vocab.repo]),
    );
    for (const repo of licensedRepos) {
      expect(LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(spec.license);
      expect(raw.licenses[repo]).toBe(spec.license);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();
    }

    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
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
    expect(pickerMeta.familyId).toBe(spec.family);
  });

  it("configures tokenizer options, chat template (explicit vs. GGUF-extracted), and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(spec.options);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);

    if (spec.template) {
      const rendered = filled(spec.template, entry.prompt);
      expect(rendered).toContain("<|im_start|>system\n");
      expect(rendered).toContain(`<|im_start|>user\n${entry.prompt}<|im_end|>`);
      expect(rendered.endsWith("<|im_start|>assistant\n")).toBe(true);
    } else {
      expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    }
  });

  it("verifies download confirmation, 8 GB desktop-only tier, and 4 GiB WebGPU maxBufferSize fit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(spec.converted * SIX_OF_EIGHT, 0);

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Total footprint (3,800 MB / 3,900 MB) exceeds 4 GiB / 2 (2 GiB) but fits within 8 GiB.
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(2 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBeLessThanOrEqual(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(spec.totalMbLabel);
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }
    for (const okGb of [8, 16, undefined]) {
      expect(fits(entry, okGb, true)).toBe(true);
      expect(fits(entry, okGb, false)).toBe(true);
      expect(memoryWarning(entry, okGb)).toBe("");
      expect(weightsFor(entry, null, okGb)).toBeUndefined();
    }

    // Converted weights (3.5 GB / 3.6 GB) stay under 4 GiB, so Safari is not excluded.
    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
    });
    expect(lowRam2gb.level).toBe("exceeds");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
  });
});
