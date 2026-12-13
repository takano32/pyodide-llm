// T2564: Audit & regression tests for catalog models `hf-gpt2-medium`
// (OpenAI GPT-2 medium 355M) and `hf-smollm2-360m-instruct`
// (Hugging Face SmolLM2 360M Instruct) — split catalog consistency, pinned
// Hugging Face Q8_0 GGUF & optional vocabulary fetch URLs, Modified MIT /
// Apache License 2.0 attribution, byte estimates, base vs. instruct template &
// sampling config, and iPhone SE / 4 GB mobile memory & WebGPU maxBufferSize fit.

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
  downloadMbLabel: string;
  converted: number;
  convertedMbLabel: string;
  totalMbLabel: string;
  note: string;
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
  prompt: string;
  placeholder: string;
}

const TARGET_MODELS: readonly ModelAuditSpec[] = [
  {
    id: "hf-gpt2-medium",
    name: "OpenAI GPT-2 medium 355M",
    license: "Modified MIT License",
    download: 437_487_744,
    downloadMbLabel: "437 MB",
    converted: 400_000_000,
    convertedMbLabel: "400 MB",
    totalMbLabel: "700 MB",
    note: "English · fetches 437 MB (GGUF) → int8 400 MB",
    originalRepo: "openai-community/gpt2-medium",
    ggufRepo: "mradermacher/gpt2-medium-GGUF",
    ggufRev: "3b9897d67a84e967fbcc8d7de3db4c797e386740",
    weights: "gpt2-medium.Q8_0.gguf",
    vocab: {
      repo: "openai-community/gpt2-medium",
      revision: "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
      tokenizer: "tokenizer.json",
    },
    family: "openai-gpt-2",
    architecture: "gpt2",
    paramsB: 0.355,
    contextLength: 1024,
    makerId: "openai",
    prompt: "Once upon a time",
    placeholder: "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
  },
  {
    id: "hf-smollm2-360m-instruct",
    name: "Hugging Face SmolLM2 360M Instruct",
    license: "Apache License 2.0",
    download: 386_404_992,
    downloadMbLabel: "386 MB",
    converted: 407_000_000,
    convertedMbLabel: "407 MB",
    totalMbLabel: "707 MB",
    note: "answers instructions · English · fetches 386 MB (GGUF) → int8 407 MB",
    originalRepo: "HuggingFaceTB/SmolLM2-360M-Instruct",
    ggufRepo: "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
    ggufRev: "593b5a2e04c8f3e4ee880263f93e0bd2901ad47f",
    weights: "smollm2-360m-instruct-q8_0.gguf",
    family: "smollm2",
    architecture: "llama",
    paramsB: 0.36,
    contextLength: 8192,
    makerId: "hugging-face",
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

describe.each(TARGET_MODELS)("T2564: catalog model $id ($name) audit", (spec) => {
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
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.japanese).toBe(false);
    expect(raw.model.download).toBe(spec.download);
    expect(raw.model.converted).toBe(spec.converted);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toBe(spec.note);
    expect(entry.note).toContain(`${spec.downloadMbLabel} (GGUF)`);
    expect(entry.note).toContain(`int8 ${spec.convertedMbLabel}`);
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and optional vocabulary fetch URLs", () => {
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
    expect(entry.hf?.weights).toMatch(/q8_0\.gguf$/i);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );

    if (spec.vocab) {
      expect(entry.hf?.vocabulary?.repo).toBe(spec.originalRepo);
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

  it("maintains consistent license attribution across both repos and sources()", () => {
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
    expect(pickerMeta.familyId).toBe(spec.family);
  });

  it("keeps clean conversion/options, converter-managed template, and standard sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.template).toBeUndefined();
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies unasked small download, 4 GB mobile tier, and mobile WebGPU maxBufferSize fit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(spec.converted * SIX_OF_EIGHT, 0);

    // Both downloads (437 MB / 386 MB) stay below the 500 MB confirmation threshold.
    expect(spec.download).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    // Total footprint (700 MB / 707 MB) exceeds 1 GiB / 2 (512 MiB) but fits within 2 GiB / 2 (1 GiB).
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(0.5 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBeLessThanOrEqual(1024 ** 3);
    expect(fits(entry, 1, true)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain(spec.totalMbLabel);
    expect(weightsFor(entry, null, 1)).toBe("int6");

    for (const okGb of [2, 4, 8, 16, undefined]) {
      expect(fits(entry, okGb, true)).toBe(true);
      expect(fits(entry, okGb, false)).toBe(true);
      expect(memoryWarning(entry, okGb)).toBe("");
      expect(weightsFor(entry, null, okGb)).toBeUndefined();
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, 256 * 1024 ** 2)).toBe(true);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const lowRam1gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: false,
    });
    expect(lowRam1gb.level).toBe("heavy");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("comfortable");
  });
});
