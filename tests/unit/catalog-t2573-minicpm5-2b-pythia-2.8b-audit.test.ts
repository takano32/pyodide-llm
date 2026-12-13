// T2573: Audit & regression tests for catalog models `hf-minicpm5-2b` (OpenBMB MiniCPM5 2B (no thinking))
// and `hf-pythia-2.8b` (EleutherAI Pythia 2.8B) — split catalog consistency, pinned Hugging Face
// GGUF & vocabulary fetch URLs, Apache License 2.0 attribution, int8/int6 byte estimates,
// template/sibling-sharing/sampling config, and desktop-only / 8 GB tier & WebGPU buffer limits.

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

interface TargetModelSpec {
  id: string;
  siblingId?: string;
  shares?: readonly [string, string];
  name: string;
  download: number;
  downloadGbLabel: string;
  converted: number;
  convertedGbLabel: string;
  totalMbLabel: string;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weightsFile: string;
  vocabRev: string;
  makerId: string;
  family: string;
  architecture: string;
  paramsB: number;
  contextLength: number;
  template?: string;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
  };
  prompt: string;
  placeholder: string;
}

const TARGET_MODELS: readonly TargetModelSpec[] = [
  {
    id: "hf-minicpm5-2b",
    siblingId: "hf-minicpm5-2b-thinking",
    shares: ["hf-minicpm5-2b-thinking", "hf-minicpm5-2b"],
    name: "OpenBMB MiniCPM5 2B (no thinking)",
    download: 2_679_710_688,
    downloadGbLabel: "2.7 GB",
    converted: 2_800_000_000,
    convertedGbLabel: "2.8 GB",
    totalMbLabel: "3,100 MB",
    originalRepo: "openbmb/MiniCPM5-2B",
    ggufRepo: "openbmb/MiniCPM5-2B-GGUF",
    ggufRev: "2079a22f3beaa4e306449978533478fe0522f4b3",
    weightsFile: "MiniCPM5-2B-Q8_0.gguf",
    vocabRev: "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
    makerId: "openbmb",
    family: "minicpm5",
    architecture: "minicpm",
    paramsB: 2.0,
    contextLength: 32768,
    template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    generation: {
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
    },
    prompt: "What will be popular next? Name three things.",
    placeholder: "Ask or instruct (e.g. What is the capital of Japan?)",
  },
  {
    id: "hf-pythia-2.8b",
    name: "EleutherAI Pythia 2.8B",
    download: 2_953_594_016,
    downloadGbLabel: "3.0 GB",
    converted: 3_100_000_000,
    convertedGbLabel: "3.1 GB",
    totalMbLabel: "3,400 MB",
    originalRepo: "EleutherAI/pythia-2.8b",
    ggufRepo: "mradermacher/pythia-2.8b-GGUF",
    ggufRev: "147586a405b950ff991ba909a3193ffafa98b014",
    weightsFile: "pythia-2.8b.Q8_0.gguf",
    vocabRev: "2a259cdd96a4beb1cdf467512e3904197345f6a9",
    makerId: "eleutherai",
    family: "pythia",
    architecture: "gpt_neox",
    paramsB: 2.8,
    contextLength: 2048,
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    prompt: "Once upon a time",
    placeholder: "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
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

describe.each(TARGET_MODELS)("T2573: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.shares).toEqual(spec.shares);
    if (spec.siblingId) {
      const sibling = loadModelEntry(spec.siblingId);
      expect(sibling).toBeDefined();
      expect(sibling?.hf).toEqual(entry.hf);
    }
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);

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
    expect(raw.model.download).toBe(spec.download);
    expect(raw.model.converted).toBe(spec.converted);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${spec.downloadGbLabel} (GGUF)`);
    expect(entry.note).toContain(`int8 ${spec.convertedGbLabel}`);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).not.toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and tokenizer.json fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRev,
      weights: spec.weightsFile,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRev,
        tokenizer: "tokenizer.json",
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
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weightsFile}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weightsFile}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${spec.originalRepo}/resolve/${spec.vocabRev}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.originalRepo}/resolve/${spec.vocabRev}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across original repo, GGUF repo, and sources()", () => {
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
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures tokenizer, template, prompt, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);

    if (spec.template) {
      const rendered = filled(spec.template, spec.prompt);
      expect(rendered).toBe(
        `<|im_start|>user\n${spec.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
      );
      expect(rendered).not.toContain("{prompt}");
    } else {
      expect(filled("{prompt}", entry.prompt)).toBe(spec.prompt);
    }
  });

  it("verifies download confirmation, desktop-only 8 GB tier, int6 downshift, and WebGPU buffer limits", () => {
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

    // Total footprint (3,100 MB / 3,400 MB) exceeds 2 GiB (4 GB half-budget) and fits 8 GB (capped 8 GiB budget).
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(2 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(4 * 1024 ** 3);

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

    const ram4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(ram4gb.level).toBe("heavy");

    const desktop8gb2gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb2gBuf.level).toBe("heavy");
    expect(desktop8gb2gBuf.label).toBe("GPU buffer limit");
    expect(desktop8gb2gBuf.reason).toContain("maxBufferSize");

    const desktop8gb4gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gBuf.level).toBe("comfortable");
    expect(desktop8gb4gBuf.bufferWarning).toBeUndefined();
  });
});
