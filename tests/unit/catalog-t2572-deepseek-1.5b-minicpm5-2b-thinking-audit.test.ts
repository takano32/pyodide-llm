// T2572: Audit & regression tests for catalog models `hf-deepseek-r1-qwen-1.5b`
// (DeepSeek-R1 Distill Qwen 1.5B) and `hf-minicpm5-2b-thinking` (OpenBMB MiniCPM5 2B (thinking)) —
// split catalog & MODELS consistency, pinned Hugging Face GGUF & vocabulary URLs,
// MIT / Apache 2.0 license attribution, thinking template/sampling config, and 8 GB desktop-only
// device compatibility.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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

interface ThinkingModelSpec {
  readonly id: string;
  readonly name: string;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRevision: string;
  readonly weightsFile: string;
  readonly vocabRevision: string;
  readonly download: number;
  readonly downloadGbLabel: string;
  readonly converted: number;
  readonly convertedGbLabel: string;
  readonly warningMbLabel: string;
  readonly deviceClass: "android-8gb" | "desktop-gpu";
  readonly license: string;
  readonly family: string;
  readonly makerId: string;
  readonly architecture: string;
  readonly paramsB: number;
  readonly generation: Record<string, unknown>;
  readonly template: string;
  readonly prompt: string;
  readonly placeholder: string;
  readonly shares: readonly string[] | undefined;
}

const SPECS: readonly ThinkingModelSpec[] = [
  {
    id: "hf-deepseek-r1-qwen-1.5b",
    name: "DeepSeek-R1 Distill Qwen 1.5B",
    originalRepo: "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    ggufRepo: "mradermacher/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
    ggufRevision: "dcc15b1cfd0973faf5dc043fd405661fe061e7aa",
    weightsFile: "DeepSeek-R1-Distill-Qwen-1.5B.Q8_0.gguf",
    vocabRevision: "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
    download: 1_894_532_384,
    downloadGbLabel: "1.9",
    converted: 2_000_000_000,
    convertedGbLabel: "2.0",
    warningMbLabel: "2,300 MB",
    deviceClass: "android-8gb",
    license: "MIT License",
    family: "deepseek",
    makerId: "deepseek",
    architecture: "deepseek_v2",
    paramsB: 1.5,
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
    template: "<｜User｜>{prompt}<｜Assistant｜><think>\n",
    prompt: "What is 17 times 24? Think first.",
    placeholder: "Ask something that needs thinking",
    shares: undefined,
  },
  {
    id: "hf-minicpm5-2b-thinking",
    name: "OpenBMB MiniCPM5 2B (thinking)",
    originalRepo: "openbmb/MiniCPM5-2B",
    ggufRepo: "openbmb/MiniCPM5-2B-GGUF",
    ggufRevision: "2079a22f3beaa4e306449978533478fe0522f4b3",
    weightsFile: "MiniCPM5-2B-Q8_0.gguf",
    vocabRevision: "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
    download: 2_679_710_688,
    downloadGbLabel: "2.7",
    converted: 2_800_000_000,
    convertedGbLabel: "2.8",
    warningMbLabel: "3,100 MB",
    deviceClass: "desktop-gpu",
    license: "Apache License 2.0",
    family: "minicpm5",
    makerId: "openbmb",
    architecture: "minicpm",
    paramsB: 2,
    generation: {
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
    template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n",
    prompt: "What will be popular next? Name three things.",
    placeholder: "Ask or instruct (e.g. What is the capital of Japan?)",
    shares: ["hf-minicpm5-2b-thinking", "hf-minicpm5-2b"],
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(
    readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"),
  );
  if (!isRecord(raw) || !Array.isArray(raw.models) || !isRecord(raw.licenses)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return { models, licenses: raw.licenses };
}

const rawCatalog = readRawCatalog();

describe.each(SPECS)("T2572: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const listedEntry = MODELS.find((m) => m.id === spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const recipe = CATALOG_RECIPES.recipes[spec.id];
  const rawModel = rawCatalog.models.find((m) => m.id === spec.id);

  it("keeps metadata synchronized across catalog/models.json, generated index/recipes, MODELS, and runtime entry", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    expect(listedEntry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry || !listedEntry) return;

    expect(entryOf(spec.id)).toEqual(entry);
    expect(listedEntry).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBe(true);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.loaded).toBeUndefined();
    expect(entry.rebuilt).toBeUndefined();
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual(spec.shares);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(spec.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.tags).toEqual(["thinking", "gguf"]);
    expect(indexItem.deviceClass).toBe(spec.deviceClass);
    expect(deviceClassOf(indexItem.download)).toBe(spec.deviceClass);

    expect(rawModel.name).toBe(spec.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.japanese).toBe(false);
    expect(rawModel.thinks).toBe(true);
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe(spec.family);
    expect(rawModel.architecture).toBe(spec.architecture);
    expect(rawModel.params_b).toBe(spec.paramsB);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    expect((spec.download / 1e9).toFixed(1)).toBe(spec.downloadGbLabel);
    expect((spec.converted / 1e9).toFixed(1)).toBe(spec.convertedGbLabel);
    expect(entry.note).toContain(`${spec.downloadGbLabel} GB (GGUF)`);
    expect(entry.note).toContain(`int8 ${spec.convertedGbLabel} GB`);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).not.toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and separate tokenizer.json fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRevision,
      weights: spec.weightsFile,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRevision,
        tokenizer: "tokenizer.json",
      },
    });
    if (!entry.hf || !entry.hf.vocabulary) return;

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(sourceOf(entry)).toBe(spec.ggufRepo);
    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
    expect(entry.hf.vocabulary.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRevision}/${spec.weightsFile}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.originalRepo}/resolve/${spec.vocabRevision}/tokenizer.json`,
    );
  });

  it("maintains consistent license attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(spec.license);
      expect(rawCatalog.licenses[repo]).toBe(spec.license);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe(spec.license);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(spec.ggufRepo);
    expect(meta.license).toBe(spec.license);
    expect(meta.makerId).toBe(spec.makerId);
    expect(meta.familyId).toBe(spec.family);
  });

  it("configures thinking tokenizer options, sampling budget, and prompt template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.generation.thinking).toBe(3584);
    expect(entry.generation.thinking).toBeLessThan(32768);
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);
    expect(entry.template).toBe(spec.template);
    expect(spec.template).toContain("<think>\n");
    expect(spec.template).not.toContain("</think>");
    expect(filled(spec.template, entry.prompt)).toBe(spec.template.replace("{prompt}", entry.prompt));
  });

  it("enforces download confirmation, 8 GB desktop-only tier, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, "6", 16)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(2 * 2 ** 30);
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(4 * 2 ** 30);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain(spec.warningMbLabel);
    }
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.requiredMemoryGb).toBe(8);

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");

    const mobile2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile2gb.level).toBe("exceeds");
    expect(mobile2gb.alternativeId).toBeDefined();
    expect(mobile2gb.alternativeName).toBeDefined();
  });
});

describe("T2572: cross-model & sibling invariants for hf-deepseek-r1-qwen-1.5b and hf-minicpm5-2b-thinking", () => {
  it("verifies MiniCPM5 2B thinking shares HF weights with non-thinking sibling while DeepSeek-R1 1.5B is standalone", () => {
    const deepseek = loadModelEntry("hf-deepseek-r1-qwen-1.5b");
    const minicpmThinking = loadModelEntry("hf-minicpm5-2b-thinking");
    const minicpmNoThink = loadModelEntry("hf-minicpm5-2b");
    expect(deepseek).toBeDefined();
    expect(minicpmThinking).toBeDefined();
    expect(minicpmNoThink).toBeDefined();
    if (!deepseek || !minicpmThinking || !minicpmNoThink) return;

    expect(deepseek.shares).toBeUndefined();
    expect(minicpmThinking.hf).toEqual(minicpmNoThink.hf);
    expect(minicpmThinking.thinks).toBe(true);
    expect(minicpmNoThink.thinks).toBeUndefined();
    expect(minicpmThinking.template).toContain("<think>\n");
    expect(minicpmThinking.template).not.toContain("</think>");
    expect(minicpmNoThink.template).toContain("<think>\n\n</think>");
  });
});
