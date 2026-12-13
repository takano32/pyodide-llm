// T2562: Audit & regression tests for catalog models `hf-smollm2-135m-instruct`
// (Hugging Face SmolLM2 135M Instruct) and `hf-smollm2-135m` (Hugging Face SmolLM2 135M) —
// split catalog & MODELS consistency, pinned Hugging Face GGUF & vocabulary URLs,
// Apache 2.0 license attribution, ChatML vs. base continuation config, and mobile-friendly
// iPhone SE device compatibility.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { CHATML_AFTER_START, chatml } from "../../src/models/formats.ts";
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

interface SmolLm2Spec {
  readonly id: string;
  readonly name: string;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRevision: string;
  readonly weightsFile: string;
  readonly vocabRevision: string | undefined;
  readonly download: number;
  readonly converted: number;
  readonly options: Record<string, unknown>;
  readonly template: string | undefined;
  readonly prompt: string;
  readonly placeholder: string;
}

const SPECS: readonly SmolLm2Spec[] = [
  {
    id: "hf-smollm2-135m-instruct",
    name: "Hugging Face SmolLM2 135M Instruct",
    originalRepo: "HuggingFaceTB/SmolLM2-135M-Instruct",
    ggufRepo: "bartowski/SmolLM2-135M-Instruct-GGUF",
    ggufRevision: "09816acd5d99df7be770d85ea30822623dab342c",
    weightsFile: "SmolLM2-135M-Instruct-Q8_0.gguf",
    vocabRevision: undefined,
    download: 144_811_360,
    converted: 151_000_000,
    options: chatml,
    template: CHATML_AFTER_START,
    prompt: "What will be popular next? Name three things.",
    placeholder: "Ask or instruct (e.g. What is the capital of Japan?)",
  },
  {
    id: "hf-smollm2-135m",
    name: "Hugging Face SmolLM2 135M",
    originalRepo: "HuggingFaceTB/SmolLM2-135M",
    ggufRepo: "mradermacher/SmolLM2-135M-GGUF",
    ggufRevision: "bf92313aa80eb55329ae75ccce3743101784c802",
    weightsFile: "SmolLM2-135M.Q8_0.gguf",
    vocabRevision: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    download: 144_810_944,
    converted: 151_000_000,
    options: {},
    template: undefined,
    prompt: "Once upon a time",
    placeholder: "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
  },
];

const EXPECTED_LICENSE = "Apache License 2.0";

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

describe.each(SPECS)("T2562: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.loaded).toBeUndefined();
    expect(entry.rebuilt).toBeUndefined();
    expect(entry.family).toBe("smollm2");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.135);
    expect(entry.context_length).toBe(8192);
    expect(entry.shares).toBeUndefined();
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(spec.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(rawModel.name).toBe(spec.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.japanese).toBe(false);
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe("smollm2");
    expect(rawModel.architecture).toBe("llama");
    expect(rawModel.params_b).toBe(0.135);
    expect(rawModel.context_length).toBe(8192);
    expect(rawModel.note).toBe(indexItem.note);

    expect(Math.round(spec.download / 1e6)).toBe(145);
    expect(Math.round(spec.converted / 1e6)).toBe(151);
    expect(entry.note).toContain("145 MB (GGUF)");
    expect(entry.note).toContain("int8 151 MB");
    expect(entry.note).not.toContain("desktop only");
  });

  it("pins valid Hugging Face GGUF weights and optional tokenizer.json fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    if (spec.vocabRevision) {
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
    } else {
      expect(entry.hf).toEqual({
        repo: spec.ggufRepo,
        revision: spec.ggufRevision,
        weights: spec.weightsFile,
      });
    }
    if (!entry.hf) return;

    expect(sourceOf(entry)).toBe(spec.ggufRepo);
    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.weights).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRevision}/${spec.weightsFile}`,
    );

    if (spec.vocabRevision && entry.hf.vocabulary) {
      expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
      expect(entry.hf.vocabulary.revision).toMatch(shaPattern);
      expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

      const vocabUrl = new URL(
        `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
      );
      expect(vocabUrl.protocol).toBe("https:");
      expect(vocabUrl.hostname).toBe("huggingface.co");
      expect(vocabUrl.pathname).toBe(
        `/${spec.originalRepo}/resolve/${spec.vocabRevision}/tokenizer.json`,
      );
    }
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(rawCatalog.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(spec.ggufRepo);
    expect(meta.license).toBe(EXPECTED_LICENSE);
    expect(meta.makerId).toBe("hugging-face");
    expect(meta.familyId).toBe("smollm2");
  });

  it("configures tokenizer options, quantization defaults, sampling params, and chat/continuation template", () => {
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
    expect(entry.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);
    expect(entry.template).toBe(spec.template);

    if (spec.template) {
      expect(filled(spec.template, entry.prompt)).toBe(
        `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`,
      );
    } else {
      expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    }
  });

  it("fits mobile and desktop devices without download confirmation or WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(spec.download).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 16)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 151 MB + 300 MB = 451 MB < 1 GiB: fits every memory tier with no warning.
    expect(spec.converted + PAGE_MEMORY).toBe(451_000_000);
    for (const memGb of [1, 2, 4, 8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("comfortable");
    expect(mobile4gb.requiredMemoryGb).toBe(4);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
  });
});

describe("T2562: cross-model invariants for hf-smollm2-135m-instruct and hf-smollm2-135m", () => {
  it("distinguishes ChatML instruct variant from base continuation variant while sharing 135M Llama architecture", () => {
    const instruct = loadModelEntry("hf-smollm2-135m-instruct");
    const base = loadModelEntry("hf-smollm2-135m");
    expect(instruct).toBeDefined();
    expect(base).toBeDefined();
    if (!instruct || !base) return;

    expect(instruct.family).toBe(base.family);
    expect(instruct.architecture).toBe(base.architecture);
    expect(instruct.params_b).toBe(base.params_b);
    expect(instruct.context_length).toBe(base.context_length);
    expect(instruct.converted).toBe(base.converted);

    expect(instruct.template).toBe(CHATML_AFTER_START);
    expect(instruct.options.specials).toEqual(["<|im_start|>", "<|im_end|>"]);
    expect(instruct.hf?.vocabulary).toBeUndefined();

    expect(base.template).toBeUndefined();
    expect(base.options).toEqual({});
    expect(base.hf?.vocabulary?.repo).toBe("HuggingFaceTB/SmolLM2-135M");
    expect(instruct.hf?.repo).not.toBe(base.hf?.repo);
  });
});
