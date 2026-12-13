// T2552: Audit & regression tests for catalog models `hf-neohorse-1-9b`
// (TokenRhythm NeoHorse-1 9B (no thinking)) and `hf-llm-jp-3.1-13b-instruct4`
// (llm-jp-3.1 13B instruct4) — split catalog consistency, pinned Hugging Face GGUF
// & vocabulary URLs, Apache 2.0 license attribution, quantization/template/tokenizer
// config, and 16 GB desktop-only device compatibility.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LLM_JP_INSTRUCT, QWEN35_AT_ONCE, qwen35 } from "../../src/models/formats.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, sourceOf, sources } from "../../src/models/listed.ts";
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

interface ModelAuditSpec {
  readonly id: string;
  readonly name: string;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRevision: string;
  readonly weightsFile: string;
  readonly vocabRevision: string;
  readonly download: number;
  readonly downloadGbLabel: string;
  readonly converted: number | undefined;
  readonly loaded: number | undefined;
  readonly rebuilt: boolean | undefined;
  readonly footprintBytes: number;
  readonly noteSizeSnippet: string;
  readonly warningMbLabel: string;
  readonly family: string;
  readonly makerId: string;
  readonly architecture: string;
  readonly paramsB: number;
  readonly contextLength: number;
  readonly conversion: Record<string, unknown>;
  readonly options: Record<string, unknown>;
  readonly generation: Record<string, unknown>;
  readonly template: string;
  readonly shares: readonly string[] | undefined;
  readonly weightsDefault8Gb: "int6" | "int8" | undefined;
  readonly weightsDefault4Gb: "int6" | "int8" | undefined;
  readonly weightsRequest6: "int6" | "int8" | undefined;
}

const SPECS: readonly ModelAuditSpec[] = [
  {
    id: "hf-neohorse-1-9b",
    name: "TokenRhythm NeoHorse-1 9B (no thinking)",
    originalRepo: "TokenRhythm/NeoHorse-1-9B",
    ggufRepo: "TokenRhythm/NeoHorse-1-9B-GGUF",
    ggufRevision: "ddcb4c939b5392c86a9d2733c7c0ed30db2554fd",
    weightsFile: "NeoHorse-1-9B-Q8_0.gguf",
    vocabRevision: "ba5b6e40d88a6ddf4591e176738254a3bc715765",
    download: 9_527_501_632,
    downloadGbLabel: "9.5",
    converted: 10_100_000_000,
    loaded: undefined,
    rebuilt: undefined,
    footprintBytes: 10_100_000_000,
    noteSizeSnippet: "int8 10.1 GB",
    warningMbLabel: "10,400 MB",
    family: "neohorse-1",
    makerId: "tokenrhythm",
    architecture: "qwen3",
    paramsB: 9.0,
    contextLength: 32768,
    conversion: {},
    options: qwen35,
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
    },
    template: QWEN35_AT_ONCE,
    shares: ["hf-neohorse-1-9b-thinking", "hf-neohorse-1-9b"],
    weightsDefault8Gb: undefined,
    weightsDefault4Gb: "int6",
    weightsRequest6: "int6",
  },
  {
    id: "hf-llm-jp-3.1-13b-instruct4",
    name: "llm-jp-3.1 13B instruct4",
    originalRepo: "llm-jp/llm-jp-3.1-13b-instruct4",
    ggufRepo: "mmnga/llm-jp-3.1-13b-instruct4-gguf",
    ggufRevision: "7809b3c67450cc2f7dadf0f4fdc8bc56debc96bb",
    weightsFile: "llm-jp-3.1-13b-instruct4-Q4_K_M.gguf",
    vocabRevision: "da86a55d7a754d1a45bc2d860f8548841a84f42f",
    download: 8_346_102_464,
    downloadGbLabel: "8.3",
    converted: undefined,
    loaded: 10_181_317_676,
    rebuilt: true,
    footprintBytes: 10_181_317_676,
    noteSizeSnippet: "kept mostly as it is: 10.2 GB",
    warningMbLabel: "10,481 MB",
    family: "llm-jp-3",
    makerId: "llm-jp",
    architecture: "llama",
    paramsB: 13.0,
    contextLength: 4096,
    conversion: { dtype: "int8", blocks: true },
    options: { stop_tokens: [1, 2, 7] },
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    template: LLM_JP_INSTRUCT,
    shares: undefined,
    weightsDefault8Gb: "int8",
    weightsDefault4Gb: "int8",
    weightsRequest6: "int8",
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

describe.each(SPECS)("T2552: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const recipe = CATALOG_RECIPES.recipes[spec.id];
  const rawModel = rawCatalog.models.find((m) => m.id === spec.id);

  it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry) return;

    expect(entryOf(spec.id)).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.loaded).toBe(spec.loaded);
    expect(entry.rebuilt).toBe(spec.rebuilt);
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);
    expect(entry.shares).toEqual(spec.shares);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(spec.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(rawModel.name).toBe(spec.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.thinks).toBeUndefined();
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.loaded).toBe(recipe.loaded);
    expect(rawModel.rebuilt).toBe(recipe.rebuilt);
    expect(rawModel.family).toBe(spec.family);
    expect(rawModel.architecture).toBe(spec.architecture);
    expect(rawModel.params_b).toBe(spec.paramsB);
    expect(rawModel.context_length).toBe(spec.contextLength);
    expect(rawModel.note).toBe(indexItem.note);

    expect((spec.download / 1e9).toFixed(1)).toBe(spec.downloadGbLabel);
    expect(entry.note).toContain(`${spec.downloadGbLabel} GB (GGUF)`);
    expect(entry.note).toContain(spec.noteSizeSnippet);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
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
    expect(meta.makerId).toBe(spec.makerId);
    expect(meta.familyId).toBe(spec.family);
  });

  it("configures tokenizer options, quantization conversion, sampling defaults, and prompt template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual(spec.conversion);
    expect(entry.options).toEqual(spec.options);
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");
    expect(entry.template).toBe(spec.template);

    if (spec.id === "hf-neohorse-1-9b") {
      expect(filled(spec.template, `  ${entry.prompt}  `)).toBe(
        `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
      );
    } else {
      expect(filled(spec.template, entry.prompt)).toBe(
        `以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。\n\n### 指示:\n${entry.prompt}\n\n### 応答:\n`,
      );
    }
  });

  it("enforces download confirmation, 16 GB memory tier, and > 8 GiB WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(spec.footprintBytes);
    expect(modelBytes(entry, false)).toBe(spec.footprintBytes);
    expect(spec.footprintBytes).toBeGreaterThan(8 * 2 ** 30);

    if (spec.converted !== undefined) {
      expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
        spec.converted * SIX_OF_EIGHT,
        0,
      );
    } else {
      // Block-kept loaded models keep their fixed `loaded` footprint regardless of int6.
      expect(modelBytes({ ...entry, conversion: { dtype: "int6", blocks: true } })).toBe(
        spec.footprintBytes,
      );
    }

    expect(weightsFor(entry, null, 8)).toBe(spec.weightsDefault8Gb);
    expect(weightsFor(entry, null, 4)).toBe(spec.weightsDefault4Gb);
    expect(weightsFor(entry, "6", 16)).toBe(spec.weightsRequest6);
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(spec.footprintBytes + PAGE_MEMORY).toBeGreaterThan(8 * 2 ** 30);
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain(spec.warningMbLabel);
    }
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.requiredMemoryGb).toBe(16);

    const desktop16gb8gBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb8gBuf.level).toBe("heavy");
    expect(desktop16gb8gBuf.label).toBe("GPU buffer limit");
    expect(desktop16gb8gBuf.reason).toContain("maxBufferSize");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
    expect(mobile4gb.alternativeName).toBeDefined();
  });
});

describe("T2552: cross-model & sibling invariants for hf-neohorse-1-9b and hf-llm-jp-3.1-13b-instruct4", () => {
  it("verifies NeoHorse-1 9B shares HF weights with its thinking sibling while llm-jp-3.1 13B instruct4 is standalone block-kept", () => {
    const neohorseNoThink = loadModelEntry("hf-neohorse-1-9b");
    const neohorseThinking = loadModelEntry("hf-neohorse-1-9b-thinking");
    const llmJp = loadModelEntry("hf-llm-jp-3.1-13b-instruct4");
    expect(neohorseNoThink).toBeDefined();
    expect(neohorseThinking).toBeDefined();
    expect(llmJp).toBeDefined();
    if (!neohorseNoThink || !neohorseThinking || !llmJp) return;

    expect(neohorseNoThink.hf).toEqual(neohorseThinking.hf);
    expect(neohorseNoThink.thinks).toBeUndefined();
    expect(neohorseThinking.thinks).toBe(true);
    expect(neohorseNoThink.template).toContain("<think>\n\n</think>");
    expect(neohorseThinking.template).not.toContain("</think>");

    expect(llmJp.shares).toBeUndefined();
    expect(llmJp.rebuilt).toBe(true);
    expect(llmJp.conversion?.blocks).toBe(true);
    expect(llmJp.loaded).toBeGreaterThan(llmJp.download ?? 0);
  });
});
