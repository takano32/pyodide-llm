// T2551: Audit & regression tests for catalog models `hf-qwen3.5-9b`
// (Alibaba Qwen3.5 9B (no thinking)) and `hf-neohorse-1-9b-thinking`
// (TokenRhythm NeoHorse-1 9B (thinking)) — split catalog consistency, pinned HF GGUF &
// vocabulary resolve URLs, sibling weight sharing, Apache License 2.0 attribution,
// 10.1 GB (>8 GiB) int8/int6 byte estimates, Qwen3/3.5 specials & thinking/no-thinking
// templates, and desktop-only 16 GB tier + WebGPU buffer limits.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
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

interface AuditedModelSpec {
  readonly id: string;
  readonly name: string;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRev: string;
  readonly weights: string;
  readonly vocabRev: string;
  readonly tokenizer: string;
  readonly download: number;
  readonly converted: number;
  readonly family: string;
  readonly makerId: string;
  readonly architecture: string;
  readonly paramsB: number;
  readonly contextLength: number;
  readonly license: string;
  readonly thinking: boolean;
  readonly indexTags: readonly string[];
  readonly shares: readonly string[];
  readonly siblingId: string;
  readonly siblingThinkingBudget: number | undefined;
  readonly generation: {
    readonly steps: number;
    readonly temperature: number;
    readonly topp: number;
    readonly repetition_penalty: number;
    readonly top_k: number;
    readonly presence_penalty: number;
    readonly thinking?: number;
  };
  readonly template: string;
  readonly expectedRenderedSuffix: string;
}

const MODELS: readonly AuditedModelSpec[] = [
  {
    id: "hf-qwen3.5-9b",
    name: "Alibaba Qwen3.5 9B (no thinking)",
    originalRepo: "Qwen/Qwen3.5-9B",
    ggufRepo: "unsloth/Qwen3.5-9B-GGUF",
    ggufRev: "3885219b6810b007914f3a7950a8d1b469d598a5",
    weights: "Qwen3.5-9B-Q8_0.gguf",
    vocabRev: "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    tokenizer: "tokenizer.json",
    download: 9_527_502_048,
    converted: 10_100_000_000,
    family: "qwen3.5",
    makerId: "alibaba",
    architecture: "qwen3_5",
    paramsB: 9.0,
    contextLength: 131072,
    license: "Apache License 2.0",
    thinking: false,
    indexTags: ["japanese", "gguf"],
    shares: ["hf-qwen3.5-9b-thinking", "hf-qwen3.5-9b"],
    siblingId: "hf-qwen3.5-9b-thinking",
    siblingThinkingBudget: 3584,
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
    },
    template: "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    expectedRenderedSuffix: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
  },
  {
    id: "hf-neohorse-1-9b-thinking",
    name: "TokenRhythm NeoHorse-1 9B (thinking)",
    originalRepo: "TokenRhythm/NeoHorse-1-9B",
    ggufRepo: "TokenRhythm/NeoHorse-1-9B-GGUF",
    ggufRev: "ddcb4c939b5392c86a9d2733c7c0ed30db2554fd",
    weights: "NeoHorse-1-9B-Q8_0.gguf",
    vocabRev: "ba5b6e40d88a6ddf4591e176738254a3bc715765",
    tokenizer: "tokenizer.json",
    download: 9_527_501_632,
    converted: 10_100_000_000,
    family: "neohorse-1",
    makerId: "tokenrhythm",
    architecture: "qwen3",
    paramsB: 9.0,
    contextLength: 32768,
    license: "Apache License 2.0",
    thinking: true,
    indexTags: ["japanese", "thinking", "gguf"],
    shares: ["hf-neohorse-1-9b-thinking", "hf-neohorse-1-9b"],
    siblingId: "hf-neohorse-1-9b",
    siblingThinkingBudget: undefined,
    generation: {
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
      thinking: 3584,
    },
    template: "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n",
    expectedRenderedSuffix: "<|im_start|>assistant\n<think>\n",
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

describe.each(MODELS)("T2551: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const sibling = loadModelEntry(spec.siblingId);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const recipe = CATALOG_RECIPES.recipes[spec.id];
  const rawModel = rawCatalog.models.find((m) => m.id === spec.id);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry) return;

    expect(entryOf(spec.id)).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(Boolean(entry.thinks)).toBe(spec.thinking);
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);
    expect(entry.shares).toEqual(spec.shares);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(spec.thinking);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(spec.indexTags);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.note).toBe(indexItem.note);

    expect(entry.note).toContain(`${(spec.download / 1e9).toFixed(1)} GB (GGUF)`);
    expect(entry.note).toContain(`int8 ${(spec.converted / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and vocabulary URLs shared with sibling mode", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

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
    if (!entry.hf || !entry.hf.vocabulary) return;

    expect(sibling.hf).toEqual(entry.hf);
    expect(sibling.shares).toEqual(entry.shares);
    expect(sibling.download).toBe(entry.download);
    expect(sibling.converted).toBe(entry.converted);
    expect(sibling.generation.thinking).toBe(spec.siblingThinkingBudget);

    const ownerRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const commitSha = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.gguf$/);
    expect(entry.hf.vocabulary.repo).toMatch(ownerRepo);
    expect(entry.hf.vocabulary.revision).toMatch(commitSha);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");
    expect(ggufUrl.pathname).toBe(`/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`);

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(`/${spec.originalRepo}/resolve/${spec.vocabRev}/${spec.tokenizer}`);
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(spec.ggufRepo);
    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_LICENSES[repo]).toBe(spec.license);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(spec.license);
      expect(rawCatalog.licenses[repo]).toBe(spec.license);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const group = allSources.find((item) => item.repo === repo);
      expect(group).toBeDefined();
      expect(group?.license).toBe(spec.license);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(group?.names).toContain(expectedLabel);
    }

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(spec.ggufRepo);
    expect(meta.license).toBe(spec.license);
    expect(meta.makerId).toBe(spec.makerId);
    expect(meta.familyId).toBe(spec.family);
    expect(meta.sizeBand).toBe("large");
    expect(meta.deviceClass).toBe("desktop-gpu");
    if (spec.thinking) {
      expect(meta.tags).toContain("thinking");
    } else {
      expect(meta.tags).not.toContain("thinking");
    }
  });

  it("configures Qwen3/3.5 BOS/stop tokens, specials, trimmed chat template, and sampling parameters", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options.bos).toBe(248045);
    expect(entry.options.stop_tokens).toEqual([248044, 248045, 248046]);
    expect(entry.options.specials).toHaveLength(14);
    for (const token of ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]) {
      expect(entry.options.specials).toContain(token);
    }
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n${spec.expectedRenderedSuffix}`);
    expect(filled(entry.template ?? "", "価格 $& / $$ テスト")).toContain(
      "user\n価格 $& / $$ テスト<|im_end|>",
    );
  });

  it("verifies desktop-only 16 GB tier (>8 GiB int8 footprint), int6 downshift, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    // 9.53 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at <=4 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 10,100 MB + 300 MB = 10,400 MB exceeds even the 8 GiB desktop cap (8,590 MB); only unknown passes fits().
    expect(spec.converted).toBeGreaterThan(2 ** 32);
    expect(spec.converted + PAGE_MEMORY).toBe(10_400_000_000);
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    for (const memGb of [2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain("10,400 MB");
    }
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    // 10.1 GB int8 weights exceed 683 MiB, 4 GiB, and 8 GiB maxBufferSize, fitting 16 GiB.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    // At 8 GB cap, 10.4 GB is <= 12 GiB (1.5x cap) but !fits(), so assessCompatibility reports "heavy".
    const desktop8gbLargeBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop8gbLargeBuf.level).toBe("heavy");
    expect(desktop8gbLargeBuf.requiredMemoryGb).toBe(16);
    expect(desktop8gbLargeBuf.bufferWarning).toBeUndefined();

    const desktop8gb8gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb8gBuf.level).toBe("heavy");
    expect(desktop8gb8gBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb8gBuf.alternativeId).toBeDefined();

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.requiredMemoryGb).toBe(16);
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});
