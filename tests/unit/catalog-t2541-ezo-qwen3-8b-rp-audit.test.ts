// T2541: Audit & regression tests for catalog models `hf-qwen3-ezo-8b-beta`
// (AXCXEPT Qwen3 EZO 8B beta (no thinking)) and `hf-qwen3-8b-rp-v0.1`
// (Aratako Qwen3 8B RP v0.1) — split catalog consistency, pinned HF GGUF & vocabulary
// resolve URLs, Apache 2.0 / MIT license attribution, 9.2 GB (>8 GiB) int8/int6 byte estimates,
// Qwen3 BOS/stop tokens & templates, and desktop-only 16 GB tier + WebGPU buffer limits.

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
  readonly shares: readonly string[] | undefined;
  readonly siblingThinkingId: string | undefined;
  readonly generation: {
    readonly steps: number;
    readonly temperature: number;
    readonly topp: number;
    readonly repetition_penalty: number;
  };
  readonly template: string;
  readonly prompt: string;
}

const MODELS: readonly AuditedModelSpec[] = [
  {
    id: "hf-qwen3-ezo-8b-beta",
    name: "AXCXEPT Qwen3 EZO 8B beta (no thinking)",
    originalRepo: "AXCXEPT/Qwen3-EZO-8B-beta",
    ggufRepo: "mradermacher/Qwen3-EZO-8B-beta-GGUF",
    ggufRev: "1867b17511f6bb9659fc7b6f585cae4a62bdcac7",
    weights: "Qwen3-EZO-8B-beta.Q8_0.gguf",
    vocabRev: "c7458182662d2fa15da5e41a17427319e6f265f5",
    tokenizer: "tokenizer.json",
    download: 8_709_519_008,
    converted: 9_200_000_000,
    family: "qwen3",
    makerId: "alibaba",
    architecture: "qwen3",
    paramsB: 8.0,
    contextLength: 40960,
    license: "Apache License 2.0",
    shares: ["hf-qwen3-ezo-8b-beta-thinking", "hf-qwen3-ezo-8b-beta"],
    siblingThinkingId: "hf-qwen3-ezo-8b-beta-thinking",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
    },
    template: "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    prompt: "これからの流行りを3つ挙げてください。",
  },
  {
    id: "hf-qwen3-8b-rp-v0.1",
    name: "Aratako Qwen3 8B RP v0.1",
    originalRepo: "Aratako/Qwen3-8B-RP-v0.1",
    ggufRepo: "Aratako/Qwen3-8B-RP-v0.1-GGUF",
    ggufRev: "ff4bdc6cb369912f59bf369d3f6d47677dd83abe",
    weights: "Qwen3-8B-RP-v0.1-Q8_0.gguf",
    vocabRev: "aacfb07d1a7293054ad47ac3de98644ab237b7bd",
    tokenizer: "tokenizer.json",
    download: 8_709_518_336,
    converted: 9_200_000_000,
    family: "qwen3",
    makerId: "alibaba",
    architecture: "qwen3",
    paramsB: 8.0,
    contextLength: 40960,
    license: "MIT License",
    shares: undefined,
    siblingThinkingId: undefined,
    generation: {
      steps: 0,
      temperature: 0.5,
      topp: 1,
      repetition_penalty: 1,
    },
    template: "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    prompt:
      "あなたは魔法学校の新入生「桜」です。桜として、初めて会ったクラスメイトに自己紹介してください。",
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

describe.each(MODELS)("T2541: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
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
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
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

  it("pins valid Hugging Face Q8_0 GGUF weights and vocabulary tokenizer fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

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

    if (spec.siblingThinkingId) {
      const sibling = loadModelEntry(spec.siblingThinkingId);
      expect(sibling).toBeDefined();
      expect(sibling?.hf).toEqual(entry.hf);
      expect(sibling?.shares).toEqual(entry.shares);
      expect(sibling?.download).toBe(entry.download);
      expect(sibling?.converted).toBe(entry.converted);
      expect(sibling?.generation.thinking).toBe(3584);
    }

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

  it("maintains consistent license attribution across licenses.ts, recipes, and sources()", () => {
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
  });

  it("configures Qwen3 BOS/stop tokens, chat template, sampling parameters, and prompt substitution", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    });
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`);
    expect(rendered).not.toContain("{prompt");

    const dollarSafe = filled(entry.template ?? "", "価格 $& / $$ テスト");
    expect(dollarSafe).toContain("user\n価格 $& / $$ テスト<|im_end|>");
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

    // 8.71 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at <=4 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 9,200 MB + 300 MB = 9,500 MB exceeds even the 8 GiB desktop cap (8,590 MB); only unknown deviceMemory passes fits().
    expect(spec.converted).toBeGreaterThan(2 ** 32);
    expect(spec.converted + PAGE_MEMORY).toBe(9_500_000_000);
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    for (const memGb of [2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
    }
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    // 9.2 GB int8 weights exceed 683 MiB, 2 GiB, 4 GiB, and 8 GiB maxBufferSize, fitting 16 GiB.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    // At 8 GB cap, 9.5 GB is <= 12 GiB (1.5x cap) but !fits(), so assessCompatibility reports "heavy".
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
