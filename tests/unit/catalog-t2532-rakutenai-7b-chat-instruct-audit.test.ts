// T2532: Audit & regression tests for catalog models `hf-rakutenai-7b-chat` and
// `hf-rakutenai-7b-instruct` — split catalog consistency, pinned Hugging Face GGUF &
// SentencePiece vocabulary URLs, Apache 2.0 license attribution, chat vs instruct
// template/trim semantics, > 8 GiB memory tier (16 GB), and Chrome & Firefox desktop fit.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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

interface RakutenModelSpec {
  readonly id: string;
  readonly name: string;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRevision: string;
  readonly weightsFile: string;
  readonly vocabRevision: string;
  readonly download: number;
  readonly converted: number;
  readonly template: string;
  readonly trimsPrompt: boolean;
}

const RAKUTEN_SPECS: readonly RakutenModelSpec[] = [
  {
    id: "hf-rakutenai-7b-chat",
    name: "RakutenAI 7B chat",
    originalRepo: "Rakuten/RakutenAI-7B-chat",
    ggufRepo: "mradermacher/RakutenAI-7B-chat-GGUF",
    ggufRevision: "d118d842e84cd542a48c6a89464d95b98d37e4e7",
    weightsFile: "RakutenAI-7B-chat.Q8_0.gguf",
    vocabRevision: "7093167c61a0be6161cb68928c939c03fe0ab87d",
    download: 7_835_496_736,
    converted: 8_300_000_000,
    template:
      "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: {prompt:trim} ASSISTANT:",
    trimsPrompt: true,
  },
  {
    id: "hf-rakutenai-7b-instruct",
    name: "RakutenAI 7B instruct",
    originalRepo: "Rakuten/RakutenAI-7B-instruct",
    ggufRepo: "mradermacher/RakutenAI-7B-instruct-GGUF",
    ggufRevision: "3cc5940c04443a36791f79ffd8814cfb90d2ff97",
    weightsFile: "RakutenAI-7B-instruct.Q8_0.gguf",
    vocabRevision: "eb48a29043cda2dba50c088556f0ee411badcf2e",
    download: 7_835_495_936,
    converted: 8_300_000_000,
    template:
      "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: {prompt} ASSISTANT:",
    trimsPrompt: false,
  },
];

const EXPECTED_LICENSE = "Apache License 2.0";
const SYSTEM_PREFIX =
  "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.";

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

describe.each(RAKUTEN_SPECS)("T2532: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.family).toBe("rakutenai");
    expect(entry.architecture).toBe("mistral");
    expect(entry.params_b).toBe(7.0);
    expect(entry.context_length).toBe(32768);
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
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe("rakutenai");
    expect(rawModel.architecture).toBe("mistral");
    expect(rawModel.params_b).toBe(7.0);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    expect((spec.download / 1e9).toFixed(1)).toBe("7.8");
    expect((spec.converted / 1e9).toFixed(1)).toBe("8.3");
    expect(entry.note).toContain("7.8 GB (GGUF)");
    expect(entry.note).toContain("int8 8.3 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and SentencePiece tokenizer.model fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRevision,
      weights: spec.weightsFile,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRevision,
        tokenizer: "tokenizer.model",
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
      `/${spec.originalRepo}/resolve/${spec.vocabRevision}/tokenizer.model`,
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
    expect(meta.makerId).toBe("rakuten");
    expect(meta.familyId).toBe("rakutenai");
  });

  it("configures RakutenAI Mistral defaults, sampling parameters, and exact prompt template semantics", () => {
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
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");
    expect(entry.template).toBe(spec.template);

    const padded = `  ${entry.prompt}\n`;
    const rendered = filled(entry.template ?? "", padded);
    const expectedInner = spec.trimsPrompt ? entry.prompt : padded;
    expect(rendered).toBe(`${SYSTEM_PREFIX} USER: ${expectedInner} ASSISTANT:`);
  });

  it("enforces download confirmation, 16 GB memory tier, and Chrome & Firefox desktop-only limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(spec.converted).toBeGreaterThan(2 ** 32);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    // 8 GB hits DEVICE_MEMORY_CAP so weightsFor defers; 4 GB auto-downshifts to int6.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, "6", 16)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 8,300 MB + 300 MB = 8,600 MB > 8 GiB (8,589.9 MB): warns on <= 8 GB, fits 16 GB+.
    expect(spec.converted + PAGE_MEMORY).toBe(8_600_000_000);
    expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(8 * 2 ** 30);
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain("8,600 MB");
    }
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.requiredMemoryGb).toBe(16);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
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

describe("T2532: cross-model invariants between hf-rakutenai-7b-chat and hf-rakutenai-7b-instruct", () => {
  it("keeps distinct repositories/SHAs and intentional trim vs verbatim template semantics", () => {
    const chat = loadModelEntry("hf-rakutenai-7b-chat");
    const instruct = loadModelEntry("hf-rakutenai-7b-instruct");
    expect(chat).toBeDefined();
    expect(instruct).toBeDefined();
    if (!chat || !instruct) return;

    expect(chat.hf?.repo).not.toBe(instruct.hf?.repo);
    expect(chat.original).not.toBe(instruct.original);
    expect(chat.shares).toBeUndefined();
    expect(instruct.shares).toBeUndefined();
    expect(chat.template).toContain("{prompt:trim}");
    expect(instruct.template).toContain("{prompt}");
    expect(instruct.template).not.toContain("{prompt:trim}");
  });
});
