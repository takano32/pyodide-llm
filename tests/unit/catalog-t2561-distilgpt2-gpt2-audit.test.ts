// T2561: Audit & regression tests for catalog models `hf-distilgpt2`
// (Hugging Face DistilGPT2 82M) and `hf-gpt2` (OpenAI GPT-2 124M) — split catalog
// consistency, pinned HF GGUF & vocabulary resolve URLs, Apache 2.0 / Modified MIT
// license attribution, sub-500 MB int8/int6 byte estimates, English completion
// defaults, and mobile/iPhone SE device-fit & WebGPU buffer compatibility.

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
import { entryOf, MODELS as LISTED_MODELS, sourceOf, sources } from "../../src/models/listed.ts";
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
  readonly noteDownloadMb: number;
  readonly noteConvertedMb: number;
  readonly family: string;
  readonly makerId: string;
  readonly architecture: string;
  readonly paramsB: number;
  readonly contextLength: number;
  readonly license: string;
}

const TARGET_MODELS: readonly AuditedModelSpec[] = [
  {
    id: "hf-distilgpt2",
    name: "Hugging Face DistilGPT2 82M",
    originalRepo: "distilbert/distilgpt2",
    ggufRepo: "QuantFactory/distilgpt2-GGUF",
    ggufRev: "b41ee4e4e4949dba1b3bed4f89a87198b82f851b",
    weights: "distilgpt2.Q8_0.gguf",
    vocabRev: "2290a62682d06624634c1f46a6ad5be0f47f38aa",
    tokenizer: "tokenizer.json",
    download: 132_303_872,
    converted: 92_000_000,
    noteDownloadMb: 132,
    noteConvertedMb: 92,
    family: "distilgpt2",
    makerId: "hugging-face",
    architecture: "gpt2",
    paramsB: 0.082,
    contextLength: 1024,
    license: "Apache License 2.0",
  },
  {
    id: "hf-gpt2",
    name: "OpenAI GPT-2 124M",
    originalRepo: "openai-community/gpt2",
    ggufRepo: "mradermacher/gpt2-GGUF",
    ggufRev: "0cda0c2b1459ccd32256c6ddde9d230934112c1c",
    weights: "gpt2.Q8_0.gguf",
    vocabRev: "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    tokenizer: "tokenizer.json",
    download: 177_669_376,
    converted: 140_000_000,
    noteDownloadMb: 178,
    noteConvertedMb: 140,
    family: "openai-gpt-2",
    makerId: "openai",
    architecture: "gpt2",
    paramsB: 0.124,
    contextLength: 1024,
    license: "Modified MIT License",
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

describe.each(TARGET_MODELS)("T2561: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const listedEntry = LISTED_MODELS.find((m) => m.id === spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const recipe = CATALOG_RECIPES.recipes[spec.id];
  const rawModel = rawCatalog.models.find((m) => m.id === spec.id);

  it("matches across catalog/models.json, split generated artifacts, and runtime MODELS", () => {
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
    expect(entry.japanese).toBe(false);
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);
    expect(entry.shares).toBeUndefined();
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.note).toBe(indexItem.note);

    expect(Math.round(spec.download / 1e6)).toBe(spec.noteDownloadMb);
    expect(Math.round(spec.converted / 1e6)).toBe(spec.noteConvertedMb);
    expect(entry.note).toContain("English");
    expect(entry.note).toContain(`${spec.noteDownloadMb} MB (GGUF)`);
    expect(entry.note).toContain(`int8 ${spec.noteConvertedMb} MB`);
    expect(entry.note).not.toContain("desktop only");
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
    expect(meta.sizeBand).toBe("small");
    expect(meta.deviceClass).toBe("iphone-se");
    expect(meta.tags).not.toContain("japanese");
    expect(meta.tags).not.toContain("thinking");
    expect(meta.tags).not.toContain("vision");
  });

  it("configures base English completion defaults without a chat template and preserves prompts", () => {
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
    expect(entry.prompt).toBe("Once upon a time");
    expect(entry.placeholder).toBe(
      "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
    );

    expect(filled("{prompt}", entry.prompt)).toBe("Once upon a time");
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe("Once upon a time");
    expect(filled("{prompt}", "Price $& / $$ test")).toBe("Price $& / $$ test");
  });

  it("fits mobile/low-RAM devices without download confirmation or WebGPU buffer warnings", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    // Sub-500 MB GGUF download starts without asking confirmation.
    expect(spec.download).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    // Small int8 footprint fits even a 1 GB half-RAM budget (512 MiB), so auto-dtype stays undefined.
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const mobileLowRam = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobileLowRam.level).toBe("comfortable");
    expect(mobileLowRam.requiredMemoryGb).toBe(4);
    expect(mobileLowRam.bufferWarning).toBeUndefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();
  });
});
