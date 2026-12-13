// T2531: Audit & regression tests for catalog models `hf-oumuamua-7b-instruct-v2`
// (nitky Oumuamua 7B instruct v2) and `hf-swallow-ms-7b-instruct`
// (Science Tokyo Swallow-MS 7B instruct) — split catalog consistency, pinned HF GGUF &
// vocabulary fetch URLs, Apache License 2.0 attribution, 8.2 GB int8/int6 byte estimates,
// Llama-2 style Japanese [INST] templates & sampling configs, and desktop-only Chrome/Firefox
// + WebGPU buffer limits.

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
  readonly generation: {
    readonly steps: number;
    readonly temperature: number;
    readonly topp: number;
    readonly repetition_penalty: number;
  };
  readonly template: string;
  readonly trimsPrompt: boolean;
}

const MODELS: readonly AuditedModelSpec[] = [
  {
    id: "hf-oumuamua-7b-instruct-v2",
    name: "nitky Oumuamua 7B instruct v2",
    originalRepo: "nitky/Oumuamua-7b-instruct-v2",
    ggufRepo: "mradermacher/Oumuamua-7b-instruct-v2-GGUF",
    ggufRev: "b5ba02aa55bd31d2365354b492500229535bb592",
    weights: "Oumuamua-7b-instruct-v2.Q8_0.gguf",
    vocabRev: "315cee7d10fd84a130ab0973942ff76bb1582c49",
    tokenizer: "tokenizer.json",
    download: 7_790_108_960,
    converted: 8_200_000_000,
    family: "oumuamua",
    makerId: "nitky",
    architecture: "mistral",
    paramsB: 7.0,
    contextLength: 8192,
    license: "Apache License 2.0",
    generation: {
      steps: 0,
      temperature: 0.1,
      topp: 1,
      repetition_penalty: 1,
    },
    template:
      "[INST] <<SYS>>\nあなたは誠実で優秀な日本人のアシスタントです。\n<</SYS>>\n\n{prompt} [/INST]",
    trimsPrompt: false,
  },
  {
    id: "hf-swallow-ms-7b-instruct",
    name: "Science Tokyo Swallow-MS 7B instruct",
    originalRepo: "tokyotech-llm/Swallow-MS-7b-instruct-v0.1",
    ggufRepo: "mmnga/tokyotech-llm-Swallow-MS-7b-instruct-v0.1-gguf",
    ggufRev: "cb9ab1c831cfdb8f56371f0ba94806df0fabd518",
    weights: "tokyotech-llm-Swallow-MS-7b-instruct-v0.1-Q8_0.gguf",
    vocabRev: "008d006f9065e37e39e31bf117ae8689390953e8",
    tokenizer: "tokenizer.model",
    download: 7_790_109_536,
    converted: 8_200_000_000,
    family: "swallow",
    makerId: "science-tokyo",
    architecture: "llama",
    paramsB: 7.0,
    contextLength: 32768,
    license: "Apache License 2.0",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    template:
      "[INST] <<SYS>>\nあなたは誠実で優秀な日本人のアシスタントです。\n<</SYS>>\n\n{prompt:trim} [/INST] ",
    trimsPrompt: true,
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

describe.each(MODELS)("T2531: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.shares).toBeUndefined();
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
  });

  it("configures Japanese [INST] template, sampling parameters, and prompt substitution safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toContain("[INST] <<SYS>>");
    expect(rendered).toContain("<</SYS>>");
    expect(rendered).not.toContain("{prompt");
    if (spec.trimsPrompt) {
      expect(rendered).toContain(`\n\n${entry.prompt} [/INST] `);
    } else {
      expect(rendered).toContain(`\n\n  ${entry.prompt}\n [/INST]`);
    }

    const dollarSafe = filled(entry.template ?? "", "価格 $& / $$ テスト");
    expect(dollarSafe).toContain("価格 $& / $$ テスト");
  });

  it("verifies desktop-only Chrome/Firefox 8 GB tier, int6 downshift at <=4 GB, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    // 7.79 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at <=4 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 8,200 MB + 300 MB = 8,500 MB stays just within 8 GiB (8,590 MB) & unknown, but fails <=4 GB.
    expect(spec.converted).toBeGreaterThan(2 ** 32);
    expect(spec.converted + PAGE_MEMORY).toBe(8_500_000_000);
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(8 * 1024 ** 3);
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain("8,500 MB");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);

    // 8.2 GB int8 weights exceed 683 MiB, 2 GiB, and 4 GiB maxBufferSize, fitting an 8 GiB desktop buffer.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop8gbLargeBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gbLargeBuf.level).toBe("comfortable");
    expect(desktop8gbLargeBuf.bufferWarning).toBeUndefined();

    const desktop8gb4gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gBuf.level).toBe("heavy");
    expect(desktop8gb4gBuf.label).toBe("GPU buffer limit");
    expect(desktop8gb4gBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb4gBuf.alternativeId).toBeDefined();

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});
