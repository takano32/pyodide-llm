// T2571: Audit & regression tests for catalog models `hf-gpt2-xl`
// (OpenAI GPT-2 XL 1.5B) and `hf-smollm2-1.7b-instruct` (Hugging Face SmolLM2 1.7B Instruct) —
// split catalog consistency, pinned HF GGUF & optional vocabulary resolve URLs, Modified MIT /
// Apache 2.0 license attribution, 1.8 GB vs 1.9 GB int8/int6 byte estimates spanning the 2 GiB
// 4 GB half-RAM boundary, English completion vs instruct defaults, and WebGPU buffer limits.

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
  readonly vocabulary:
    | {
        readonly repo: string;
        readonly revision: string;
        readonly tokenizer: string;
      }
    | undefined;
  readonly download: number;
  readonly converted: number;
  readonly family: string;
  readonly makerId: string;
  readonly architecture: string;
  readonly paramsB: number;
  readonly contextLength: number;
  readonly license: string;
  readonly prompt: string;
  readonly placeholder: string;
  readonly fits4Gb: boolean;
  readonly expectedDevices: readonly string[];
  readonly expectedRequiredGb: 4 | 8 | 16;
  readonly expectedMemoryWarningMb: string;
}

const TARGET_MODELS: readonly AuditedModelSpec[] = [
  {
    id: "hf-gpt2-xl",
    name: "OpenAI GPT-2 XL 1.5B",
    originalRepo: "openai-community/gpt2-xl",
    ggufRepo: "mradermacher/gpt2-xl-GGUF",
    ggufRev: "a6a1b25a992d7541b185b0cd1227b47311f4eab6",
    weights: "gpt2-xl.Q8_0.gguf",
    vocabulary: {
      repo: "openai-community/gpt2-xl",
      revision: "15ea56dee5df4983c59b2538573817e1667135e2",
      tokenizer: "tokenizer.json",
    },
    download: 1_749_953_760,
    converted: 1_800_000_000,
    family: "openai-gpt-2",
    makerId: "openai",
    architecture: "gpt2",
    paramsB: 1.5,
    contextLength: 1024,
    license: "Modified MIT License",
    prompt: "Once upon a time",
    placeholder: "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
    fits4Gb: true,
    expectedDevices: [],
    expectedRequiredGb: 4,
    expectedMemoryWarningMb: "2,100 MB",
  },
  {
    id: "hf-smollm2-1.7b-instruct",
    name: "Hugging Face SmolLM2 1.7B Instruct",
    originalRepo: "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    ggufRepo: "bartowski/SmolLM2-1.7B-Instruct-GGUF",
    ggufRev: "1f03464768bfcc0319fc50da8ff5fb20b6417ba2",
    weights: "SmolLM2-1.7B-Instruct-Q8_0.gguf",
    vocabulary: undefined,
    download: 1_820_414_944,
    converted: 1_900_000_000,
    family: "smollm2",
    makerId: "hugging-face",
    architecture: "llama",
    paramsB: 1.7,
    contextLength: 8192,
    license: "Apache License 2.0",
    prompt: "What will be popular next? Name three things.",
    placeholder: "Ask or instruct (e.g. What is the capital of Japan?)",
    fits4Gb: false,
    expectedDevices: ["desktop only"],
    expectedRequiredGb: 8,
    expectedMemoryWarningMb: "2,200 MB",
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

describe.each(TARGET_MODELS)("T2571: catalog model $id ($name) audit", (spec) => {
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
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.note).toBe(indexItem.note);

    expect(entry.note).toContain("English");
    expect(entry.note).toContain(`${(spec.download / 1e9).toFixed(1)} GB (GGUF)`);
    expect(entry.note).toContain(`int8 ${(spec.converted / 1e9).toFixed(1)} GB`);
    if (spec.fits4Gb) {
      expect(entry.note).not.toContain("desktop only");
    } else {
      expect(entry.note).toContain("desktop only");
    }
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and optional vocabulary fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    const ownerRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const commitSha = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toBe(spec.ggufRepo);
    expect(entry.hf.revision).toBe(spec.ggufRev);
    expect(entry.hf.weights).toBe(spec.weights);
    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const ggufUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");
    expect(ggufUrl.pathname).toBe(`/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`);

    if (spec.vocabulary) {
      expect(entry.hf.vocabulary).toEqual(spec.vocabulary);
      expect(entry.hf.vocabulary?.repo).toMatch(ownerRepo);
      expect(entry.hf.vocabulary?.revision).toMatch(commitSha);
      expect(entry.hf.vocabulary?.tokenizer).toMatch(safeFilename);

      const vocabUrl = new URL(
        `https://huggingface.co/${spec.vocabulary.repo}/resolve/${spec.vocabulary.revision}/${spec.vocabulary.tokenizer}`,
      );
      expect(vocabUrl.protocol).toBe("https:");
      expect(vocabUrl.hostname).toBe("huggingface.co");
      expect(vocabUrl.pathname).toBe(
        `/${spec.vocabulary.repo}/resolve/${spec.vocabulary.revision}/${spec.vocabulary.tokenizer}`,
      );
    } else {
      // Single-file GGUF carries tokenizer and chat template metadata internally.
      expect(entry.hf.vocabulary).toBeUndefined();
      expect(entry.hf.config).toBeUndefined();
      expect(entry.hf.tokenizer).toBeUndefined();
    }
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
    expect(meta.sizeBand).toBe("medium");
    expect(meta.deviceClass).toBe("android-8gb");
    expect(meta.tags).not.toContain("japanese");
    expect(meta.tags).not.toContain("thinking");
    expect(meta.tags).not.toContain("vision");
  });

  it("configures English sampling defaults, prompt/placeholder, and safe prompt substitution", () => {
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

    expect(filled("{prompt}", entry.prompt)).toBe(spec.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(spec.prompt);
    expect(filled("{prompt}", "Price $& / $$ test")).toBe("Price $& / $$ test");
  });

  it("verifies download confirmation, 4 GB vs 8 GB memory tier boundary, int6 downshift, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    // Both ~1.8 GB GGUF downloads exceed the 500 MB unasked threshold.
    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // 8 GB and unknown memory always fit without warnings; 2 GB fails and auto-downshifts to int6.
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");
    expect(fits(entry, 2, true)).toBe(false);
    expect(memoryWarning(entry, 2)).toContain(spec.name);
    expect(memoryWarning(entry, 2)).toContain(spec.expectedMemoryWarningMb);

    // 1.8 GB + 300 MB (2,100 MB) fits 4 GB half-budget (2 GiB), while 1.9 GB + 300 MB (2,200 MB) crosses into desktop-only.
    expect(fits(entry, 4, true)).toBe(spec.fits4Gb);
    expect(weightsFor(entry, null, 4)).toBe(spec.fits4Gb ? undefined : "int6");
    if (spec.fits4Gb) {
      expect(spec.converted + PAGE_MEMORY).toBeLessThanOrEqual(2 * 1024 ** 3);
      expect(memoryWarning(entry, 4)).toBe("");
    } else {
      expect(spec.converted + PAGE_MEMORY).toBeGreaterThan(2 * 1024 ** 3);
      expect(memoryWarning(entry, 4)).toContain(spec.expectedMemoryWarningMb);
    }

    expect(devicesOf(entry)).toEqual(spec.expectedDevices);
    expect(requiredMemoryGb(entry)).toBe(spec.expectedRequiredGb);

    // Both 1.8 GB and 1.9 GB exceed mobile Safari maxBufferSize (683 MiB) but fit 2 GiB desktop buffers.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.requiredMemoryGb).toBe(spec.expectedRequiredGb);
    expect(desktop8gb.bufferWarning).toBeUndefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");
    expect(mobile4gb.bufferWarning).toContain("maxBufferSize");
    expect(mobile4gb.alternativeId).toBeDefined();

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
    expect(lowRam2gb.alternativeId).toBeDefined();
  });
});
