// T2569: Audit & regression tests for 1B non-Japanese catalog models:
// - `hf-minicpm5-1b` (OpenBMB MiniCPM5 1B (no thinking))
// - `hf-llama-3.2-1b-instruct` (Meta Llama 3.2 1B Instruct)
// Verifies split catalog consistency, pinned HF GGUF & vocabulary resolve URLs
// (including 3-repo attribution on Llama 3.2), license attribution,
// 4 GB android-8gb memory tier, template/sampling defaults, and compatibility assessment.

import fs from "node:fs";
import path from "node:path";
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

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const TWO_GIB = 2 * 1024 * 1024 * 1024;
const FOUR_GIB = 4 * 1024 * 1024 * 1024;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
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

describe("T2569: catalog model hf-minicpm5-1b (OpenBMB MiniCPM5 1B (no thinking)) audit", () => {
  const MODEL_ID = "hf-minicpm5-1b";
  const SIBLING_THINKING_ID = "hf-minicpm5-1b-thinking";
  const EXPECTED_DOWNLOAD = 1_153_529_216;
  const EXPECTED_CONVERTED = 1_200_000_000;
  const ORIGINAL_REPO = "openbmb/MiniCPM5-1B";
  const GGUF_REPO = "openbmb/MiniCPM5-1B-GGUF";
  const GGUF_REV = "3d55fac80935ae6456986ad2384b5cbcc4d6c948";
  const VOCAB_REV = "87179e5c1f455ef22e6223592d2d61351b525bfc";
  const EXPECTED_LICENSE = "Apache License 2.0";

  const entry = loadModelEntry(MODEL_ID);
  const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(listedEntry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !listedEntry || !indexItem) return;

    expect(listedEntry).toEqual(entry);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("OpenBMB MiniCPM5 1B (no thinking)");
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("minicpm5");
    expect(entry.architecture).toBe("minicpm");
    expect(entry.params_b).toBe(1.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual([SIBLING_THINKING_ID, MODEL_ID]);
    expect(loadModelEntry(SIBLING_THINKING_ID)).toBeDefined();

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBeUndefined();
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.2 GB");
    expect(entry.note).toContain("English / 中文");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: GGUF_REPO,
      revision: GGUF_REV,
      weights: "MiniCPM5-1B-Q8_0.gguf",
      vocabulary: {
        repo: ORIGINAL_REPO,
        revision: VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/MiniCPM5-1B-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${ORIGINAL_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [ORIGINAL_REPO, GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("OpenBMB MiniCPM5 1B (no thinking)");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("OpenBMB MiniCPM5 1B (no thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("openbmb");
    expect(pickerMeta.familyId).toBe("minicpm5");
  });

  it("configures empty-think ChatML template, sampling defaults, and English prompts", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.95,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("What will be popular next? Name three things.");
    expect(entry.placeholder).toContain("capital of Japan");

    expect(entry.template).toBe(
      "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    if (!entry.template) return;
    const rendered = filled(entry.template, entry.prompt);
    expect(rendered).toBe(
      `<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("fits 4 GB tier (1.2 GB int8 + page memory) while flagging mobile 683 MiB GPU buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 1.2 GB + 300 MB = 1,500 MB exceeds half of 1/2 GiB RAM, but fits in 4 GiB+ (half = 2 GiB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(TWO_GIB);
    for (const memGb of [1, 2]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("1,500 MB");
    }
    for (const memGb of [4, 8]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, TWO_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");
    expect(mobile4Gb.bufferWarning).toBeDefined();
    expect(mobile4Gb.alternativeId).toBeDefined();

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: FOUR_GIB,
    });
    expect(desktop8Gb.level).toBe("comfortable");
    expect(desktop8Gb.bufferWarning).toBeUndefined();
  });
});

describe("T2569: catalog model hf-llama-3.2-1b-instruct (Meta Llama 3.2 1B Instruct) audit", () => {
  const MODEL_ID = "hf-llama-3.2-1b-instruct";
  const EXPECTED_DOWNLOAD = 1_321_083_008;
  const EXPECTED_CONVERTED = 1_400_000_000;
  const ORIGINAL_REPO = "meta-llama/Llama-3.2-1B-Instruct";
  const GGUF_REPO = "bartowski/Llama-3.2-1B-Instruct-GGUF";
  const VOCAB_REPO = "unsloth/Llama-3.2-1B-Instruct";
  const GGUF_REV = "067b946cf014b7c697f3654f621d577a3e3afd1c";
  const VOCAB_REV = "5a8abab4a5d6f164389b1079fb721cfab8d7126c";
  const EXPECTED_LICENSE = "Llama 3.2 Community License";

  const entry = loadModelEntry(MODEL_ID);
  const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(listedEntry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !listedEntry || !indexItem) return;

    expect(listedEntry).toEqual(entry);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Meta Llama 3.2 1B Instruct");
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("llama-3.2");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(1.0);
    expect(entry.context_length).toBe(131072);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBeUndefined();
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.3 GB");
    expect(entry.note).toContain("1.4 GB");
    expect(entry.note).toContain("English");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and unsloth vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: GGUF_REPO,
      revision: GGUF_REV,
      weights: "Llama-3.2-1B-Instruct-Q8_0.gguf",
      vocabulary: {
        repo: VOCAB_REPO,
        revision: VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/Llama-3.2-1B-Instruct-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${VOCAB_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent Llama 3.2 Community License attribution across all three repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [ORIGINAL_REPO, GGUF_REPO, VOCAB_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Meta Llama 3.2 1B Instruct");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Meta Llama 3.2 1B Instruct (GGUF)");

    const vocabGroup = allSources.find((item) => item.repo === VOCAB_REPO);
    expect(vocabGroup).toBeDefined();
    expect(vocabGroup?.license).toBe(EXPECTED_LICENSE);
    expect(vocabGroup?.names).toContain("Meta Llama 3.2 1B Instruct (copy)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("meta");
    expect(pickerMeta.familyId).toBe("llama-3.2");
  });

  it("configures tokenizer defaults, non-thinking instruct sampling parameters, and English prompts", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("What will be popular next? Name three things.");
    expect(entry.placeholder).toContain("capital of Japan");
  });

  it("fits 4 GB tier (1.4 GB int8 + page memory) while flagging mobile 683 MiB GPU buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 1.4 GB + 300 MB = 1,700 MB exceeds half of 1/2 GiB RAM, but fits in 4 GiB+ (half = 2 GiB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(TWO_GIB);
    for (const memGb of [1, 2]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("1,700 MB");
    }
    for (const memGb of [4, 8]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, TWO_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");
    expect(mobile4Gb.bufferWarning).toBeDefined();
    expect(mobile4Gb.alternativeId).toBeDefined();

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: FOUR_GIB,
    });
    expect(desktop8Gb.level).toBe("comfortable");
    expect(desktop8Gb.bufferWarning).toBeUndefined();
  });
});
