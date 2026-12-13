// T2538: Audit & regression tests for catalog models `hf-llama-3-karamaru-v1`
// (Sakana AI Llama 3 Karamaru v1) and `hf-llama-3.1-swallow-8b-instruct`
// (Science Tokyo Llama 3.1 Swallow 8B Instruct) — split catalog consistency, pinned HF GGUF &
// vocabulary resolve URLs, Llama 3 / 3.1 license attribution, tokenizer/generation config,
// and 16 GB desktop-only / Chrome & Firefox device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { ASKED_JAPANESE } from "../../src/models/formats.ts";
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

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const SHA_PATTERN = /^[0-9a-f]{40}$/;
const SAFE_FILENAME = /^[A-Za-z0-9._-]+$/;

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

describe("T2538: catalog model hf-llama-3-karamaru-v1 (Sakana AI Llama 3 Karamaru v1) audit", () => {
  const MODEL_ID = "hf-llama-3-karamaru-v1";
  const EXPECTED_DOWNLOAD = 8_540_772_576;
  const EXPECTED_CONVERTED = 9_000_000_000;
  const EXPECTED_ORIGINAL_REPO = "SakanaAI/Llama-3-Karamaru-v1";
  const EXPECTED_GGUF_REPO = "mradermacher/Llama-3-Karamaru-v1-GGUF";
  const EXPECTED_GGUF_REV = "84ad8f4021eaa476e25d4f943504cddd4260f966";
  const EXPECTED_VOCAB_REV = "17411929aa0ef76daa51e7c0d0b986d65c877a58";
  const EXPECTED_WEIGHTS = "Llama-3-Karamaru-v1.Q8_0.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";
  const EXPECTED_LICENSE = "Meta Llama 3 Community License";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Sakana AI Llama 3 Karamaru v1");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("llama-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(8);
    expect(entry.context_length).toBe(8192);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("8.5 GB");
    expect(entry.note).toContain("9.0 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(entry.hf?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf?.vocabulary?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.vocabulary?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(SAFE_FILENAME);

    const ggufUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Meta Llama 3 Community License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Sakana AI Llama 3 Karamaru v1");
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Sakana AI Llama 3 Karamaru v1 (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("sakana-ai");
    expect(pickerMeta.familyId).toBe("llama-3");
  });

  it("configures tokenizer.json vocabulary, top_k=50 sampling defaults, and Japanese prompt", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.9,
      top_k: 50,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe(ASKED_JAPANESE.prompt);
    expect(entry.placeholder).toBe(ASKED_JAPANESE.placeholder);
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 16 GB tier classification, 64-bit WASM desktop-only fit, and WebGPU buffer limits", () => {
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

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 9,000 MB + 300 MB = 9,300 MB exceeds 8 GiB, stepping up to 16 GB tier.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(9_300_000_000);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4, 8]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain("9,300 MB");
    }
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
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

    const desktop8gbBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gbBuf.level).toBe("heavy");
    expect(desktop8gbBuf.label).toBe("GPU buffer limit");

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});

describe("T2538: catalog model hf-llama-3.1-swallow-8b-instruct (Science Tokyo Llama 3.1 Swallow 8B Instruct) audit", () => {
  const MODEL_ID = "hf-llama-3.1-swallow-8b-instruct";
  const EXPECTED_DOWNLOAD = 8_540_772_672;
  const EXPECTED_CONVERTED = 9_000_000_000;
  const EXPECTED_ORIGINAL_REPO = "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5";
  const EXPECTED_GGUF_REPO = "mmnga/Llama-3.1-Swallow-8B-Instruct-v0.5-gguf";
  const EXPECTED_GGUF_REV = "dc00f584312c641eb7af415f7f44bcc4487350cb";
  const EXPECTED_VOCAB_REV = "b1f8317099a97e790ec872c1225ca155979b4816";
  const EXPECTED_WEIGHTS = "Llama-3.1-Swallow-8B-Instruct-v0.5-Q8_0.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";
  const EXPECTED_LICENSE = "Meta Llama 3.1 Community License and Gemma Terms of Use";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Science Tokyo Llama 3.1 Swallow 8B Instruct");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("llama-3.1");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(8);
    expect(entry.context_length).toBe(131072);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("8.5 GB");
    expect(entry.note).toContain("9.0 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(entry.hf?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf?.vocabulary?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.vocabulary?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(SAFE_FILENAME);

    const ggufUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Meta Llama 3.1 + Gemma license attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Science Tokyo Llama 3.1 Swallow 8B Instruct");
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Science Tokyo Llama 3.1 Swallow 8B Instruct (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("science-tokyo");
    expect(pickerMeta.familyId).toBe("llama-3.1");
  });

  it("configures tokenizer.json vocabulary, Japanese instruction sampling defaults, and prompt", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe(ASKED_JAPANESE.prompt);
    expect(entry.placeholder).toBe(ASKED_JAPANESE.placeholder);
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 16 GB tier classification, 64-bit WASM desktop-only fit, and WebGPU buffer limits", () => {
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

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 9,000 MB + 300 MB = 9,300 MB exceeds 8 GiB, stepping up to 16 GB tier.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(9_300_000_000);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4, 8]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain("9,300 MB");
    }
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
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

    const desktop8gbBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gbBuf.level).toBe("heavy");
    expect(desktop8gbBuf.label).toBe("GPU buffer limit");

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});
