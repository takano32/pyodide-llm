// T2550: Audit & regression tests for catalog models `hf-granite-4.2-8b`
// (IBM Granite 4.2 8B (no thinking)) and `hf-qwen3.5-9b-thinking`
// (Alibaba Qwen3.5 9B (thinking)) — split catalog consistency, pinned Hugging Face
// GGUF & vocabulary fetch URLs, sibling weight sharing, Apache 2.0 license attribution,
// 9.9 GB / 10.1 GB converted byte estimates, Granite / Qwen3.5 specials & templates,
// and 16 GB RAM / > 8 GiB WebGPU buffer compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { qwen35 } from "../../src/models/formats.ts";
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

const OWNER_REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const COMMIT_SHA_RE = /^[0-9a-f]{40}$/;
const SAFE_FILENAME_RE = /^[A-Za-z0-9._-]+$/;
const EXPECTED_LICENSE = "Apache License 2.0";

// hf-granite-4.2-8b constants
const GRANITE_ID = "hf-granite-4.2-8b";
const GRANITE_SIBLING_ID = "hf-granite-4.2-8b-thinking";
const GRANITE_NAME = "IBM Granite 4.2 8B (no thinking)";
const GRANITE_DOWNLOAD = 9_345_613_952;
const GRANITE_CONVERTED = 9_900_000_000;
const GRANITE_ORIGINAL_REPO = "ibm-granite/granite-4.2-8b";
const GRANITE_GGUF_REPO = "ibm-granite/granite-4.2-8b-GGUF";
const GRANITE_GGUF_REV = "93f3f6a8938ee922b784cf4e5b4203cd3428df8f";
const GRANITE_VOCAB_REV = "f8de16cdcdbc6c779ca517604e050d82cc119e44";
const GRANITE_WEIGHTS = "granite-4.2-8b-Q8_0.gguf";
const GRANITE_TOKENIZER = "tokenizer.json";

// hf-qwen3.5-9b-thinking constants
const QWEN35_ID = "hf-qwen3.5-9b-thinking";
const QWEN35_SIBLING_ID = "hf-qwen3.5-9b";
const QWEN35_NAME = "Alibaba Qwen3.5 9B (thinking)";
const QWEN35_DOWNLOAD = 9_527_502_048;
const QWEN35_CONVERTED = 10_100_000_000;
const QWEN35_ORIGINAL_REPO = "Qwen/Qwen3.5-9B";
const QWEN35_GGUF_REPO = "unsloth/Qwen3.5-9B-GGUF";
const QWEN35_GGUF_REV = "3885219b6810b007914f3a7950a8d1b469d598a5";
const QWEN35_VOCAB_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a";
const QWEN35_WEIGHTS = "Qwen3.5-9B-Q8_0.gguf";
const QWEN35_TOKENIZER = "tokenizer.json";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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

describe("T2550: catalog model hf-granite-4.2-8b (IBM Granite 4.2 8B (no thinking)) audit", () => {
  const entry = loadModelEntry(GRANITE_ID);
  const sibling = loadModelEntry(GRANITE_SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === GRANITE_ID);
  const raw = loadRawCatalogModel(GRANITE_ID);

  it("matches across catalog/models.json, split generated artifacts, and sibling sharing metadata", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(GRANITE_ID)).toEqual(entry);
    expect(entry.id).toBe(GRANITE_ID);
    expect(entry.name).toBe(GRANITE_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(GRANITE_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(GRANITE_DOWNLOAD);
    expect(entry.converted).toBe(GRANITE_CONVERTED);
    expect(entry.original).toBe(GRANITE_ORIGINAL_REPO);
    expect(entry.family).toBe("granite");
    expect(entry.architecture).toBe("granite");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toEqual([GRANITE_SIBLING_ID, GRANITE_ID]);
    expect(sibling).toBeDefined();

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(GRANITE_DOWNLOAD);
    expect(raw.model.converted).toBe(GRANITE_CONVERTED);
    expect(raw.model.original).toBe(GRANITE_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("answers at once");
    expect(entry.note).toContain(`${(GRANITE_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(GRANITE_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json URLs shared with thinking sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(GRANITE_GGUF_REPO);
    expect(entry.hf.revision).toBe(GRANITE_GGUF_REV);
    expect(entry.hf.weights).toBe(GRANITE_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(GRANITE_ORIGINAL_REPO);
    expect(vocab.revision).toBe(GRANITE_VOCAB_REV);
    expect(vocab.tokenizer).toBe(GRANITE_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    expect(sibling.hf).toEqual(entry.hf);
    expect(sibling.shares).toEqual(entry.shares);
    expect(sibling.download).toBe(entry.download);
    expect(sibling.converted).toBe(entry.converted);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${GRANITE_GGUF_REPO}/resolve/${GRANITE_GGUF_REV}/${GRANITE_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${GRANITE_ORIGINAL_REPO}/resolve/${GRANITE_VOCAB_REV}/${GRANITE_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(GRANITE_GGUF_REPO);
    expect(LICENSES[GRANITE_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[GRANITE_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[GRANITE_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[GRANITE_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[GRANITE_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[GRANITE_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[GRANITE_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[GRANITE_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[GRANITE_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[GRANITE_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === GRANITE_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(GRANITE_NAME);

    const ggufGroup = allSources.find((item) => item.repo === GRANITE_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${GRANITE_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GRANITE_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("ibm");
    expect(pickerMeta.familyId).toBe("granite");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures Granite 4.2 specials, no-thinking ChatML template, and non-thinking sampling defaults", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options.bos).toBe(100256);
    expect(entry.options.stop_tokens).toEqual([100256, 100257, 100283]);
    expect(entry.options.specials).toHaveLength(14);
    for (const token of [
      "<|im_start|>",
      "<|im_end|>",
      "<think>",
      "</think>",
      "<tool_call>",
      "</tool_call>",
    ]) {
      expect(entry.options.specials).toContain(token);
    }

    expect(entry.template).toBe(
      "system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>",
    );
    expect(sibling.template).toContain("<think>\n");
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
    });
    expect(entry.generation.thinking).toBeUndefined();
    expect(sibling.generation.thinking).toBe(3584);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "system\n<|im_end|>\n<|im_start|>user\nこれからの流行りを3つ挙げてください。<|im_end|>\n<|im_start|>assistant\n<think></think>",
    );
    expect(filled(entry.template ?? "", "価格 $& / $$ テスト")).toContain("価格 $& / $$ テスト");
  });

  it("verifies 9.9 GB byte estimates, 16 GB RAM requirement, desktop-only Chrome+Firefox tier, and > 8 GiB buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(GRANITE_CONVERTED);
    expect(modelBytes(entry, false)).toBe(GRANITE_CONVERTED);
    expect(GRANITE_CONVERTED).toBeGreaterThan(8 * 1024 ** 3);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      GRANITE_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(GRANITE_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(GRANITE_CONVERTED + PAGE_MEMORY).toBe(10_200_000_000);
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("10,200 MB");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");
    expect(desktop8gb.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb.alternativeId).toBeDefined();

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

describe("T2550: catalog model hf-qwen3.5-9b-thinking (Alibaba Qwen3.5 9B (thinking)) audit", () => {
  const entry = loadModelEntry(QWEN35_ID);
  const sibling = loadModelEntry(QWEN35_SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === QWEN35_ID);
  const raw = loadRawCatalogModel(QWEN35_ID);

  it("matches across catalog/models.json, split generated artifacts, and sibling sharing metadata", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(QWEN35_ID)).toEqual(entry);
    expect(entry.id).toBe(QWEN35_ID);
    expect(entry.name).toBe(QWEN35_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(QWEN35_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(QWEN35_DOWNLOAD);
    expect(entry.converted).toBe(QWEN35_CONVERTED);
    expect(entry.original).toBe(QWEN35_ORIGINAL_REPO);
    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(9.0);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toEqual([QWEN35_ID, QWEN35_SIBLING_ID]);
    expect(sibling).toBeDefined();

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(QWEN35_DOWNLOAD);
    expect(raw.model.converted).toBe(QWEN35_CONVERTED);
    expect(raw.model.original).toBe(QWEN35_ORIGINAL_REPO);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain(`${(QWEN35_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(QWEN35_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json URLs shared with non-thinking sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(QWEN35_GGUF_REPO);
    expect(entry.hf.revision).toBe(QWEN35_GGUF_REV);
    expect(entry.hf.weights).toBe(QWEN35_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(QWEN35_ORIGINAL_REPO);
    expect(vocab.revision).toBe(QWEN35_VOCAB_REV);
    expect(vocab.tokenizer).toBe(QWEN35_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    expect(sibling.hf).toEqual(entry.hf);
    expect(sibling.shares).toEqual(entry.shares);
    expect(sibling.download).toBe(entry.download);
    expect(sibling.converted).toBe(entry.converted);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${QWEN35_GGUF_REPO}/resolve/${QWEN35_GGUF_REV}/${QWEN35_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${QWEN35_ORIGINAL_REPO}/resolve/${QWEN35_VOCAB_REV}/${QWEN35_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(QWEN35_GGUF_REPO);
    expect(LICENSES[QWEN35_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[QWEN35_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[QWEN35_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[QWEN35_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[QWEN35_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[QWEN35_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[QWEN35_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[QWEN35_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[QWEN35_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[QWEN35_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === QWEN35_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(QWEN35_NAME);

    const ggufGroup = allSources.find((item) => item.repo === QWEN35_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${QWEN35_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(QWEN35_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("qwen3.5");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures Qwen3.5 special tokens, thinking budget, and trimmed thinking template", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(qwen35);
    expect(entry.template).toBe("user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n");
    expect(sibling.template).toContain("<think>\n\n</think>");
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
      thinking: 3584,
    });
    expect(entry.generation.thinking).toBeGreaterThan(0);
    expect(entry.generation.thinking).toBeLessThan(entry.context_length ?? 0);
    expect(sibling.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`);
  });

  it("verifies 10.1 GB byte estimates, 16 GB RAM requirement, desktop-only Chrome+Firefox tier, and > 8 GiB buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(QWEN35_CONVERTED);
    expect(modelBytes(entry, false)).toBe(QWEN35_CONVERTED);
    expect(QWEN35_CONVERTED).toBeGreaterThan(8 * 1024 ** 3);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      QWEN35_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(QWEN35_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(QWEN35_CONVERTED + PAGE_MEMORY).toBe(10_400_000_000);
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("10,400 MB");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");
    expect(desktop8gb.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb.alternativeId).toBeDefined();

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
