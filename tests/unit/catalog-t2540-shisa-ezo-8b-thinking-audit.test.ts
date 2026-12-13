// T2540: Audit & regression tests for catalog models `hf-shisa-v2.1-qwen3-8b`
// (Shisa V2.1 Qwen3 8B) and `hf-qwen3-ezo-8b-beta-thinking`
// (AXCXEPT Qwen3 EZO 8B beta (thinking)) — split catalog consistency, pinned
// Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 license attribution,
// 9.2 GB converted byte estimates, Qwen3 ChatML / thinking templates, shared
// weights with non-thinking sibling, and 16 GB / > 8 GiB WebGPU buffer compatibility.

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

// hf-shisa-v2.1-qwen3-8b constants
const SHISA_ID = "hf-shisa-v2.1-qwen3-8b";
const SHISA_NAME = "Shisa V2.1 Qwen3 8B";
const SHISA_DOWNLOAD = 8_709_519_392;
const SHISA_CONVERTED = 9_200_000_000;
const SHISA_ORIGINAL_REPO = "shisa-ai/shisa-v2.1-qwen3-8b";
const SHISA_GGUF_REPO = "mradermacher/shisa-v2.1-qwen3-8b-GGUF";
const SHISA_GGUF_REV = "9b9187f69adca28b8e2b9490b2c151fcb85c0df6";
const SHISA_VOCAB_REV = "0b0fe7c76dac910510ccd04fc807fdbdbc2fc16e";
const SHISA_WEIGHTS = "shisa-v2.1-qwen3-8b.Q8_0.gguf";
const SHISA_TOKENIZER = "tokenizer.json";

// hf-qwen3-ezo-8b-beta-thinking constants
const EZO_ID = "hf-qwen3-ezo-8b-beta-thinking";
const EZO_SIBLING_ID = "hf-qwen3-ezo-8b-beta";
const EZO_NAME = "AXCXEPT Qwen3 EZO 8B beta (thinking)";
const EZO_DOWNLOAD = 8_709_519_008;
const EZO_CONVERTED = 9_200_000_000;
const EZO_ORIGINAL_REPO = "AXCXEPT/Qwen3-EZO-8B-beta";
const EZO_GGUF_REPO = "mradermacher/Qwen3-EZO-8B-beta-GGUF";
const EZO_GGUF_REV = "1867b17511f6bb9659fc7b6f585cae4a62bdcac7";
const EZO_VOCAB_REV = "c7458182662d2fa15da5e41a17427319e6f265f5";
const EZO_WEIGHTS = "Qwen3-EZO-8B-beta.Q8_0.gguf";
const EZO_TOKENIZER = "tokenizer.json";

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

describe("T2540: catalog model hf-shisa-v2.1-qwen3-8b (Shisa V2.1 Qwen3 8B) audit", () => {
  const entry = loadModelEntry(SHISA_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === SHISA_ID);
  const raw = loadRawCatalogModel(SHISA_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(SHISA_ID)).toEqual(entry);
    expect(entry.id).toBe(SHISA_ID);
    expect(entry.name).toBe(SHISA_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(SHISA_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(SHISA_DOWNLOAD);
    expect(entry.converted).toBe(SHISA_CONVERTED);
    expect(entry.original).toBe(SHISA_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("shisa");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(8192);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(SHISA_DOWNLOAD);
    expect(raw.model.converted).toBe(SHISA_CONVERTED);
    expect(raw.model.original).toBe(SHISA_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("answers at once");
    expect(entry.note).toContain(`${(SHISA_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(SHISA_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(SHISA_GGUF_REPO);
    expect(entry.hf.revision).toBe(SHISA_GGUF_REV);
    expect(entry.hf.weights).toBe(SHISA_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(SHISA_ORIGINAL_REPO);
    expect(vocab.revision).toBe(SHISA_VOCAB_REV);
    expect(vocab.tokenizer).toBe(SHISA_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${SHISA_GGUF_REPO}/resolve/${SHISA_GGUF_REV}/${SHISA_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${SHISA_ORIGINAL_REPO}/resolve/${SHISA_VOCAB_REV}/${SHISA_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(SHISA_GGUF_REPO);
    expect(LICENSES[SHISA_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[SHISA_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[SHISA_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[SHISA_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[SHISA_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[SHISA_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[SHISA_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[SHISA_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[SHISA_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[SHISA_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === SHISA_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(SHISA_NAME);

    const ggufGroup = allSources.find((item) => item.repo === SHISA_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${SHISA_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(SHISA_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("shisa-ai");
    expect(pickerMeta.familyId).toBe("shisa");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures Qwen3 ChatML no-thinking template, BOS/stop tokens, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    });
    expect(entry.template).toBe(
      "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
    });
    expect(entry.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "user\nこれからの流行りを3つ挙げてください。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    expect(filled(entry.template ?? "", "価格 $& / $$ テスト")).toContain("価格 $& / $$ テスト");
  });

  it("verifies 9.2 GB byte estimates, 16 GB RAM requirement, desktop-only Chrome+Firefox tier, and > 8 GiB buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(SHISA_CONVERTED);
    expect(modelBytes(entry, false)).toBe(SHISA_CONVERTED);
    expect(SHISA_CONVERTED).toBeGreaterThan(8 * 1024 ** 3);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      SHISA_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(SHISA_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 9,200 MB + 300 MB = 9,500 MB exceeds 8 GiB, so 16 GB RAM is required (fits 16 GB or unknown, not <= 8 GB).
    expect(SHISA_CONVERTED + PAGE_MEMORY).toBe(9_500_000_000);
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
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

describe("T2540: catalog model hf-qwen3-ezo-8b-beta-thinking (AXCXEPT Qwen3 EZO 8B beta (thinking)) audit", () => {
  const entry = loadModelEntry(EZO_ID);
  const sibling = loadModelEntry(EZO_SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === EZO_ID);
  const raw = loadRawCatalogModel(EZO_ID);

  it("matches across catalog/models.json, split generated artifacts, and sibling sharing metadata", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(EZO_ID)).toEqual(entry);
    expect(entry.id).toBe(EZO_ID);
    expect(entry.name).toBe(EZO_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EZO_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EZO_DOWNLOAD);
    expect(entry.converted).toBe(EZO_CONVERTED);
    expect(entry.original).toBe(EZO_ORIGINAL_REPO);
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(40960);
    expect(entry.shares).toEqual([EZO_ID, EZO_SIBLING_ID]);
    expect(sibling).toBeDefined();

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EZO_DOWNLOAD);
    expect(raw.model.converted).toBe(EZO_CONVERTED);
    expect(raw.model.original).toBe(EZO_ORIGINAL_REPO);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain(`${(EZO_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EZO_CONVERTED / 1e9).toFixed(1)} GB`);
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

    expect(entry.hf.repo).toBe(EZO_GGUF_REPO);
    expect(entry.hf.revision).toBe(EZO_GGUF_REV);
    expect(entry.hf.weights).toBe(EZO_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(EZO_ORIGINAL_REPO);
    expect(vocab.revision).toBe(EZO_VOCAB_REV);
    expect(vocab.tokenizer).toBe(EZO_TOKENIZER);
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
      `/${EZO_GGUF_REPO}/resolve/${EZO_GGUF_REV}/${EZO_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EZO_ORIGINAL_REPO}/resolve/${EZO_VOCAB_REV}/${EZO_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EZO_GGUF_REPO);
    expect(LICENSES[EZO_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[EZO_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EZO_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EZO_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EZO_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EZO_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EZO_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[EZO_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EZO_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EZO_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EZO_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(EZO_NAME);

    const ggufGroup = allSources.find((item) => item.repo === EZO_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${EZO_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EZO_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("qwen3");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures Qwen3 thinking budget, ChatML template, and BOS/stop tokens", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    });
    expect(entry.template).toBe("user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    expect(sibling.template).toContain("<think>\n\n</think>");
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.generation.thinking).toBeGreaterThan(0);
    expect(entry.generation.thinking).toBeLessThan(entry.context_length ?? 0);
    expect(sibling.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "user\nこれからの流行りを3つ挙げてください。<|im_end|>\n<|im_start|>assistant\n",
    );
    expect(filled(entry.template ?? "", "価格 $& / $$ テスト")).toContain("価格 $& / $$ テスト");
  });

  it("verifies 9.2 GB byte estimates, 16 GB RAM requirement, desktop-only Chrome+Firefox tier, and > 8 GiB buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EZO_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EZO_CONVERTED);
    expect(EZO_CONVERTED).toBeGreaterThan(8 * 1024 ** 3);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      EZO_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(EZO_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(EZO_CONVERTED + PAGE_MEMORY).toBe(9_500_000_000);
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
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
