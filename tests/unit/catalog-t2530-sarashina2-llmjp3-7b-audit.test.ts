// T2530: Audit & regression tests for catalog models `hf-sarashina2-7b`
// (SB Intuitions sarashina2 7B) and `hf-llm-jp-3-7.2b-instruct3`
// (llm-jp-3 7.2B instruct3) — split catalog consistency, pinned Hugging Face
// GGUF & vocabulary fetch URLs, MIT / Apache 2.0 license attribution,
// byte estimates, tokenizer/template/sampling config, and > 4 GiB desktop-only /
// Chrome & Firefox / WebGPU buffer compatibility.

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

// hf-sarashina2-7b constants
const SARASHINA_ID = "hf-sarashina2-7b";
const SARASHINA_NAME = "SB Intuitions sarashina2 7B";
const SARASHINA_DOWNLOAD = 7_775_676_416;
const SARASHINA_CONVERTED = 8_200_000_000;
const SARASHINA_ORIGINAL_REPO = "sbintuitions/sarashina2-7b";
const SARASHINA_GGUF_REPO = "QuantFactory/sarashina2-7b-GGUF";
const SARASHINA_GGUF_REV = "83d29cb7330a9067192b1a2986947388da144d1d";
const SARASHINA_VOCAB_REV = "15b989b8a4eb6f68b990787fc1016def7dabf0bb";
const SARASHINA_WEIGHTS = "sarashina2-7b.Q8_0.gguf";
const SARASHINA_TOKENIZER = "tokenizer.model";
const SARASHINA_LICENSE = "MIT License";

// hf-llm-jp-3-7.2b-instruct3 constants
const LLMJP_ID = "hf-llm-jp-3-7.2b-instruct3";
const LLMJP_NAME = "llm-jp-3 7.2B instruct3";
const LLMJP_DOWNLOAD = 7_750_991_872;
const LLMJP_CONVERTED = 8_200_000_000;
const LLMJP_ORIGINAL_REPO = "llm-jp/llm-jp-3-7.2b-instruct3";
const LLMJP_GGUF_REPO = "mmnga/llm-jp-3-7.2b-instruct3-gguf";
const LLMJP_GGUF_REV = "368515ca8b89be62ee58cbdfbc225c762564c0c2";
const LLMJP_VOCAB_REV = "cdd4c7f3296fdc7785423a864bd9a86ce4c15915";
const LLMJP_WEIGHTS = "llm-jp-3-7.2b-instruct3-Q8_0.gguf";
const LLMJP_TOKENIZER = "tokenizer.json";
const LLMJP_LICENSE = "Apache License 2.0";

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

describe("T2530: catalog model hf-sarashina2-7b (SB Intuitions sarashina2 7B) audit", () => {
  const entry = loadModelEntry(SARASHINA_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === SARASHINA_ID);
  const raw = loadRawCatalogModel(SARASHINA_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(SARASHINA_ID)).toEqual(entry);
    expect(entry.id).toBe(SARASHINA_ID);
    expect(entry.name).toBe(SARASHINA_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(SARASHINA_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(SARASHINA_DOWNLOAD);
    expect(entry.converted).toBe(SARASHINA_CONVERTED);
    expect(entry.original).toBe(SARASHINA_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("sarashina");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(7.0);
    expect(entry.context_length).toBe(8192);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(SARASHINA_DOWNLOAD);
    expect(raw.model.converted).toBe(SARASHINA_CONVERTED);
    expect(raw.model.original).toBe(SARASHINA_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(SARASHINA_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(SARASHINA_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and SentencePiece tokenizer.model URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(SARASHINA_GGUF_REPO);
    expect(entry.hf.revision).toBe(SARASHINA_GGUF_REV);
    expect(entry.hf.weights).toBe(SARASHINA_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(SARASHINA_ORIGINAL_REPO);
    expect(vocab.revision).toBe(SARASHINA_VOCAB_REV);
    expect(vocab.tokenizer).toBe(SARASHINA_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${SARASHINA_GGUF_REPO}/resolve/${SARASHINA_GGUF_REV}/${SARASHINA_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${SARASHINA_ORIGINAL_REPO}/resolve/${SARASHINA_VOCAB_REV}/${SARASHINA_TOKENIZER}`,
    );
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(SARASHINA_GGUF_REPO);
    expect(LICENSES[SARASHINA_ORIGINAL_REPO]).toBe(SARASHINA_LICENSE);
    expect(LICENSES[SARASHINA_GGUF_REPO]).toBe(SARASHINA_LICENSE);
    expect(CATALOG_RECIPES.licenses[SARASHINA_ORIGINAL_REPO]).toBe(SARASHINA_LICENSE);
    expect(CATALOG_RECIPES.licenses[SARASHINA_GGUF_REPO]).toBe(SARASHINA_LICENSE);
    expect(raw.licenses[SARASHINA_ORIGINAL_REPO]).toBe(SARASHINA_LICENSE);
    expect(raw.licenses[SARASHINA_GGUF_REPO]).toBe(SARASHINA_LICENSE);
    expect(NOTICES[SARASHINA_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[SARASHINA_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[SARASHINA_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[SARASHINA_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === SARASHINA_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(SARASHINA_LICENSE);
    expect(originalGroup?.names).toContain(SARASHINA_NAME);

    const ggufGroup = allSources.find((item) => item.repo === SARASHINA_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(SARASHINA_LICENSE);
    expect(ggufGroup?.names).toContain(`${SARASHINA_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(SARASHINA_GGUF_REPO);
    expect(pickerMeta.license).toBe(SARASHINA_LICENSE);
    expect(pickerMeta.makerId).toBe("sb-intuitions");
    expect(pickerMeta.familyId).toBe("sarashina");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures base completion mode (no chat template), default options, and Japanese sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りは");
    expect(entry.placeholder).toBe("文章の書き出しを入力（例: 富士山は、）");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 8.2 GB byte estimates, int6 downshift, desktop-only Chrome+Firefox tier, and WebGPU buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(SARASHINA_CONVERTED);
    expect(modelBytes(entry, false)).toBe(SARASHINA_CONVERTED);
    expect(SARASHINA_CONVERTED).toBeGreaterThan(2 ** 32);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      SARASHINA_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(SARASHINA_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(SARASHINA_CONVERTED + PAGE_MEMORY).toBe(8_500_000_000);
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("8,500 MB");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktop8gb4gibBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gibBuf.level).toBe("heavy");
    expect(desktop8gb4gibBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb4gibBuf.alternativeId).toBeDefined();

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

describe("T2530: catalog model hf-llm-jp-3-7.2b-instruct3 (llm-jp-3 7.2B instruct3) audit", () => {
  const entry = loadModelEntry(LLMJP_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === LLMJP_ID);
  const raw = loadRawCatalogModel(LLMJP_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(LLMJP_ID)).toEqual(entry);
    expect(entry.id).toBe(LLMJP_ID);
    expect(entry.name).toBe(LLMJP_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(LLMJP_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(LLMJP_DOWNLOAD);
    expect(entry.converted).toBe(LLMJP_CONVERTED);
    expect(entry.original).toBe(LLMJP_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(7.2);
    expect(entry.context_length).toBe(4096);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(LLMJP_DOWNLOAD);
    expect(raw.model.converted).toBe(LLMJP_CONVERTED);
    expect(raw.model.original).toBe(LLMJP_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("answers instructions");
    expect(entry.note).toContain(`${(LLMJP_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(LLMJP_CONVERTED / 1e9).toFixed(1)} GB`);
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

    expect(entry.hf.repo).toBe(LLMJP_GGUF_REPO);
    expect(entry.hf.revision).toBe(LLMJP_GGUF_REV);
    expect(entry.hf.weights).toBe(LLMJP_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(LLMJP_ORIGINAL_REPO);
    expect(vocab.revision).toBe(LLMJP_VOCAB_REV);
    expect(vocab.tokenizer).toBe(LLMJP_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${LLMJP_GGUF_REPO}/resolve/${LLMJP_GGUF_REV}/${LLMJP_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${LLMJP_ORIGINAL_REPO}/resolve/${LLMJP_VOCAB_REV}/${LLMJP_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(LLMJP_GGUF_REPO);
    expect(LICENSES[LLMJP_ORIGINAL_REPO]).toBe(LLMJP_LICENSE);
    expect(LICENSES[LLMJP_GGUF_REPO]).toBe(LLMJP_LICENSE);
    expect(CATALOG_RECIPES.licenses[LLMJP_ORIGINAL_REPO]).toBe(LLMJP_LICENSE);
    expect(CATALOG_RECIPES.licenses[LLMJP_GGUF_REPO]).toBe(LLMJP_LICENSE);
    expect(raw.licenses[LLMJP_ORIGINAL_REPO]).toBe(LLMJP_LICENSE);
    expect(raw.licenses[LLMJP_GGUF_REPO]).toBe(LLMJP_LICENSE);
    expect(NOTICES[LLMJP_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[LLMJP_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[LLMJP_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[LLMJP_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === LLMJP_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(LLMJP_LICENSE);
    expect(originalGroup?.names).toContain(LLMJP_NAME);

    const ggufGroup = allSources.find((item) => item.repo === LLMJP_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(LLMJP_LICENSE);
    expect(ggufGroup?.names).toContain(`${LLMJP_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(LLMJP_GGUF_REPO);
    expect(pickerMeta.license).toBe(LLMJP_LICENSE);
    expect(pickerMeta.makerId).toBe("llm-jp");
    expect(pickerMeta.familyId).toBe("llm-jp-3");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures llm-jp-3 stop tokens, Japanese Alpaca instruction template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({ stop_tokens: [1, 2, 7] });
    expect(entry.template).toBe(
      "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。\n\n### 指示:\n{prompt}\n\n### 応答:\n",
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。\n\n### 指示:\nこれからの流行りを3つ挙げてください。\n\n### 応答:\n",
    );
    expect(filled(entry.template ?? "", "価格 $& / $$ テスト")).toContain("価格 $& / $$ テスト");
  });

  it("verifies 8.2 GB byte estimates, int6 downshift, desktop-only Chrome+Firefox tier, and WebGPU buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(LLMJP_CONVERTED);
    expect(modelBytes(entry, false)).toBe(LLMJP_CONVERTED);
    expect(LLMJP_CONVERTED).toBeGreaterThan(2 ** 32);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      LLMJP_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(LLMJP_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(LLMJP_CONVERTED + PAGE_MEMORY).toBe(8_500_000_000);
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("8,500 MB");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktop8gb4gibBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gibBuf.level).toBe("heavy");
    expect(desktop8gb4gibBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb4gibBuf.alternativeId).toBeDefined();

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
