// T2556: Audit & regression tests for catalog models `hf-gemma-3-27b-q2`
// (Google Gemma 3 27B (Q2_K)) and `hf-qwen3.5-35b-a3b-iq2`
// (Alibaba Qwen3.5 35B-A3B MoE (IQ2_XXS)) — split catalog consistency,
// Hugging Face GGUF / vocabulary / mmproj fetch URLs, Gemma Terms of Use & Apache 2.0
// license/notice attribution, 2-bit block-quantized loaded byte estimates,
// tokenizer/template/generation defaults, and 16 GB 64-bit desktop device-fit limits.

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
import { QWEN35_AT_ONCE, qwen35 } from "../../src/models/formats.ts";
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
const FOUR_GIB_BYTES = 4 * 1024 * 1024 * 1024;
const EIGHT_GIB_BYTES = 8 * 1024 * 1024 * 1024;
const SIXTEEN_GIB_BYTES = 16 * 1024 * 1024 * 1024;
const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const SHA_PATTERN = /^[0-9a-f]{40}$/;
const SAFE_FILENAME = /^[A-Za-z0-9._-]+$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
  notices: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (
    !isRecord(parsed) ||
    !Array.isArray(parsed.models) ||
    !isRecord(parsed.licenses) ||
    !isRecord(parsed.notices)
  ) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return { model: found, licenses: parsed.licenses, notices: parsed.notices };
}

describe("T2556: catalog model hf-gemma-3-27b-q2 (Google Gemma 3 27B (Q2_K)) audit", () => {
  const MODEL_ID = "hf-gemma-3-27b-q2";
  const EXPECTED_DOWNLOAD = 10_503_720_672;
  const EXPECTED_LOADED = 11_300_000_000;
  const EXPECTED_ORIGINAL_REPO = "google/gemma-3-27b-it";
  const EXPECTED_GGUF_REPO = "unsloth/gemma-3-27b-it-GGUF";
  const EXPECTED_GGUF_REV = "7cd0121f2530b00e42c4df952d4cad4418c0b3c1";
  const EXPECTED_VOCAB_REPO = "unsloth/gemma-3-27b-it";
  const EXPECTED_VOCAB_REV = "7a5a3053dbd5d1d58e48159e87b9df2fc545a49a";
  const EXPECTED_WEIGHTS = "gemma-3-27b-it-Q2_K.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";
  const EXPECTED_LICENSE = "Gemma Terms of Use";
  const EXPECTED_NOTICE =
    "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms";

  const entry = loadModelEntry(MODEL_ID);
  const listed = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(listed).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !listed || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(listed).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Google Gemma 3 27B (Q2_K)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.converted).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.needs).toBe(16);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("gemma-3");
    expect(entry.architecture).toBe("gemma3");
    expect(entry.params_b).toBe(27.0);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.needs).toBe(16);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB (GGUF)`);
    expect(entry.note).toContain(`kept as it is: ${(EXPECTED_LOADED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF & vocabulary repositories, commit revisions, and asset URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_VOCAB_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(entry.hf?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.vocabulary?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.vocabulary?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(SAFE_FILENAME);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Gemma Terms of Use license and notice attribution across all three repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO, EXPECTED_VOCAB_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    expect(NOTICES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(NOTICES[EXPECTED_GGUF_REPO]).toBeUndefined();
    expect(NOTICES[EXPECTED_VOCAB_REPO]).toBeUndefined();

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe(EXPECTED_LICENSE);
    expect(groupedOriginal?.notice).toBe(EXPECTED_NOTICE);
    expect(groupedOriginal?.names).toContain("Google Gemma 3 27B (Q2_K)");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain("Google Gemma 3 27B (Q2_K) (GGUF)");

    const groupedVocab = sources().find((item) => item.repo === EXPECTED_VOCAB_REPO);
    expect(groupedVocab).toBeDefined();
    expect(groupedVocab?.license).toBe(EXPECTED_LICENSE);
    expect(groupedVocab?.names).toContain("Google Gemma 3 27B (Q2_K) (copy)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.familyId).toBe("gemma-3");
  });

  it("configures Gemma 3 block-quantized conversion, stop tokens, sampling defaults, and converter-supplied template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
    });
    expect(entry.options).toEqual({
      stop_tokens: [1, 2, 106],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      top_k: 64,
      repetition_penalty: 1,
    });
    expect(entry.template).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
  });

  it("enforces 16 GB 64-bit desktop memory tier, loaded GGUF sizing, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);

    expect(EXPECTED_LOADED).toBeGreaterThan(EIGHT_GIB_BYTES);
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB_BYTES);
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int8");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Google Gemma 3 27B (Q2_K)");
    }
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([
      "desktop only (needs 16 GB of memory)",
      "Chrome and Firefox",
    ]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, FOUR_GIB_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB_BYTES)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB_BYTES,
    });
    expect(desktop16gb.level).toBe("comfortable");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB_BYTES,
    });
    expect(desktop8gb.level).toBe("heavy");
    expect(desktop8gb.bufferWarning).toBeDefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
  });
});

describe("T2556: catalog model hf-qwen3.5-35b-a3b-iq2 (Alibaba Qwen3.5 35B-A3B MoE (IQ2_XXS)) audit", () => {
  const MODEL_ID = "hf-qwen3.5-35b-a3b-iq2";
  const EXPECTED_DOWNLOAD = 10_656_955_008;
  const EXPECTED_LOADED = 11_500_000_000;
  const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.5-35B-A3B";
  const EXPECTED_GGUF_REPO = "unsloth/Qwen3.5-35B-A3B-GGUF";
  const EXPECTED_GGUF_REV = "bc014a17be43adabd7066b7a86075ff935c6a4e2";
  const EXPECTED_VOCAB_REV = "2508b2437e382c605eb0fc52b83f5545960f6b4a";
  const EXPECTED_WEIGHTS = "Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";
  const EXPECTED_MMPROJ_FILE = "mmproj-F16.gguf";
  const EXPECTED_MMPROJ_BYTES = 899_283_648;
  const EXPECTED_LICENSE = "Apache License 2.0";

  const entry = loadModelEntry(MODEL_ID);
  const listed = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(listed).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !listed || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(listed).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Alibaba Qwen3.5 35B-A3B MoE (IQ2_XXS)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(true);
    expect(indexItem.tags).toEqual(["japanese", "vision", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.converted).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.needs).toBe(16);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(35.0);
    expect(entry.context_length).toBe(131072);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.needs).toBe(16);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB (GGUF)`);
    expect(entry.note).toContain(`kept as it is: ${(EXPECTED_LOADED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("MoE 2-bit weights");
    expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF, vocabulary, and vision mmproj repositories, revisions, and URLs", () => {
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
      mmproj: {
        repo: EXPECTED_GGUF_REPO,
        revision: EXPECTED_GGUF_REV,
        file: EXPECTED_MMPROJ_FILE,
        bytes: EXPECTED_MMPROJ_BYTES,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(entry.hf?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.vocabulary?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.vocabulary?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.mmproj?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.mmproj?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(SAFE_FILENAME);
    expect(entry.hf?.mmproj?.file).toMatch(SAFE_FILENAME);
    expect(entry.hf?.mmproj?.bytes).toBeGreaterThan(0);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );

    const mmprojUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_MMPROJ_FILE}`,
    );
    expect(mmprojUrl.protocol).toBe("https:");
    expect(mmprojUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_MMPROJ_FILE}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across GGUF and original repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe(EXPECTED_LICENSE);
    expect(groupedOriginal?.names).toContain("Alibaba Qwen3.5 35B-A3B MoE (IQ2_XXS)");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain("Alibaba Qwen3.5 35B-A3B MoE (IQ2_XXS) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.familyId).toBe("qwen3.5");
  });

  it("configures Qwen3.5 block-quantized conversion, BOS/stop/special tokens, sampling defaults, and pre-closed <think> template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
      longest: 262144,
    });
    expect(entry.options).toEqual(qwen35);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBe(QWEN35_AT_ONCE);
    if (!entry.template) return;
    const rendered = filled(entry.template, `  ${entry.prompt}  `);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
    expect(rendered).not.toContain("{prompt:trim}");
  });

  it("enforces 16 GB 64-bit desktop memory tier, loaded GGUF sizing, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);

    expect(EXPECTED_LOADED).toBeGreaterThan(EIGHT_GIB_BYTES);
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB_BYTES);
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int8");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Alibaba Qwen3.5 35B-A3B MoE (IQ2_XXS)");
    }
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([
      "desktop only (needs 16 GB of memory)",
      "Chrome and Firefox",
    ]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, FOUR_GIB_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB_BYTES)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB_BYTES,
    });
    expect(desktop16gb.level).toBe("comfortable");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB_BYTES,
    });
    expect(desktop8gb.level).toBe("heavy");
    expect(desktop8gb.bufferWarning).toBeDefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
  });
});
