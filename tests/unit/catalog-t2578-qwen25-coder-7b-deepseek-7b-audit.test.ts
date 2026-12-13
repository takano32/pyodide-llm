// T2578: Audit & regression tests for catalog models `hf-qwen2.5-coder-7b-instruct`
// (Alibaba Qwen2.5 Coder 7B Instruct) and `hf-deepseek-r1-qwen-7b` (DeepSeek-R1 Distill Qwen 7B) —
// split catalog consistency, pinned HF GGUF & vocabulary resolve URLs, Apache License 2.0 / MIT
// attribution, Qwen2.5 coding / DeepSeek-R1 thinking templates & defaults, and 16 GB desktop-gpu
// compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { ASKS_CODE, QWEN3_OWN_BOS, QWEN25 } from "../../src/models/formats.ts";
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

describe("T2578: catalog model hf-qwen2.5-coder-7b-instruct (Alibaba Qwen2.5 Coder 7B Instruct) audit", () => {
  const MODEL_ID = "hf-qwen2.5-coder-7b-instruct";
  const EXPECTED_LICENSE = "Apache License 2.0";
  const EXPECTED_DOWNLOAD = 8_098_525_984;
  const EXPECTED_CONVERTED = 8_600_000_000;
  const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct";
  const EXPECTED_GGUF_REPO = "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF";
  const EXPECTED_GGUF_REV = "1f629da0c8bed16b9e50cee91c70693650e66c35";
  const EXPECTED_VOCAB_REV = "c03e6d358207e414f1eca0bb1891e29f1db0e242";
  const EXPECTED_WEIGHTS = "Qwen2.5-Coder-7B-Instruct-Q8_0.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and MODELS", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === MODEL_ID)).toBe(true);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Alibaba Qwen2.5 Coder 7B Instruct");
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("qwen2.5");
    expect(entry.architecture).toBe("qwen2");
    expect(entry.params_b).toBe(7);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("writes code");
    expect(entry.note).toContain("8.1 GB");
    expect(entry.note).toContain("8.6 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json URLs", () => {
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

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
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
    expect(originalGroup?.names).toContain("Alibaba Qwen2.5 Coder 7B Instruct");
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Alibaba Qwen2.5 Coder 7B Instruct (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("qwen2.5");
  });

  it("configures Qwen2.5 ChatML template, BOS/stop tokens, and English coding prompt defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(QWEN3_OWN_BOS);
    expect(entry.template).toBe(QWEN25);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe(ASKS_CODE.prompt);
    expect(entry.placeholder).toBe(ASKS_CODE.placeholder);

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`,
    );
  });

  it("verifies 16 GB desktop-gpu tier, int6 downshift on <= 4 GB RAM, and WebGPU buffer limits", () => {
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
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    // 8,600 MB + 300 MB = 8,900 MB fits in 16 GB / 32 GB / unknown, but not 8 GB or 4 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(8_900_000_000);
    for (const memGb of [16, 32, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("8,900 MB");
    expect(fits(entry, 4, true)).toBe(false);

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");
    expect(desktop8gb.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb.alternativeId).toBeDefined();

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});

describe("T2578: catalog model hf-deepseek-r1-qwen-7b (DeepSeek-R1 Distill Qwen 7B) audit", () => {
  const MODEL_ID = "hf-deepseek-r1-qwen-7b";
  const EXPECTED_LICENSE = "MIT License";
  const EXPECTED_DOWNLOAD = 8_098_525_344;
  const EXPECTED_CONVERTED = 8_600_000_000;
  const EXPECTED_ORIGINAL_REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B";
  const EXPECTED_GGUF_REPO = "mradermacher/DeepSeek-R1-Distill-Qwen-7B-GGUF";
  const EXPECTED_GGUF_REV = "75e791d579161aa4082e642c8b84ea7814829698";
  const EXPECTED_VOCAB_REV = "916b56a44061fd5cd7d6a8fb632557ed4f724f60";
  const EXPECTED_WEIGHTS = "DeepSeek-R1-Distill-Qwen-7B.Q8_0.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and MODELS", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === MODEL_ID)).toBe(true);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("DeepSeek-R1 Distill Qwen 7B");
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("deepseek");
    expect(entry.architecture).toBe("deepseek_v2");
    expect(entry.params_b).toBe(7);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("8.1 GB");
    expect(entry.note).toContain("8.6 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json URLs", () => {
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

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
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
    expect(originalGroup?.names).toContain("DeepSeek-R1 Distill Qwen 7B");
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("DeepSeek-R1 Distill Qwen 7B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("deepseek");
    expect(pickerMeta.familyId).toBe("deepseek");
    expect(pickerMeta.tags).toEqual(["thinking"]);
  });

  it("configures converter-supplied template, thinking budget, and DeepSeek-R1 sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.generation.thinking).toBeGreaterThan(0);
    expect(entry.generation.thinking).toBeLessThan(entry.context_length ?? 0);
    expect(entry.prompt).toBe("What is 17 times 24? Think first.");
    expect(entry.placeholder).toBe("Ask something that needs thinking");
  });

  it("verifies 16 GB desktop-gpu tier, int6 downshift on <= 4 GB RAM, and WebGPU buffer limits", () => {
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
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    // 8,600 MB + 300 MB = 8,900 MB fits in 16 GB / 32 GB / unknown, but not 8 GB or 4 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(8_900_000_000);
    for (const memGb of [16, 32, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("8,900 MB");
    expect(fits(entry, 4, true)).toBe(false);

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");
    expect(desktop8gb.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb.alternativeId).toBeDefined();

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});
