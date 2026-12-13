// T2579: Audit & regression tests for 8B English Llama-based catalog models:
// - `hf-deepseek-r1-llama-8b` (DeepSeek-R1 Distill Llama 8B)
// - `hf-llama-3.1-8b-instruct` (Meta Llama 3.1 8B Instruct)
// Verifies split catalog consistency, pinned HF GGUF & vocabulary resolve URLs
// (including 3-repo attribution on Llama 3.1), license attribution,
// >8 GiB 16 GB desktop memory tier, thinking/instruct sampling defaults, and compatibility assessment.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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
const EIGHT_GIB = 8 * 1024 * 1024 * 1024;
const SIXTEEN_GIB = 16 * 1024 * 1024 * 1024;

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

describe("T2579: catalog model hf-deepseek-r1-llama-8b (DeepSeek-R1 Distill Llama 8B) audit", () => {
  const MODEL_ID = "hf-deepseek-r1-llama-8b";
  const EXPECTED_DOWNLOAD = 8_540_773_376;
  const EXPECTED_CONVERTED = 9_000_000_000;
  const ORIGINAL_REPO = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B";
  const GGUF_REPO = "mradermacher/DeepSeek-R1-Distill-Llama-8B-GGUF";
  const GGUF_REV = "5c27c16fe2584d3a33b8633c8df944ce5f22a6b7";
  const VOCAB_REV = "6a6f4aa4197940add57724a7707d069478df56b1";
  const EXPECTED_LICENSE =
    "MIT License (derived from Llama 3.1 8B, originally under the Llama 3.1 Community License)";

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
    expect(entry.name).toBe("DeepSeek-R1 Distill Llama 8B");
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

    expect(entry.family).toBe("deepseek");
    expect(entry.architecture).toBe("deepseek_v2");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("8.5 GB");
    expect(entry.note).toContain("9.0 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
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
      weights: "DeepSeek-R1-Distill-Llama-8B.Q8_0.gguf",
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
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/DeepSeek-R1-Distill-Llama-8B.Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${ORIGINAL_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent MIT (Llama 3.1 derived) license attribution across licenses.ts, recipes, and sources()", () => {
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
    expect(originalGroup?.names).toContain("DeepSeek-R1 Distill Llama 8B");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("DeepSeek-R1 Distill Llama 8B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("deepseek");
    expect(pickerMeta.familyId).toBe("deepseek");
  });

  it("configures tokenizer defaults, thinking budget, and reasoning prompt metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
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
    expect(entry.prompt).toBe("What is 17 times 24? Think first.");
    expect(entry.placeholder).toBe("Ask something that needs thinking");
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and warns even at 8 GB cap", () => {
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

    // 9.0 GB + 300 MB = 9,300 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("9,300 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("9,300 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("exceeds");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB,
    });
    expect(desktop8Gb.level).toBe("heavy");
    expect(desktop8Gb.bufferWarning).toBeDefined();
    expect(desktop8Gb.alternativeId).toBeDefined();

    const desktop16Gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop16Gb.level).toBe("comfortable");
    expect(desktop16Gb.bufferWarning).toBeUndefined();

    const desktop32Gb = assessCompatibility(entry, {
      deviceMemory: 32,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop32Gb.level).toBe("comfortable");
  });
});

describe("T2579: catalog model hf-llama-3.1-8b-instruct (Meta Llama 3.1 8B Instruct) audit", () => {
  const MODEL_ID = "hf-llama-3.1-8b-instruct";
  const EXPECTED_DOWNLOAD = 8_540_775_840;
  const EXPECTED_CONVERTED = 9_000_000_000;
  const ORIGINAL_REPO = "meta-llama/Llama-3.1-8B-Instruct";
  const GGUF_REPO = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF";
  const VOCAB_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct";
  const GGUF_REV = "bf5b95e96dac0462e2a09145ec66cae9a3f12067";
  const VOCAB_REV = "a2856192dd7c25b842431f39c179a6c2c2f627d1";
  const EXPECTED_LICENSE = "Llama 3.1 Community License";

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
    expect(entry.name).toBe("Meta Llama 3.1 8B Instruct");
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
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("llama-3.1");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(131072);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBeUndefined();
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("8.5 GB");
    expect(entry.note).toContain("9.0 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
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
      weights: "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf",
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
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${VOCAB_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent Llama 3.1 Community License attribution across all three repos", () => {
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
    expect(originalGroup?.names).toContain("Meta Llama 3.1 8B Instruct");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Meta Llama 3.1 8B Instruct (GGUF)");

    const vocabGroup = allSources.find((item) => item.repo === VOCAB_REPO);
    expect(vocabGroup).toBeDefined();
    expect(vocabGroup?.license).toBe(EXPECTED_LICENSE);
    expect(vocabGroup?.names).toContain("Meta Llama 3.1 8B Instruct (copy)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("meta");
    expect(pickerMeta.familyId).toBe("llama-3.1");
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

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and warns even at 8 GB cap", () => {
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

    // 9.0 GB + 300 MB = 9,300 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("9,300 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("9,300 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("exceeds");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB,
    });
    expect(desktop8Gb.level).toBe("heavy");
    expect(desktop8Gb.bufferWarning).toBeDefined();
    expect(desktop8Gb.alternativeId).toBeDefined();

    const desktop16Gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop16Gb.level).toBe("comfortable");
    expect(desktop16Gb.bufferWarning).toBeUndefined();

    const desktop32Gb = assessCompatibility(entry, {
      deviceMemory: 32,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop32Gb.level).toBe("comfortable");
  });
});
