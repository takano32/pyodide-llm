// T2559: Audit & regression tests for 12B Mistral NeMo Japanese catalog models:
// - `hf-mistral-nemo-japanese-instruct-2408` (CyberAgent Mistral NeMo Japanese Instruct 2408)
// - `hf-shisa-v2-mistral-nemo-12b` (Shisa V2 Mistral NeMo 12B)
// Verifies split catalog consistency, pinned HF GGUF & vocabulary resolve URLs,
// Apache License 2.0 attribution, 12B (>8 GiB) 16 GB desktop memory tier,
// tokenizer/template/generation defaults, and compatibility assessment.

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
const EXPECTED_LICENSE = "Apache License 2.0";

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

describe("T2559: catalog model hf-mistral-nemo-japanese-instruct-2408 (CyberAgent Mistral NeMo Japanese Instruct 2408) audit", () => {
  const MODEL_ID = "hf-mistral-nemo-japanese-instruct-2408";
  const EXPECTED_DOWNLOAD = 13_022_390_944;
  const EXPECTED_CONVERTED = 13_800_000_000;
  const ORIGINAL_REPO = "cyberagent/Mistral-Nemo-Japanese-Instruct-2408";
  const GGUF_REPO = "QuantFactory/Mistral-Nemo-Japanese-Instruct-2408-GGUF";
  const GGUF_REV = "f85f4a1794ea316ee0f4b1931810c94cfe7c71c0";
  const VOCAB_REV = "8591f78522a5d651209fc9f354c848508db7a3eb";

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
    expect(entry.name).toBe("CyberAgent Mistral NeMo Japanese Instruct 2408");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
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

    expect(entry.family).toBe("mistral");
    expect(entry.architecture).toBe("mistral");
    expect(entry.params_b).toBe(12.0);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBeUndefined();
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("13.0 GB");
    expect(entry.note).toContain("13.8 GB");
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
      weights: "Mistral-Nemo-Japanese-Instruct-2408.Q8_0.gguf",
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
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/Mistral-Nemo-Japanese-Instruct-2408.Q8_0.gguf`,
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
    expect(originalGroup?.names).toContain("CyberAgent Mistral NeMo Japanese Instruct 2408");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("CyberAgent Mistral NeMo Japanese Instruct 2408 (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("cyberagent");
    expect(pickerMeta.familyId).toBe("mistral");
  });

  it("configures tokenizer defaults, non-thinking instruct sampling parameters, and Japanese prompts", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 1,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and exceeds 8 GB desktop cap", () => {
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

    // 13.8 GB + 300 MB = 14,100 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("14,100 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("14,100 MB");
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
    expect(desktop8Gb.level).toBe("exceeds");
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

describe("T2559: catalog model hf-shisa-v2-mistral-nemo-12b (Shisa V2 Mistral NeMo 12B) audit", () => {
  const MODEL_ID = "hf-shisa-v2-mistral-nemo-12b";
  const EXPECTED_DOWNLOAD = 13_022_373_632;
  const EXPECTED_CONVERTED = 13_800_000_000;
  const ORIGINAL_REPO = "shisa-ai/shisa-v2-mistral-nemo-12b";
  const GGUF_REPO = "mradermacher/shisa-v2-mistral-nemo-12b-GGUF";
  const GGUF_REV = "d99e19bd10bc80adba7d0ff698aa598d1dcf4fde";
  const VOCAB_REV = "63f3d399b0013b868fa1bcd006bf45490cc1579c";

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
    expect(entry.name).toBe("Shisa V2 Mistral NeMo 12B");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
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

    expect(entry.family).toBe("shisa");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(12.0);
    expect(entry.context_length).toBe(8192);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBeUndefined();
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("13.0 GB");
    expect(entry.note).toContain("13.8 GB");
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
      weights: "shisa-v2-mistral-nemo-12b.Q8_0.gguf",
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
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/shisa-v2-mistral-nemo-12b.Q8_0.gguf`,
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
    expect(originalGroup?.names).toContain("Shisa V2 Mistral NeMo 12B");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Shisa V2 Mistral NeMo 12B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("shisa-ai");
    expect(pickerMeta.familyId).toBe("shisa");
  });

  it("configures tokenizer defaults, non-thinking instruct sampling parameters, and Japanese prompts", () => {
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
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and exceeds 8 GB desktop cap", () => {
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

    // 13.8 GB + 300 MB = 14,100 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("14,100 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("14,100 MB");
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
    expect(desktop8Gb.level).toBe("exceeds");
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
