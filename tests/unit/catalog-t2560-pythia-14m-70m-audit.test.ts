// T2560: Audit & regression tests for catalog models `hf-pythia-14m`
// (EleutherAI Pythia 14M) and `hf-pythia-70m` (EleutherAI Pythia 70M) — split
// catalog consistency, pinned Hugging Face GGUF & vocabulary fetch URLs,
// Apache 2.0 license attribution, tiny byte estimates (no download confirmation),
// GPT-NeoX base completion config, and mobile / iPhone SE WebGPU compatibility.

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

// hf-pythia-14m constants
const PYTHIA_14M_ID = "hf-pythia-14m";
const PYTHIA_14M_NAME = "EleutherAI Pythia 14M";
const PYTHIA_14M_DOWNLOAD = 16_750_496;
const PYTHIA_14M_CONVERTED = 16_000_000;
const PYTHIA_14M_ORIGINAL_REPO = "EleutherAI/pythia-14m-deduped";
const PYTHIA_14M_GGUF_REPO = "mradermacher/pythia-14m-GGUF";
const PYTHIA_14M_GGUF_REV = "6e0b616b2d66b8f2c6bb6f80fc661350a19d1dcf";
const PYTHIA_14M_VOCAB_REV = "7386d9a4ae45aef494a6e704910394def3037fc5";
const PYTHIA_14M_WEIGHTS = "pythia-14m.Q8_0.gguf";
const PYTHIA_14M_TOKENIZER = "tokenizer.json";

// hf-pythia-70m constants
const PYTHIA_70M_ID = "hf-pythia-70m";
const PYTHIA_70M_NAME = "EleutherAI Pythia 70M";
const PYTHIA_70M_DOWNLOAD = 76_722_400;
const PYTHIA_70M_CONVERTED = 79_000_000;
const PYTHIA_70M_ORIGINAL_REPO = "EleutherAI/pythia-70m-deduped";
const PYTHIA_70M_GGUF_REPO = "mradermacher/pythia-70m-deduped-GGUF";
const PYTHIA_70M_GGUF_REV = "de94e2866e79534ca28e66593069e941988ac217";
const PYTHIA_70M_VOCAB_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c";
const PYTHIA_70M_WEIGHTS = "pythia-70m-deduped.Q8_0.gguf";
const PYTHIA_70M_TOKENIZER = "tokenizer.json";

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

describe("T2560: catalog model hf-pythia-14m (EleutherAI Pythia 14M) audit", () => {
  const entry = loadModelEntry(PYTHIA_14M_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === PYTHIA_14M_ID);
  const raw = loadRawCatalogModel(PYTHIA_14M_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(PYTHIA_14M_ID)).toEqual(entry);
    expect(entry.id).toBe(PYTHIA_14M_ID);
    expect(entry.name).toBe(PYTHIA_14M_NAME);
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(PYTHIA_14M_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.download).toBe(PYTHIA_14M_DOWNLOAD);
    expect(entry.converted).toBe(PYTHIA_14M_CONVERTED);
    expect(entry.original).toBe(PYTHIA_14M_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("pythia");
    expect(entry.architecture).toBe("gpt_neox");
    expect(entry.params_b).toBe(0.014);
    expect(entry.context_length).toBe(2048);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(PYTHIA_14M_DOWNLOAD);
    expect(raw.model.converted).toBe(PYTHIA_14M_CONVERTED);
    expect(raw.model.original).toBe(PYTHIA_14M_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("English");
    expect(entry.note).toContain("17 MB");
    expect(entry.note).toContain("16 MB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(PYTHIA_14M_GGUF_REPO);
    expect(entry.hf.revision).toBe(PYTHIA_14M_GGUF_REV);
    expect(entry.hf.weights).toBe(PYTHIA_14M_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(PYTHIA_14M_ORIGINAL_REPO);
    expect(vocab.revision).toBe(PYTHIA_14M_VOCAB_REV);
    expect(vocab.tokenizer).toBe(PYTHIA_14M_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${PYTHIA_14M_GGUF_REPO}/resolve/${PYTHIA_14M_GGUF_REV}/${PYTHIA_14M_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${PYTHIA_14M_ORIGINAL_REPO}/resolve/${PYTHIA_14M_VOCAB_REV}/${PYTHIA_14M_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(PYTHIA_14M_GGUF_REPO);
    expect(LICENSES[PYTHIA_14M_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[PYTHIA_14M_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[PYTHIA_14M_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[PYTHIA_14M_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[PYTHIA_14M_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[PYTHIA_14M_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[PYTHIA_14M_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[PYTHIA_14M_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[PYTHIA_14M_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[PYTHIA_14M_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === PYTHIA_14M_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(PYTHIA_14M_NAME);

    const ggufGroup = allSources.find((item) => item.repo === PYTHIA_14M_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${PYTHIA_14M_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(PYTHIA_14M_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("eleutherai");
    expect(pickerMeta.familyId).toBe("pythia");
    expect(pickerMeta.sizeBand).toBe("tiny");
    expect(pickerMeta.deviceClass).toBe("iphone-se");
    expect(pickerMeta.asksBefore).toBe(false);
  });

  it("configures base completion mode (no chat template), default options, and English story sampling defaults", () => {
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
    expect(entry.prompt).toBe("Once upon a time");
    expect(entry.placeholder).toBe(
      "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
    );
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 16 MB byte estimates, no download confirmation, and comfortable mobile / iPhone SE fit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(PYTHIA_14M_CONVERTED);
    expect(modelBytes(entry, false)).toBe(PYTHIA_14M_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      PYTHIA_14M_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 16.8 MB download is well below the 500 MB confirmation threshold.
    expect(PYTHIA_14M_DOWNLOAD).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    // No automatic int6 downshift needed even on 1 GB devices; explicit ?bits overrides still work.
    for (const memGb of [1, 2, 4, 8]) {
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 1)).toBe("int8");

    expect(PYTHIA_14M_CONVERTED + PAGE_MEMORY).toBe(316_000_000);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
    expect(iphoneSe.bufferWarning).toBeUndefined();
    expect(iphoneSe.alternativeId).toBeUndefined();

    const lowRam1gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam1gb.level).toBe("comfortable");
    expect(lowRam1gb.backendHint).toBe("CPU (WASM SIMD)");
  });
});

describe("T2560: catalog model hf-pythia-70m (EleutherAI Pythia 70M) audit", () => {
  const entry = loadModelEntry(PYTHIA_70M_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === PYTHIA_70M_ID);
  const raw = loadRawCatalogModel(PYTHIA_70M_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(PYTHIA_70M_ID)).toEqual(entry);
    expect(entry.id).toBe(PYTHIA_70M_ID);
    expect(entry.name).toBe(PYTHIA_70M_NAME);
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(PYTHIA_70M_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.download).toBe(PYTHIA_70M_DOWNLOAD);
    expect(entry.converted).toBe(PYTHIA_70M_CONVERTED);
    expect(entry.original).toBe(PYTHIA_70M_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("pythia");
    expect(entry.architecture).toBe("gpt_neox");
    expect(entry.params_b).toBe(0.07);
    expect(entry.context_length).toBe(2048);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(PYTHIA_70M_DOWNLOAD);
    expect(raw.model.converted).toBe(PYTHIA_70M_CONVERTED);
    expect(raw.model.original).toBe(PYTHIA_70M_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("English");
    expect(entry.note).toContain("77 MB");
    expect(entry.note).toContain("79 MB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(PYTHIA_70M_GGUF_REPO);
    expect(entry.hf.revision).toBe(PYTHIA_70M_GGUF_REV);
    expect(entry.hf.weights).toBe(PYTHIA_70M_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(PYTHIA_70M_ORIGINAL_REPO);
    expect(vocab.revision).toBe(PYTHIA_70M_VOCAB_REV);
    expect(vocab.tokenizer).toBe(PYTHIA_70M_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${PYTHIA_70M_GGUF_REPO}/resolve/${PYTHIA_70M_GGUF_REV}/${PYTHIA_70M_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${PYTHIA_70M_ORIGINAL_REPO}/resolve/${PYTHIA_70M_VOCAB_REV}/${PYTHIA_70M_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(PYTHIA_70M_GGUF_REPO);
    expect(LICENSES[PYTHIA_70M_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[PYTHIA_70M_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[PYTHIA_70M_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[PYTHIA_70M_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[PYTHIA_70M_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[PYTHIA_70M_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[PYTHIA_70M_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[PYTHIA_70M_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[PYTHIA_70M_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[PYTHIA_70M_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === PYTHIA_70M_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(PYTHIA_70M_NAME);

    const ggufGroup = allSources.find((item) => item.repo === PYTHIA_70M_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${PYTHIA_70M_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(PYTHIA_70M_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("eleutherai");
    expect(pickerMeta.familyId).toBe("pythia");
    expect(pickerMeta.sizeBand).toBe("tiny");
    expect(pickerMeta.deviceClass).toBe("iphone-se");
    expect(pickerMeta.asksBefore).toBe(false);
  });

  it("configures base completion mode (no chat template), default options, and English story sampling defaults", () => {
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
    expect(entry.prompt).toBe("Once upon a time");
    expect(entry.placeholder).toBe(
      "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
    );
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 79 MB byte estimates, no download confirmation, and comfortable mobile / iPhone SE fit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(PYTHIA_70M_CONVERTED);
    expect(modelBytes(entry, false)).toBe(PYTHIA_70M_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      PYTHIA_70M_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 76.7 MB download is well below the 500 MB confirmation threshold.
    expect(PYTHIA_70M_DOWNLOAD).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    for (const memGb of [1, 2, 4, 8]) {
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 1)).toBe("int8");

    expect(PYTHIA_70M_CONVERTED + PAGE_MEMORY).toBe(379_000_000);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
    expect(iphoneSe.bufferWarning).toBeUndefined();
    expect(iphoneSe.alternativeId).toBeUndefined();

    const lowRam1gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam1gb.level).toBe("comfortable");
    expect(lowRam1gb.backendHint).toBe("CPU (WASM SIMD)");
  });
});
