// T2580: Audit & regression tests for catalog models `hf-deepseek-r1-0528-qwen3-8b`
// (DeepSeek-R1-0528 Qwen3 8B) and `hf-gpt-oss-20b-q4` (OpenAI gpt-oss 20B MoE
// (Q4_K_M)) — split catalog consistency, pinned Hugging Face GGUF & vocabulary
// fetch URLs, MIT / Apache 2.0 license attribution, 9.2 GB / 12.5 GB byte
// estimates, thinking / MoE Q4_K_M conversion config, and 16 GB desktop-only
// RAM & WebGPU buffer compatibility.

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

// hf-deepseek-r1-0528-qwen3-8b constants
const DEEPSEEK_ID = "hf-deepseek-r1-0528-qwen3-8b";
const DEEPSEEK_NAME = "DeepSeek-R1-0528 Qwen3 8B";
const DEEPSEEK_LICENSE = "MIT License";
const DEEPSEEK_DOWNLOAD = 8_709_517_696;
const DEEPSEEK_CONVERTED = 9_200_000_000;
const DEEPSEEK_ORIGINAL_REPO = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B";
const DEEPSEEK_GGUF_REPO = "bartowski/deepseek-ai_DeepSeek-R1-0528-Qwen3-8B-GGUF";
const DEEPSEEK_GGUF_REV = "75b8e3d4ecafa21b1f9a06209712f726d0ed77bc";
const DEEPSEEK_VOCAB_REV = "6e8885a6ff5c1dc5201574c8fd700323f23c25fa";
const DEEPSEEK_WEIGHTS = "deepseek-ai_DeepSeek-R1-0528-Qwen3-8B-Q8_0.gguf";
const DEEPSEEK_TOKENIZER = "tokenizer.json";

// hf-gpt-oss-20b-q4 constants
const GPTOSS_ID = "hf-gpt-oss-20b-q4";
const GPTOSS_NAME = "OpenAI gpt-oss 20B MoE (Q4_K_M)";
const GPTOSS_LICENSE = "Apache License 2.0";
const GPTOSS_DOWNLOAD = 11_624_759_488;
const GPTOSS_LOADED = 12_500_000_000;
const GPTOSS_ORIGINAL_REPO = "openai/gpt-oss-20b";
const GPTOSS_GGUF_REPO = "unsloth/gpt-oss-20b-GGUF";
const GPTOSS_GGUF_REV = "d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4";
const GPTOSS_VOCAB_REV = "6cee5e81ee83917806bbde320786a8fb61efebee";
const GPTOSS_WEIGHTS = "gpt-oss-20b-Q4_K_M.gguf";
const GPTOSS_TOKENIZER = "tokenizer.json";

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

describe("T2580: catalog model hf-deepseek-r1-0528-qwen3-8b (DeepSeek-R1-0528 Qwen3 8B) audit", () => {
  const entry = loadModelEntry(DEEPSEEK_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === DEEPSEEK_ID);
  const raw = loadRawCatalogModel(DEEPSEEK_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(DEEPSEEK_ID)).toEqual(entry);
    expect(entry.id).toBe(DEEPSEEK_ID);
    expect(entry.name).toBe(DEEPSEEK_NAME);
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["thinking", "gguf"]);
    expect(indexItem.download).toBe(DEEPSEEK_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(DEEPSEEK_DOWNLOAD);
    expect(entry.converted).toBe(DEEPSEEK_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.original).toBe(DEEPSEEK_ORIGINAL_REPO);
    expect(entry.thinks).toBe(true);
    expect(entry.family).toBe("deepseek");
    expect(entry.architecture).toBe("deepseek_v2");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(DEEPSEEK_DOWNLOAD);
    expect(raw.model.converted).toBe(DEEPSEEK_CONVERTED);
    expect(raw.model.original).toBe(DEEPSEEK_ORIGINAL_REPO);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("English");
    expect(entry.note).toContain(`${(DEEPSEEK_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(DEEPSEEK_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face Q8_0 GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(DEEPSEEK_GGUF_REPO);
    expect(entry.hf.revision).toBe(DEEPSEEK_GGUF_REV);
    expect(entry.hf.weights).toBe(DEEPSEEK_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(DEEPSEEK_ORIGINAL_REPO);
    expect(vocab.revision).toBe(DEEPSEEK_VOCAB_REV);
    expect(vocab.tokenizer).toBe(DEEPSEEK_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${DEEPSEEK_GGUF_REPO}/resolve/${DEEPSEEK_GGUF_REV}/${DEEPSEEK_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${DEEPSEEK_ORIGINAL_REPO}/resolve/${DEEPSEEK_VOCAB_REV}/${DEEPSEEK_TOKENIZER}`,
    );
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(DEEPSEEK_GGUF_REPO);
    expect(LICENSES[DEEPSEEK_ORIGINAL_REPO]).toBe(DEEPSEEK_LICENSE);
    expect(LICENSES[DEEPSEEK_GGUF_REPO]).toBe(DEEPSEEK_LICENSE);
    expect(CATALOG_RECIPES.licenses[DEEPSEEK_ORIGINAL_REPO]).toBe(DEEPSEEK_LICENSE);
    expect(CATALOG_RECIPES.licenses[DEEPSEEK_GGUF_REPO]).toBe(DEEPSEEK_LICENSE);
    expect(raw.licenses[DEEPSEEK_ORIGINAL_REPO]).toBe(DEEPSEEK_LICENSE);
    expect(raw.licenses[DEEPSEEK_GGUF_REPO]).toBe(DEEPSEEK_LICENSE);
    expect(NOTICES[DEEPSEEK_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[DEEPSEEK_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[DEEPSEEK_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[DEEPSEEK_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === DEEPSEEK_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(DEEPSEEK_LICENSE);
    expect(originalGroup?.names).toContain(DEEPSEEK_NAME);

    const ggufGroup = allSources.find((item) => item.repo === DEEPSEEK_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(DEEPSEEK_LICENSE);
    expect(ggufGroup?.names).toContain(`${DEEPSEEK_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(DEEPSEEK_GGUF_REPO);
    expect(pickerMeta.license).toBe(DEEPSEEK_LICENSE);
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("deepseek");
    expect(pickerMeta.tags).toEqual(["thinking"]);
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures thinking mode with 3584-token thinking budget, GGUF-derived template, and reasoning prompt defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.thinks).toBe(true);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("What is 17 times 24? Think first.");
    expect(entry.placeholder).toBe("Ask something that needs thinking");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 9.2 GB byte estimates, int6 downshift below 8 GB, 16 GB RAM requirement, and desktop WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(DEEPSEEK_CONVERTED);
    expect(modelBytes(entry, false)).toBe(DEEPSEEK_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      DEEPSEEK_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(DEEPSEEK_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 16)).toBeUndefined();
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    expect(DEEPSEEK_CONVERTED + PAGE_MEMORY).toBe(9_500_000_000);
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
    }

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
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktopBufferLimited = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktopBufferLimited.level).toBe("heavy");
    expect(desktopBufferLimited.bufferWarning).toContain("maxBufferSize");
    expect(desktopBufferLimited.alternativeId).toBeDefined();

    const ram8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(ram8gb.level).toBe("heavy");
    expect(ram8gb.bufferWarning).toContain("maxBufferSize");
    expect(ram8gb.alternativeId).toBeDefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
  });
});

describe("T2580: catalog model hf-gpt-oss-20b-q4 (OpenAI gpt-oss 20B MoE (Q4_K_M)) audit", () => {
  const entry = loadModelEntry(GPTOSS_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === GPTOSS_ID);
  const raw = loadRawCatalogModel(GPTOSS_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(GPTOSS_ID)).toEqual(entry);
    expect(entry.id).toBe(GPTOSS_ID);
    expect(entry.name).toBe(GPTOSS_NAME);
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(GPTOSS_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(GPTOSS_DOWNLOAD);
    expect(entry.converted).toBeUndefined();
    expect(entry.loaded).toBe(GPTOSS_LOADED);
    expect(entry.rebuilt).toBe(true);
    expect(entry.needs).toBe(16);
    expect(entry.original).toBe(GPTOSS_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("gpt-oss");
    expect(entry.architecture).toBe("gpt_oss");
    expect(entry.params_b).toBe(20.0);
    expect(entry.context_length).toBe(131072);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(GPTOSS_DOWNLOAD);
    expect(raw.model.loaded).toBe(GPTOSS_LOADED);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.needs).toBe(16);
    expect(raw.model.original).toBe(GPTOSS_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("MoE 4-bit weights");
    expect(entry.note).toContain(`${(GPTOSS_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(GPTOSS_LOADED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
  });

  it("pins valid Hugging Face Q4_K_M GGUF weights and tokenizer.json vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(GPTOSS_GGUF_REPO);
    expect(entry.hf.revision).toBe(GPTOSS_GGUF_REV);
    expect(entry.hf.weights).toBe(GPTOSS_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(GPTOSS_ORIGINAL_REPO);
    expect(vocab.revision).toBe(GPTOSS_VOCAB_REV);
    expect(vocab.tokenizer).toBe(GPTOSS_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${GPTOSS_GGUF_REPO}/resolve/${GPTOSS_GGUF_REV}/${GPTOSS_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${GPTOSS_ORIGINAL_REPO}/resolve/${GPTOSS_VOCAB_REV}/${GPTOSS_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(GPTOSS_GGUF_REPO);
    expect(LICENSES[GPTOSS_ORIGINAL_REPO]).toBe(GPTOSS_LICENSE);
    expect(LICENSES[GPTOSS_GGUF_REPO]).toBe(GPTOSS_LICENSE);
    expect(CATALOG_RECIPES.licenses[GPTOSS_ORIGINAL_REPO]).toBe(GPTOSS_LICENSE);
    expect(CATALOG_RECIPES.licenses[GPTOSS_GGUF_REPO]).toBe(GPTOSS_LICENSE);
    expect(raw.licenses[GPTOSS_ORIGINAL_REPO]).toBe(GPTOSS_LICENSE);
    expect(raw.licenses[GPTOSS_GGUF_REPO]).toBe(GPTOSS_LICENSE);
    expect(NOTICES[GPTOSS_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[GPTOSS_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[GPTOSS_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[GPTOSS_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === GPTOSS_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(GPTOSS_LICENSE);
    expect(originalGroup?.names).toContain(GPTOSS_NAME);

    const ggufGroup = allSources.find((item) => item.repo === GPTOSS_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(GPTOSS_LICENSE);
    expect(ggufGroup?.names).toContain(`${GPTOSS_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GPTOSS_GGUF_REPO);
    expect(pickerMeta.license).toBe(GPTOSS_LICENSE);
    expect(pickerMeta.makerId).toBe("openai");
    expect(pickerMeta.familyId).toBe("gpt-oss");
    expect(pickerMeta.tags).toEqual([]);
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures MoE block-preserving int8 conversion, GGUF-derived template, and instruction prompt defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
    });
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("What will be popular next? Name three things.");
    expect(entry.placeholder).toBe("Ask or instruct (e.g. What is the capital of Japan?)");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies 12.5 GB loaded byte estimates, fixed int8 block dtype, 16 GB RAM requirement, and desktop WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(GPTOSS_LOADED);
    expect(modelBytes(entry, false)).toBe(GPTOSS_LOADED);

    expect(GPTOSS_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Explicit conversion.dtype ("int8") with blocks: true stays fixed across memory tiers
    expect(weightsFor(entry, null, 16)).toBe("int8");
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, null, 2)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int8");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    expect(GPTOSS_LOADED + PAGE_MEMORY).toBe(12_800_000_000);
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("12,800 MB");
    }

    expect(devicesOf(entry)).toEqual([
      "desktop only (needs 16 GB of memory)",
      "Chrome and Firefox",
    ]);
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
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktopBufferLimited = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktopBufferLimited.level).toBe("heavy");
    expect(desktopBufferLimited.bufferWarning).toContain("maxBufferSize");
    expect(desktopBufferLimited.alternativeId).toBeDefined();

    const ram8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(ram8gb.level).toBe("heavy");
    expect(ram8gb.bufferWarning).toContain("maxBufferSize");
    expect(ram8gb.alternativeId).toBeDefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
  });
});
