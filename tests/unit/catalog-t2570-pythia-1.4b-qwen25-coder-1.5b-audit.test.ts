// T2570: Audit & regression tests for catalog models `hf-pythia-1.4b`
// (EleutherAI Pythia 1.4B) and `hf-qwen2.5-coder-1.5b-instruct`
// (Alibaba Qwen2.5 Coder 1.5B Instruct) — split catalog consistency, pinned
// Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 license attribution,
// 1.6 GB / 1.7 GB byte estimates, GPT-NeoX / Qwen2.5 ChatML template config,
// and 4 GB RAM / mobile WebGPU buffer compatibility.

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

// hf-pythia-1.4b constants
const PYTHIA_ID = "hf-pythia-1.4b";
const PYTHIA_NAME = "EleutherAI Pythia 1.4B";
const PYTHIA_DOWNLOAD = 1_506_738_080;
const PYTHIA_CONVERTED = 1_600_000_000;
const PYTHIA_ORIGINAL_REPO = "EleutherAI/pythia-1.4b";
const PYTHIA_GGUF_REPO = "mradermacher/pythia-1.4b-GGUF";
const PYTHIA_GGUF_REV = "24c447e001d1db62d2af39a31084b71de854b24d";
const PYTHIA_VOCAB_REV = "fedc38a16eea3bd36a96b906d78d11d2ce18ed79";
const PYTHIA_WEIGHTS = "pythia-1.4b.Q8_0.gguf";
const PYTHIA_TOKENIZER = "tokenizer.json";

// hf-qwen2.5-coder-1.5b-instruct constants
const CODER_ID = "hf-qwen2.5-coder-1.5b-instruct";
const CODER_NAME = "Alibaba Qwen2.5 Coder 1.5B Instruct";
const CODER_DOWNLOAD = 1_646_573_344;
const CODER_CONVERTED = 1_700_000_000;
const CODER_ORIGINAL_REPO = "Qwen/Qwen2.5-Coder-1.5B-Instruct";
const CODER_GGUF_REPO = "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF";
const CODER_GGUF_REV = "1af47f78b1f9b0c242fabe43f7a365d5a67f3207";
const CODER_VOCAB_REV = "2e1fd397ee46e1388853d2af2c993145b0f1098a";
const CODER_WEIGHTS = "Qwen2.5-Coder-1.5B-Instruct-Q8_0.gguf";
const CODER_TOKENIZER = "tokenizer.json";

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

describe("T2570: catalog model hf-pythia-1.4b (EleutherAI Pythia 1.4B) audit", () => {
  const entry = loadModelEntry(PYTHIA_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === PYTHIA_ID);
  const raw = loadRawCatalogModel(PYTHIA_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(PYTHIA_ID)).toEqual(entry);
    expect(entry.id).toBe(PYTHIA_ID);
    expect(entry.name).toBe(PYTHIA_NAME);
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(PYTHIA_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(PYTHIA_DOWNLOAD);
    expect(entry.converted).toBe(PYTHIA_CONVERTED);
    expect(entry.original).toBe(PYTHIA_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("pythia");
    expect(entry.architecture).toBe("gpt_neox");
    expect(entry.params_b).toBe(1.4);
    expect(entry.context_length).toBe(2048);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(PYTHIA_DOWNLOAD);
    expect(raw.model.converted).toBe(PYTHIA_CONVERTED);
    expect(raw.model.original).toBe(PYTHIA_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("English");
    expect(entry.note).toContain(`${(PYTHIA_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(PYTHIA_CONVERTED / 1e9).toFixed(1)} GB`);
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

    expect(entry.hf.repo).toBe(PYTHIA_GGUF_REPO);
    expect(entry.hf.revision).toBe(PYTHIA_GGUF_REV);
    expect(entry.hf.weights).toBe(PYTHIA_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(PYTHIA_ORIGINAL_REPO);
    expect(vocab.revision).toBe(PYTHIA_VOCAB_REV);
    expect(vocab.tokenizer).toBe(PYTHIA_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${PYTHIA_GGUF_REPO}/resolve/${PYTHIA_GGUF_REV}/${PYTHIA_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${PYTHIA_ORIGINAL_REPO}/resolve/${PYTHIA_VOCAB_REV}/${PYTHIA_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(PYTHIA_GGUF_REPO);
    expect(LICENSES[PYTHIA_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[PYTHIA_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[PYTHIA_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[PYTHIA_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[PYTHIA_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[PYTHIA_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[PYTHIA_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[PYTHIA_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[PYTHIA_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[PYTHIA_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === PYTHIA_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(PYTHIA_NAME);

    const ggufGroup = allSources.find((item) => item.repo === PYTHIA_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${PYTHIA_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(PYTHIA_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("eleutherai");
    expect(pickerMeta.familyId).toBe("pythia");
    expect(pickerMeta.sizeBand).toBe("medium");
    expect(pickerMeta.deviceClass).toBe("android-8gb");
    expect(pickerMeta.asksBefore).toBe(true);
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

  it("verifies 1.6 GB byte estimates, int6 downshift below 4 GB, 4 GB RAM fit, and mobile WebGPU buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(PYTHIA_CONVERTED);
    expect(modelBytes(entry, false)).toBe(PYTHIA_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      PYTHIA_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(PYTHIA_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    expect(PYTHIA_CONVERTED + PAGE_MEMORY).toBe(1_900_000_000);
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("1,900 MB");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");
    expect(mobile4gb.bufferWarning).toContain("maxBufferSize");
    expect(mobile4gb.alternativeId).toBeDefined();

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
    expect(lowRam2gb.alternativeId).toBeDefined();
  });
});

describe("T2570: catalog model hf-qwen2.5-coder-1.5b-instruct (Alibaba Qwen2.5 Coder 1.5B Instruct) audit", () => {
  const entry = loadModelEntry(CODER_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === CODER_ID);
  const raw = loadRawCatalogModel(CODER_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(CODER_ID)).toEqual(entry);
    expect(entry.id).toBe(CODER_ID);
    expect(entry.name).toBe(CODER_NAME);
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(CODER_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(CODER_DOWNLOAD);
    expect(entry.converted).toBe(CODER_CONVERTED);
    expect(entry.original).toBe(CODER_ORIGINAL_REPO);
    expect(entry.thinks).toBeUndefined();
    expect(entry.family).toBe("qwen2.5");
    expect(entry.architecture).toBe("qwen2");
    expect(entry.params_b).toBe(1.5);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(CODER_DOWNLOAD);
    expect(raw.model.converted).toBe(CODER_CONVERTED);
    expect(raw.model.original).toBe(CODER_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("writes code");
    expect(entry.note).toContain("English");
    expect(entry.note).toContain(`${(CODER_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(CODER_CONVERTED / 1e9).toFixed(1)} GB`);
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

    expect(entry.hf.repo).toBe(CODER_GGUF_REPO);
    expect(entry.hf.revision).toBe(CODER_GGUF_REV);
    expect(entry.hf.weights).toBe(CODER_WEIGHTS);
    expect(entry.hf.repo).toMatch(OWNER_REPO_RE);
    expect(entry.hf.revision).toMatch(COMMIT_SHA_RE);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME_RE);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(CODER_ORIGINAL_REPO);
    expect(vocab.revision).toBe(CODER_VOCAB_REV);
    expect(vocab.tokenizer).toBe(CODER_TOKENIZER);
    expect(vocab.repo).toMatch(OWNER_REPO_RE);
    expect(vocab.revision).toMatch(COMMIT_SHA_RE);
    expect(vocab.tokenizer).toMatch(SAFE_FILENAME_RE);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${CODER_GGUF_REPO}/resolve/${CODER_GGUF_REV}/${CODER_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${CODER_ORIGINAL_REPO}/resolve/${CODER_VOCAB_REV}/${CODER_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(CODER_GGUF_REPO);
    expect(LICENSES[CODER_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[CODER_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[CODER_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[CODER_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[CODER_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[CODER_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[CODER_ORIGINAL_REPO]).toBeUndefined();
    expect(NOTICES[CODER_GGUF_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[CODER_ORIGINAL_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[CODER_GGUF_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === CODER_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(CODER_NAME);

    const ggufGroup = allSources.find((item) => item.repo === CODER_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${CODER_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(CODER_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("qwen2.5");
    expect(pickerMeta.sizeBand).toBe("medium");
    expect(pickerMeta.deviceClass).toBe("android-8gb");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures Qwen2.5 ChatML template, BOS/stop tokens, and coding prompt defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
    });
    expect(entry.template).toBe(
      "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("Write a Python function that reverses a string.");
    expect(entry.placeholder).toBe("Ask for code (e.g. Write a Python function that sorts a list.)");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWrite a Python function that reverses a string.<|im_end|>\n<|im_start|>assistant\n",
    );
    expect(filled(entry.template ?? "", "price $& / $$ test")).toContain("price $& / $$ test");
  });

  it("verifies 1.7 GB byte estimates, int6 downshift below 4 GB, 4 GB RAM fit, and mobile WebGPU buffer limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(CODER_CONVERTED);
    expect(modelBytes(entry, false)).toBe(CODER_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      CODER_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(CODER_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    expect(CODER_CONVERTED + PAGE_MEMORY).toBe(2_000_000_000);
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("2,000 MB");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");
    expect(mobile4gb.bufferWarning).toContain("maxBufferSize");
    expect(mobile4gb.alternativeId).toBeDefined();

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
    expect(lowRam2gb.alternativeId).toBeDefined();
  });
});
