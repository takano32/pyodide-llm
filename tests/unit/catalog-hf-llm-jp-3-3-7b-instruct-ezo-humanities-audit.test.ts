// T2500: Audit & regression tests for catalog model `hf-llm-jp-3-3.7b-instruct-ezo-humanities`
// (AXCXEPT llm-jp-3 3.7B instruct EZO Humanities) — split catalog consistency, pinned
// Hugging Face GGUF & vocabulary fetch URLs, Apache License 2.0 attribution, byte
// estimates, tokenizer/Alpaca-ja instruction template/generation config, and
// desktop-only Chrome/Firefox device-fit checks.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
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
const MODEL_ID = "hf-llm-jp-3-3.7b-instruct-ezo-humanities";
const EXPECTED_WEIGHTS_REPO = "ineair/llm-jp-3-3.7b-instruct-EZO-Humanities-gguf";
const EXPECTED_WEIGHTS_REV = "26cd20f98ba4217d5c9ca42b0e1b594371931f5c";
const EXPECTED_WEIGHTS_FILE = "llm-jp-3-3.7b-instruct-EZO-Humanities-Q8_0.gguf";
const EXPECTED_VOCAB_REPO = "AXCXEPT/llm-jp-3-3.7b-instruct-EZO-Humanities";
const EXPECTED_VOCAB_REV = "ade3da043ec830f0d4d54cfc0e9a91335dfe3f55";
const EXPECTED_DOWNLOAD_BYTES = 4_022_249_984;
const EXPECTED_CONVERTED_BYTES = 4_300_000_000;
const EXPECTED_LICENSE = "Apache License 2.0";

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

describe("T2500: catalog model hf-llm-jp-3-3.7b-instruct-ezo-humanities (AXCXEPT llm-jp-3 3.7B instruct EZO Humanities) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === MODEL_ID)).toBe(true);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("AXCXEPT llm-jp-3 3.7B instruct EZO Humanities");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_VOCAB_REPO);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(3.7);
    expect(entry.context_length).toBe(4096);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_VOCAB_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("4.0 GB");
    expect(entry.note).toContain("4.3 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("uses pinned Hugging Face GGUF & vocabulary repos/revisions and builds valid HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.translation).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf || !entry.hf.vocabulary) return;

    expect(entry.hf.repo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_WEIGHTS_REV);
    expect(entry.hf.weights).toBe(EXPECTED_WEIGHTS_FILE);
    expect(entry.hf.vocabulary).toEqual({
      repo: EXPECTED_VOCAB_REPO,
      revision: EXPECTED_VOCAB_REV,
      tokenizer: "tokenizer.json",
    });
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
    expect(entry.hf.vocabulary.revision).toMatch(shaPattern);

    expect(typeof entry.hf.weights).toBe("string");
    if (typeof entry.hf.weights === "string") {
      expect(entry.hf.weights).toMatch(safeFilename);
      const weightsUrl = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
      );
      expect(weightsUrl.protocol).toBe("https:");
      expect(weightsUrl.hostname).toBe("huggingface.co");
      expect(weightsUrl.pathname).toBe(
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/${EXPECTED_WEIGHTS_FILE}`,
      );
    }

    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);
    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across weights repo, base repo, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();

    expect(LICENSES[EXPECTED_WEIGHTS_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_LICENSES[EXPECTED_WEIGHTS_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_WEIGHTS_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_WEIGHTS_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_WEIGHTS_REPO]).toBeUndefined();
    expect(CATALOG_NOTICES[EXPECTED_WEIGHTS_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_WEIGHTS_REPO]).toBeUndefined();
    expect(CATALOG_LICENSE_TEXTS[EXPECTED_WEIGHTS_REPO]).toBeUndefined();

    expect(LICENSES[EXPECTED_VOCAB_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_LICENSES[EXPECTED_VOCAB_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_VOCAB_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_VOCAB_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_VOCAB_REPO]).toBeUndefined();
    expect(CATALOG_NOTICES[EXPECTED_VOCAB_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_VOCAB_REPO]).toBeUndefined();
    expect(CATALOG_LICENSE_TEXTS[EXPECTED_VOCAB_REPO]).toBeUndefined();

    const weightsGroup = allSources.find((item) => item.repo === EXPECTED_WEIGHTS_REPO);
    expect(weightsGroup).toBeDefined();
    expect(weightsGroup?.license).toBe(EXPECTED_LICENSE);
    expect(weightsGroup?.names).toContain(`${entry.name} (GGUF)`);

    const vocabGroup = allSources.find((item) => item.repo === EXPECTED_VOCAB_REPO);
    expect(vocabGroup).toBeDefined();
    expect(vocabGroup?.license).toBe(EXPECTED_LICENSE);
    expect(vocabGroup?.names).toContain(entry.name);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("llm-jp");
    expect(pickerMeta.familyId).toBe("llm-jp-3");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures tokenizer.json, stop tokens, Japanese instruction template, and EZO sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry || !entry.hf?.vocabulary) return;

    expect(entry.hf.vocabulary.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      stop_tokens: [1, 2, 7],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.95,
      repetition_penalty: 1.05,
    });
    expect(entry.template).toBe(
      "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。\n\n### 指示:\n{prompt}\n\n### 応答:\n",
    );
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain("### 指示:\nこれからの流行りを3つ挙げてください。");
    expect(rendered.endsWith("\n\n### 応答:\n")).toBe(true);
  });

  it("verifies desktop-only Chrome/Firefox classification, 8 GB memory tier, int6 downshift, and WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // 4.02 GB GGUF download exceeds UNASKED_BYTES (500 MB), so user confirmation is requested.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);
    expect(asksBefore(indexItem)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at <=4 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 4,300 MB + 300 MB PAGE_MEMORY = 4,600 MB exceeds 2 GiB (4 GB half-budget); 4.3 GB > 2^32 requires Chrome/Firefox.
    expect(EXPECTED_CONVERTED_BYTES).toBeGreaterThan(2 ** 32);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(4 * 1024 * 1024 * 1024);
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 4, true)).toBe(false);
    expect(memoryWarning(entry, 4)).toContain(entry.name);
    expect(memoryWarning(entry, 4)).toContain("4,600 MB");
    expect(fits(entry, 2, true)).toBe(false);

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 4.3 GB model exceeds 683 MiB, 2 GiB, and 4 GiB buffers, fitting 8 GiB WebGPU buffer.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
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
  });
});
