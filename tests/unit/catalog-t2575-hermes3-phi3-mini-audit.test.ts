// T2575: Audit & regression tests for catalog models `hf-hermes-3-llama-3.2-3b`
// (Nous Research Hermes 3 Llama 3.2 3B) and `hf-phi-3-mini-4k-instruct`
// (Microsoft Phi-3 mini 4K Instruct) — split catalog consistency, MODELS/listed parity,
// pinned GGUF & safetensors HF URLs, Llama 3.2 Community License & MIT License attribution,
// English instruction defaults, and desktop-only (<= 4 GiB vs > 4 GiB Chrome & Firefox) compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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

describe("T2575: catalog model hf-hermes-3-llama-3.2-3b (Nous Research Hermes 3 Llama 3.2 3B) audit", () => {
  const MODEL_ID = "hf-hermes-3-llama-3.2-3b";
  const EXPECTED_ORIGINAL_REPO = "NousResearch/Hermes-3-Llama-3.2-3B";
  const EXPECTED_GGUF_REPO = "NousResearch/Hermes-3-Llama-3.2-3B-GGUF";
  const EXPECTED_GGUF_REV = "3cd927095d8cbab12c743f932aa63b6f7bbfa141";
  const EXPECTED_VOCAB_REV = "7f1a6bec8cdce6551014fd5bbeb4cd8c0f1fbeab";
  const EXPECTED_WEIGHTS = "Hermes-3-Llama-3.2-3B.Q8_0.gguf";
  const EXPECTED_DOWNLOAD = 3_421_895_488;
  const EXPECTED_CONVERTED = 3_600_000_000;
  const EXPECTED_LICENSE = "Llama 3.2 Community License";

  const entry = loadModelEntry(MODEL_ID);
  const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const raw = loadRawCatalogModel(MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, split index/recipes, and MODELS", () => {
    expect(entry).toBeDefined();
    expect(listedEntry).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    if (!entry || !listedEntry || !indexItem || !recipe) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(listedEntry).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Nous Research Hermes 3 Llama 3.2 3B");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.family).toBe("llama-3.2");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(3.0);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toBeUndefined();
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(recipe.converted);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("3.4");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("3.6");
    expect(entry.note).toContain("English");
    expect(entry.note).toContain("3.4 GB (GGUF)");
    expect(entry.note).toContain("int8 3.6 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).not.toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and tokenizer.json URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    if (!entry.hf || !entry.hf.vocabulary) return;

    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
    expect(entry.hf.repo).toMatch(REPO_PATTERN);
    expect(entry.hf.revision).toMatch(SHA_PATTERN);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf.vocabulary.repo).toMatch(REPO_PATTERN);
    expect(entry.hf.vocabulary.revision).toMatch(SHA_PATTERN);
    expect(entry.hf.vocabulary.tokenizer).toMatch(SAFE_FILENAME);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("maintains consistent Llama 3.2 Community License attribution across repos and picker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel = repo === EXPECTED_GGUF_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(meta.license).toBe(EXPECTED_LICENSE);
    expect(meta.makerId).toBe("meta");
    expect(meta.familyId).toBe("llama-3.2");
  });

  it("configures English instruction prompt, sampling defaults, and no custom template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("What will be popular next? Name three things.");
    expect(entry.placeholder).toContain("capital of Japan");
    expect(entry.template).toBeUndefined();
    expect(filled(entry.template ?? "{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("prompts before 3.4 GB download, stays <= 4 GiB (desktop only), and fits 8 GB+ desktops", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(EXPECTED_CONVERTED).toBeLessThanOrEqual(2 ** 32);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 3,600 MB + 300 MB PAGE_MEMORY = 3,900 MB > 2 GiB (4 GB half-budget); fits 8 GB+.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(3_900_000_000);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(entry.name);
      expect(memoryWarning(entry, lowGb)).toContain("3,900 MB");
    }

    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();
  });
});

describe("T2575: catalog model hf-phi-3-mini-4k-instruct (Microsoft Phi-3 mini 4K Instruct) audit", () => {
  const MODEL_ID = "hf-phi-3-mini-4k-instruct";
  const EXPECTED_REPO = "microsoft/Phi-3-mini-4k-instruct";
  const EXPECTED_REV = "f39ac1d28e925b323eae81227eaba4464caced4e";
  const EXPECTED_DOWNLOAD = 7_642_181_880;
  const EXPECTED_CONVERTED = 4_300_000_000;
  const EXPECTED_LICENSE = "MIT License";

  const entry = loadModelEntry(MODEL_ID);
  const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const raw = loadRawCatalogModel(MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, split index/recipes, and MODELS", () => {
    expect(entry).toBeDefined();
    expect(listedEntry).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    if (!entry || !listedEntry || !indexItem || !recipe) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(listedEntry).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Microsoft Phi-3 mini 4K Instruct");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBeUndefined();
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.family).toBe("phi-3");
    expect(entry.architecture).toBe("phi3");
    expect(entry.params_b).toBe(3.8);
    expect(entry.context_length).toBe(4096);
    expect(entry.shares).toBeUndefined();
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual([]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(recipe.converted);
    expect(raw.model.note).toBe(indexItem.note);

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("7.6");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("4.3");
    expect(entry.note).toContain("English");
    expect(entry.note).toContain("fetches 7.6 GB");
    expect(entry.note).toContain("int8 4.3 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face safetensors, config.json, and tokenizer.json URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_REPO,
      revision: EXPECTED_REV,
      weights: "model.safetensors",
      config: "config.json",
      tokenizer: "tokenizer.json",
    });
    if (!entry.hf) return;

    expect(sourceOf(entry)).toBe(EXPECTED_REPO);
    expect(entry.hf.repo).toMatch(REPO_PATTERN);
    expect(entry.hf.revision).toMatch(SHA_PATTERN);
    expect(entry.hf.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf.config).toMatch(SAFE_FILENAME);
    expect(entry.hf.tokenizer).toMatch(SAFE_FILENAME);

    for (const file of [entry.hf.weights, entry.hf.config, entry.hf.tokenizer]) {
      const url = new URL(`https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${file}`);
      expect(url.protocol).toBe("https:");
      expect(url.hostname).toBe("huggingface.co");
      expect(url.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/${file}`);
    }
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and picker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const credit = sources().find((s) => s.repo === EXPECTED_REPO);
    expect(credit?.license).toBe(EXPECTED_LICENSE);
    expect(credit?.names).toContain(entry.name);

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_REPO);
    expect(meta.license).toBe(EXPECTED_LICENSE);
    expect(meta.makerId).toBe("microsoft");
    expect(meta.familyId).toBe("phi-3");
  });

  it("configures greedy decoding (temperature 0), English instruction prompt, and no custom template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0,
    });
    expect(entry.prompt).toBe("What will be popular next? Name three things.");
    expect(entry.placeholder).toContain("capital of Japan");
    expect(entry.template).toBeUndefined();
    expect(filled(entry.template ?? "{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("prompts before 7.6 GB download, enforces > 4 GiB Chrome & Firefox restriction, and fits 8 GB+ desktops", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(EXPECTED_CONVERTED).toBeGreaterThan(2 ** 32);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 4,300 MB + 300 MB PAGE_MEMORY = 4,600 MB > 2 GiB (4 GB half-budget); fits 8 GB+.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(4_600_000_000);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(entry.name);
      expect(memoryWarning(entry, lowGb)).toContain("4,600 MB");
    }

    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();
  });
});
