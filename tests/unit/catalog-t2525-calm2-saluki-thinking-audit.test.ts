// T2525: Audit & regression tests for catalog models `hf-calm2-7b-chat`
// (CyberAgent calm2 7B chat) and `hf-underdog-saluki-27b-thinking`
// (Underdog Saluki 27B (thinking)) — split catalog consistency, pinned GGUF & vocabulary
// HF URLs, Apache 2.0 license attribution, tokenizer/template/quantization configs,
// and > 4 GiB desktop-only / Chrome & Firefox device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { qwen35 } from "../../src/models/formats.ts";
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
const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const SHA_PATTERN = /^[0-9a-f]{40}$/;
const SAFE_FILENAME = /^[A-Za-z0-9._-]+$/;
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

describe("T2525: catalog model hf-calm2-7b-chat (CyberAgent calm2 7B chat) audit", () => {
  const MODEL_ID = "hf-calm2-7b-chat";
  const EXPECTED_ORIGINAL_REPO = "cyberagent/calm2-7b-chat";
  const EXPECTED_GGUF_REPO = "TheBloke/calm2-7B-chat-GGUF";
  const EXPECTED_GGUF_REV = "381297d42dd175be349ad277fd3437aebc1d07c9";
  const EXPECTED_VOCAB_REV = "3e110c7624ff7a940badebfd5f9a91569f98cc56";
  const EXPECTED_WEIGHTS = "calm2-7b-chat.Q8_0.gguf";
  const EXPECTED_DOWNLOAD = 7_450_895_200;
  const EXPECTED_CONVERTED = 7_900_000_000;

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const raw = loadRawCatalogModel(MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, split index/recipes, and runtime entry", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    if (!entry || !indexItem || !recipe) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("CyberAgent calm2 7B chat");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.family).toBe("calm2");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(7.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toBeUndefined();
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(recipe.converted);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("7.5");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("7.9");
    expect(entry.note).toContain("7.5 GB (GGUF)");
    expect(entry.note).toContain("int8 7.9 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face GGUF weights and tokenizer.json URLs safely", () => {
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

  it("maintains consistent Apache License 2.0 attribution across repos and picker metadata", () => {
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
    expect(meta.makerId).toBe("cyberagent");
    expect(meta.familyId).toBe("calm2");
  });

  it("configures tokenizer.json, sampling defaults, and USER/ASSISTANT chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.8,
      topp: 1,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe("USER: {prompt}\nASSISTANT: ");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(`USER: ${entry.prompt}\nASSISTANT: `);
  });

  it("enforces download prompt, > 4 GiB Chrome & Firefox restriction, int6 fallback on 1–4 GB, and 8 GB+ desktop fit", () => {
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

    // 7,900 MB + 300 MB PAGE_MEMORY = 8,200 MB <= 8 GiB (8,589.9 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(8_200_000_000);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(entry.name);
      expect(memoryWarning(entry, lowGb)).toContain("8,200 MB");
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

    for (const memGb of [1, 2, 4]) {
      const lowRam = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(lowRam.level).toBe("exceeds");
    }

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();
  });
});

describe("T2525: catalog model hf-underdog-saluki-27b-thinking (Underdog Saluki 27B (thinking)) audit", () => {
  const MODEL_ID = "hf-underdog-saluki-27b-thinking";
  const SIBLING_ID = "hf-underdog-saluki-27b";
  const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.8-27B";
  const EXPECTED_GGUF_REPO = "ConwayResearch/Underdog-Saluki-27B-1.0";
  const EXPECTED_GGUF_REV = "1336c0b5d74dfe6ad7f793577092f5effd9f97c6";
  const EXPECTED_VOCAB_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0";
  const EXPECTED_WEIGHTS = "Underdog-Saluki-27B-1.0-IQ2-mix.gguf";
  const EXPECTED_DOWNLOAD = 7_898_369_152;
  const EXPECTED_LOADED = 7_956_712_492;

  const entry = loadModelEntry(MODEL_ID);
  const sibling = loadModelEntry(SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const raw = loadRawCatalogModel(MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, split index/recipes, and sibling sharing metadata", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    if (!entry || !sibling || !indexItem || !recipe) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Underdog Saluki 27B (thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.converted).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.family).toBe("underdog-saluki");
    expect(entry.architecture).toBe("gemma3");
    expect(entry.params_b).toBe(27.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_ID]);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.loaded).toBe(recipe.loaded);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("7.9");
    expect((EXPECTED_LOADED / 1e9).toFixed(1)).toBe("8.0");
    expect(entry.note).toContain("2.3-bit weights");
    expect(entry.note).toContain("7.9 GB (GGUF)");
    expect(entry.note).toContain("8.0 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face IQ2-mix GGUF and vocabulary tokenizer.json URLs shared with sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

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
    expect(sibling.hf).toEqual(entry.hf);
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

  it("maintains consistent Apache License 2.0 attribution across repos and picker metadata", () => {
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
    expect(meta.makerId).toBe("conway-research");
    expect(meta.familyId).toBe("underdog-saluki");
  });

  it("configures blocks-preserved IQ2-mix conversion, Qwen3.5 specials, thinking budget, and trimmed thinking template", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
      longest: 262144,
    });
    expect(entry.options).toEqual(qwen35);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      thinking: 3584,
    });
    expect(entry.generation.thinking).toBeGreaterThan(0);
    expect(entry.generation.thinking).toBeLessThan(entry.context_length ?? 0);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBe("user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n");
    expect(sibling.template).toContain("<think>\n\n</think>");
    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`);
  });

  it("uses fixed loaded footprint (8.0 GB), preserves explicit int8 dtype, enforces Chrome & Firefox, and fits 8 GB+ desktops", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // `loaded` is used directly regardless of OPFS persistence, and explicit conversion.dtype wins in weightsFor().
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(EXPECTED_LOADED).toBeGreaterThan(2 ** 32);

    expect(weightsFor(entry, null, 2)).toBe("int8");
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int8");

    // 7,956.7 MB + 300 MB PAGE_MEMORY = 8,256.7 MB (~8,257 MB) <= 8 GiB (8,589.9 MB).
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBe(8_256_712_492);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(entry.name);
      expect(memoryWarning(entry, lowGb)).toContain("8,257 MB");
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

    for (const memGb of [1, 2, 4]) {
      const lowRam = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(lowRam.level).toBe("exceeds");
    }

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();
  });
});
