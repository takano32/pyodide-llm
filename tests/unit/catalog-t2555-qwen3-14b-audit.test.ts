// T2555: Audit & regression tests for catalog models `hf-qwen3-14b-thinking`
// (Alibaba Qwen3 14B (thinking)) and `hf-qwen3-14b` (Alibaba Qwen3 14B (no thinking)) —
// split catalog consistency, MODELS/listed parity, pinned Q4_K_M GGUF & vocabulary HF URLs,
// Apache 2.0 license attribution, blocks-preserved quantization, thinking/no-thinking templates,
// and 16 GB desktop-only / Chrome & Firefox device compatibility.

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

const THINKING_ID = "hf-qwen3-14b-thinking";
const NO_THINKING_ID = "hf-qwen3-14b";
const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3-14B";
const EXPECTED_GGUF_REPO = "Qwen/Qwen3-14B-GGUF";
const EXPECTED_GGUF_REV = "530227a7d994db8eca5ab5ced2fb692b614357fd";
const EXPECTED_VOCAB_REV = "40c069824f4251a91eefaf281ebe4c544efd3e18";
const EXPECTED_WEIGHTS = "Qwen3-14B-Q4_K_M.gguf";
const EXPECTED_DOWNLOAD = 9_001_752_960;
const EXPECTED_LOADED = 10_869_609_516;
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

describe("T2555: catalog model hf-qwen3-14b-thinking (Alibaba Qwen3 14B (thinking)) audit", () => {
  const entry = loadModelEntry(THINKING_ID);
  const sibling = loadModelEntry(NO_THINKING_ID);
  const listedEntry = MODELS.find((m) => m.id === THINKING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === THINKING_ID);
  const recipe = CATALOG_RECIPES.recipes[THINKING_ID];
  const raw = loadRawCatalogModel(THINKING_ID);

  it("keeps metadata synchronized across catalog/models.json, split index/recipes, and MODELS", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    expect(listedEntry).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    if (!entry || !sibling || !listedEntry || !indexItem || !recipe) return;

    expect(entryOf(THINKING_ID)).toEqual(entry);
    expect(listedEntry).toEqual(entry);
    expect(entry.id).toBe(THINKING_ID);
    expect(entry.name).toBe("Alibaba Qwen3 14B (thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.converted).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(14.0);
    expect(entry.context_length).toBe(40960);
    expect(entry.shares).toEqual([THINKING_ID, NO_THINKING_ID]);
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

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("9.0");
    expect((EXPECTED_LOADED / 1e9).toFixed(1)).toBe("10.9");
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("4-bit weights");
    expect(entry.note).toContain("9.0 GB (GGUF)");
    expect(entry.note).toContain("10.9 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q4_K_M GGUF weights and tokenizer.json URLs shared with sibling", () => {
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
    expect(meta.makerId).toBe("alibaba");
    expect(meta.familyId).toBe("qwen3");
  });

  it("configures blocks-preserved Q4_K_M conversion, Qwen3 BOS/stop tokens, thinking budget, and template", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
    });
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.generation.thinking).toBeGreaterThan(0);
    expect(entry.generation.thinking).toBeLessThan(entry.context_length ?? 0);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe("user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    expect(sibling.template).toContain("<think>\n\n</think>");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`);
  });

  it("uses fixed 10.9 GB loaded footprint, explicit int8 dtype, 16 GB desktop tier, and WebGPU maxBufferSize", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(EXPECTED_LOADED).toBeGreaterThan(2 ** 32);

    // Explicit conversion.dtype ("int8") takes precedence regardless of device memory or ?bits=.
    expect(weightsFor(entry, null, 2)).toBe("int8");
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int8");

    // 10,869.6 MB + 300 MB PAGE_MEMORY = 11,169.6 MB (~11,170 MB) > 8 GiB, fits 16 GB+.
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBe(11_169_609_516);
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("11,170 MB");
    }
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");

    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    for (const memGb of [1, 2, 4]) {
      const lowRam = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(lowRam.level).toBe("exceeds");
    }

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();
  });
});

describe("T2555: catalog model hf-qwen3-14b (Alibaba Qwen3 14B (no thinking)) audit", () => {
  const entry = loadModelEntry(NO_THINKING_ID);
  const sibling = loadModelEntry(THINKING_ID);
  const listedEntry = MODELS.find((m) => m.id === NO_THINKING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === NO_THINKING_ID);
  const recipe = CATALOG_RECIPES.recipes[NO_THINKING_ID];
  const raw = loadRawCatalogModel(NO_THINKING_ID);

  it("keeps metadata synchronized across catalog/models.json, split index/recipes, and MODELS", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    expect(listedEntry).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    if (!entry || !sibling || !listedEntry || !indexItem || !recipe) return;

    expect(entryOf(NO_THINKING_ID)).toEqual(entry);
    expect(listedEntry).toEqual(entry);
    expect(entry.id).toBe(NO_THINKING_ID);
    expect(entry.name).toBe("Alibaba Qwen3 14B (no thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.converted).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(14.0);
    expect(entry.context_length).toBe(40960);
    expect(entry.shares).toEqual([THINKING_ID, NO_THINKING_ID]);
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
    expect(raw.model.loaded).toBe(recipe.loaded);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.thinks).toBeUndefined();
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);

    expect(entry.note).toContain("answers at once");
    expect(entry.note).toContain("4-bit weights");
    expect(entry.note).toContain("9.0 GB (GGUF)");
    expect(entry.note).toContain("10.9 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("shares identical pinned HF GGUF weights and tokenizer.json URLs with thinking sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.hf).toEqual(sibling.hf);
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
    if (!entry.hf || !entry.hf.vocabulary) return;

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
    expect(meta.makerId).toBe("alibaba");
    expect(meta.familyId).toBe("qwen3");
  });

  it("configures blocks-preserved Q4_K_M conversion, Qwen3 BOS/stop tokens, non-thinking defaults, and empty <think> template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
    });
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
    });
    expect(entry.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe(
      "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("uses fixed 10.9 GB loaded footprint, explicit int8 dtype, 16 GB desktop tier, and WebGPU maxBufferSize", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(asksBefore(entry)).toBe(true);
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(weightsFor(entry, null, 2)).toBe("int8");
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int8");

    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("11,170 MB");
    }
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();
  });
});
