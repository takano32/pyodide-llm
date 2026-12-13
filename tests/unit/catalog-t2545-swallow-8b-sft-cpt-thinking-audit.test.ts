// T2545: Audit & regression tests for catalog models `hf-qwen3-swallow-8b-sft`
// (Science Tokyo Qwen3 Swallow 8B SFT (no thinking)) and `hf-qwen3-swallow-8b-cpt-thinking`
// (Science Tokyo Qwen3 Swallow 8B CPT (thinking)) — split catalog consistency, pinned GGUF &
// vocabulary HF URLs, Apache 2.0 license attribution, tokenizer/template/thinking/cache-sharing
// configs, and 16 GB desktop-only / Chrome & Firefox device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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

describe("T2545: catalog model hf-qwen3-swallow-8b-sft (Science Tokyo Qwen3 Swallow 8B SFT (no thinking)) audit", () => {
  const MODEL_ID = "hf-qwen3-swallow-8b-sft";
  const SIBLING_ID = "hf-qwen3-swallow-8b-sft-thinking";
  const EXPECTED_ORIGINAL_REPO = "tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2";
  const EXPECTED_GGUF_REPO = "mmnga-o/Qwen3-Swallow-8B-SFT-v0.2-gguf";
  const EXPECTED_GGUF_REV = "70d77c73962e9e7571ee3c4f25324f270fcdbe53";
  const EXPECTED_VOCAB_REV = "496cd5558fef4af1d426e96327d7a74681063280";
  const EXPECTED_WEIGHTS = "Qwen3-Swallow-8B-SFT-v0.2-Q8_0.gguf";
  const EXPECTED_DOWNLOAD = 8_709_519_968;
  const EXPECTED_CONVERTED = 9_200_000_000;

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
    expect(entry.name).toBe("Science Tokyo Qwen3 Swallow 8B SFT (no thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(40960);
    expect(entry.shares).toEqual([SIBLING_ID, MODEL_ID]);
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

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("8.7");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("9.2");
    expect(entry.note).toContain("8.7 GB (GGUF)");
    expect(entry.note).toContain("int8 9.2 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face GGUF weights and tokenizer.json URLs shared with sibling", () => {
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
    expect(meta.makerId).toBe("science-tokyo");
    expect(meta.familyId).toBe("qwen3");
  });

  it("configures Qwen3 BOS/stop tokens, sampling defaults, and no-thinking ChatML template", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
    });
    expect(entry.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe(
      "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    expect(sibling.template).toBe("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("enforces download prompt, 16 GB tier (warns at 1–8 GB), Chrome & Firefox, and WebGPU maxBufferSize", () => {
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

    // 9,200 MB + 300 MB PAGE_MEMORY = 9,500 MB > 8 GiB (8,589.9 MB): warns on 1/2/4/8 GB, fits 16 GB+.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(9_500_000_000);
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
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

describe("T2545: catalog model hf-qwen3-swallow-8b-cpt-thinking (Science Tokyo Qwen3 Swallow 8B CPT (thinking)) audit", () => {
  const MODEL_ID = "hf-qwen3-swallow-8b-cpt-thinking";
  const SIBLING_ID = "hf-qwen3-swallow-8b-cpt";
  const EXPECTED_ORIGINAL_REPO = "tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2";
  const EXPECTED_GGUF_REPO = "tatsuyaaaaaaa/Qwen3-Swallow-8B-CPT-v0.2-gguf";
  const EXPECTED_GGUF_REV = "b7783aa6ea2fd09d5f8994634475c918e10d1bd9";
  const EXPECTED_VOCAB_REV = "95c7dae19b632152dcf058df2f7b1a69fc79e36f";
  const EXPECTED_WEIGHTS = "Qwen3-Swallow-8B-CPT-v0.2_Q8_0.gguf";
  const EXPECTED_DOWNLOAD = 8_709_519_616;
  const EXPECTED_CONVERTED = 9_200_000_000;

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
    expect(entry.name).toBe("Science Tokyo Qwen3 Swallow 8B CPT (thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(40960);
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
    expect(raw.model.converted).toBe(recipe.converted);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("8.7");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("9.2");
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("8.7 GB (GGUF)");
    expect(entry.note).toContain("int8 9.2 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face GGUF weights and tokenizer.json URLs shared with sibling", () => {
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
    expect(meta.makerId).toBe("science-tokyo");
    expect(meta.familyId).toBe("qwen3");
  });

  it("configures Qwen3 BOS/stop tokens, thinking budget, and ChatML thinking template", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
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
    expect(entry.template).toBe("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    expect(sibling.template).toContain("<think>\n\n</think>");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(`<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`);
  });

  it("enforces download prompt, 16 GB tier (warns at 1–8 GB), Chrome & Firefox, and WebGPU maxBufferSize", () => {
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

    // 9,200 MB + 300 MB PAGE_MEMORY = 9,500 MB > 8 GiB (8,589.9 MB): warns on 1/2/4/8 GB, fits 16 GB+.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(9_500_000_000);
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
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
