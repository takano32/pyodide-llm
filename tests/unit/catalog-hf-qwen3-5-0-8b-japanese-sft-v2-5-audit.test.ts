// T2439: Audit & regression tests for catalog model `hf-qwen3.5-0.8b-japanese-sft-v2.5`
// (Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)) — split catalog consistency,
// pinned HF GGUF & vocabulary resolve URLs, Apache License 2.0 attribution, byte estimates,
// Qwen3.5 no-thinking template/special-token config, and mobile/desktop device compatibility.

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
const MODEL_ID = "hf-qwen3.5-0.8b-japanese-sft-v2.5";
const SIBLING_THINKING_ID = "hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking";
const EXPECTED_DOWNLOAD_BYTES = 811_842_912;
const EXPECTED_CONVERTED_BYTES = 850_000_000;
const EXPECTED_ORIGINAL_REPO = "Takenoko12345678/Qwen3.5-0.8B-Japanese-SFT-v2.5";
const EXPECTED_GGUF_REPO = "Takenoko12345678/Qwen3.5-0.8B-Japanese-SFT-v2.5-GGUF";
const EXPECTED_GGUF_REVISION = "101c43b482a00d8d7cb5f1fb0de9e7c1bf30e447";
const EXPECTED_VOCAB_REVISION = "b069f75cda9f72cb979be84a78411ee48f75ff50";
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

describe("T2439: catalog model hf-qwen3.5-0.8b-japanese-sft-v2.5 audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(0.8);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toEqual([SIBLING_THINKING_ID, MODEL_ID]);
    expect(loadModelEntry(SIBLING_THINKING_ID)).toBeDefined();

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB`);
    expect(entry.note).toContain(`${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "Qwen3.5-0.8B-Japanese-SFT-v2.5-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    // Both repos use owner/repo format and revisions are pinned 40-char lowercase SHA-1 hashes.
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
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/Qwen3.5-0.8B-Japanese-SFT-v2.5-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain(
      "Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking)",
    );

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(
      "Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (no thinking) (GGUF)",
    );

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("atemoya");
    expect(pickerMeta.familyId).toBe("qwen3.5");
  });

  it("configures Qwen3.5 special tokens, no-thinking template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options?.bos).toBe(248045);
    expect(entry.options?.stop_tokens).toEqual([248044, 248045, 248046]);
    expect(entry.options?.specials).toHaveLength(14);
    expect(entry.options?.specials).toEqual(
      expect.arrayContaining(["<|im_start|>", "<|im_end|>", "<think>", "</think>"]),
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 1,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 2,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // No-thinking template trims user prompt and closes an empty <think> block before assistant output.
    expect(entry.template).toBe(
      "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    if (!entry.template) return;
    const rendered = filled(entry.template, `  ${entry.prompt}\n`);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("enforces download confirmation, selects int6 on 2 GB devices, and flags mobile WebGPU buffer ceiling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download exceeds UNASKED_BYTES (500 MB), so page asks before starting fresh download.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Converted int8 footprint is 850 MB; int6 scales cleanly by SIX_OF_EIGHT (~661 MB).
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // 850 MB + 300 MB = 1,150 MB exceeds 1 GB and 2 GB half-RAM budgets -> auto-selects int6 and warns.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("1,150 MB");
      expect(memoryWarning(entry, memGb)).toContain(`${memGb} GB`);
    }

    // Fits 4 GB, 8 GB, and unknown memory devices without warnings.
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 850 MB exceeds iPhone Safari WebGPU maxBufferSize (683 MiB), fits 1 GiB desktop adapter.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(false);

    // Picker compatibility assessment: mobile WebGPU buffer limit vs desktop 8 GB.
    const mobile4Gb = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
