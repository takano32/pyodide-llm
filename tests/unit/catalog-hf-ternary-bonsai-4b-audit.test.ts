// T2445: Audit & regression tests for catalog model `hf-ternary-bonsai-4b`
// (Prism ML Ternary Bonsai 4B) — split catalog consistency, pinned PQ2_0 GGUF & vocabulary HF URLs,
// Apache 2.0 license attribution, ternary quantization & Qwen3 no-think template config,
// and android-8gb / mobile device compatibility.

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
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-ternary-bonsai-4b";
const EXPECTED_DOWNLOAD_BYTES = 1_074_969_344;
const EXPECTED_CONVERTED_BYTES = 1_100_000_000;
const EXPECTED_ORIGINAL_REPO = "prism-ml/Ternary-Bonsai-4B-unpacked";
const EXPECTED_GGUF_REPO = "prism-ml/Ternary-Bonsai-4B-gguf";
const EXPECTED_GGUF_REVISION = "a3eb42bafe873f9686bc97486c43b72ef7d75ec8";
const EXPECTED_VOCAB_REVISION = "4485fae7a00129467b9329b738110d88b2942a1a";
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

describe("T2445: catalog model hf-ternary-bonsai-4b (Prism ML Ternary Bonsai 4B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Prism ML Ternary Bonsai 4B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf", "ternary"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(entry.weights).toBe("ternary");
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("ternary-bonsai");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(4);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.weights).toBe("ternary");
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("ternary");
    expect(entry.note).toContain("GGUF");
  });

  it("resolves pinned Hugging Face PQ2_0 GGUF weights and separate vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "Ternary-Bonsai-4B-PQ2_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/Ternary-Bonsai-4B-PQ2_0.gguf`,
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

  it("maintains consistent Apache License 2.0 attribution across both original and GGUF repos", () => {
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
    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Prism ML Ternary Bonsai 4B");
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Prism ML Ternary Bonsai 4B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("prism-ml");
    expect(pickerMeta.familyId).toBe("ternary-bonsai");
  });

  it("configures ternary weights, Qwen3 BOS/stop tokens, and empty-think ChatML template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.weights).toBe("ternary");
    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
      rope_scaling: {},
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 0.85,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBe(
      "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("prompts before 1.1 GB download, keeps ternary weights, and enforces 4 GB+ RAM & buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(asksBefore(entry)).toBe(true);
    // Already ternary-quantized: does not downgrade to int6 on low-RAM devices.
    expect(weightsFor(entry, null, 2)).toBe("ternary");
    expect(weightsFor(entry, null, 8)).toBe("ternary");

    // 1.1 GB + 300 MB PAGE_MEMORY = 1.4 GB: exceeds 1 GB / 2 GB half-budgets, fits 4 GB / 8 GB.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    for (const lowGb of [1, 2]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb).length).toBeGreaterThan(0);
    }

    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    const mobileConstrainedBuffer = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobileConstrainedBuffer.level).toBe("heavy");
    expect(mobileConstrainedBuffer.bufferWarning).toContain("maxBufferSize");

    const android8gbLargeBuffer = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(android8gbLargeBuffer.level).toBe("comfortable");
    expect(android8gbLargeBuffer.bufferWarning).toBeUndefined();
  });
});
