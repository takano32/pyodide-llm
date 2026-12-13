// T2441: Audit & regression tests for catalog model `hf-sarashina2.2-0.5b-instruct`
// (SB Intuitions sarashina2.2 0.5B Instruct) — split catalog consistency, pinned GGUF &
// vocabulary URLs, MIT license attribution, int8/int6 byte estimates, SentencePiece
// specials + chat template formatting, and low-RAM/mobile WebGPU compatibility.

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
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-sarashina2.2-0.5b-instruct";
const EXPECTED_DOWNLOAD = 845_363_072;
const EXPECTED_CONVERTED = 892_000_000;
const EXPECTED_ORIGINAL_REPO = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1";
const EXPECTED_GGUF_REPO = "mmnga/sarashina2.2-0.5b-instruct-v0.1-gguf";
const EXPECTED_GGUF_REV = "5c71186a7a57b8c0325dec70ba2f295303effcd8";
const EXPECTED_VOCAB_REV = "e4b9aacc3f644893d0179847946ef6c58d868f29";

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

describe("T2441: catalog model hf-sarashina2.2-0.5b-instruct audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("SB Intuitions sarashina2.2 0.5B Instruct");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("sarashina");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.5);
    expect(entry.context_length).toBe(8192);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("845 MB (GGUF)");
    expect(entry.note).toContain("int8 892 MB");
  });

  it("defines pinned Hugging Face GGUF weights and SB Intuitions SentencePiece vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf.repo).toBe(EXPECTED_GGUF_REPO);
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_GGUF_REV);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.weights).toBe("sarashina2.2-0.5b-instruct-v0.1-Q8_0.gguf");
    expect(entry.hf.weights.endsWith(".gguf")).toBe(true);

    expect(entry.hf.vocabulary).toBeDefined();
    if (!entry.hf.vocabulary) return;
    expect(entry.hf.vocabulary.repo).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf.vocabulary.revision).toBe(EXPECTED_VOCAB_REV);
    expect(entry.hf.vocabulary.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.vocabulary.tokenizer).toBe("tokenizer.model");

    const ggufUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/sarashina2.2-0.5b-instruct-v0.1-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.model`,
    );
  });

  it("maintains consistent MIT License attribution across both original and GGUF repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe("MIT License");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("MIT License");
      expect(raw.licenses[repo]).toBe("MIT License");
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(originalGroup?.license).toBe("MIT License");
    expect(originalGroup?.names).toContain("SB Intuitions sarashina2.2 0.5B Instruct");
    expect(ggufGroup?.license).toBe("MIT License");
    expect(ggufGroup?.names).toContain("SB Intuitions sarashina2.2 0.5B Instruct (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe("MIT License");
    expect(pickerMeta.makerId).toBe("sb-intuitions");
    expect(pickerMeta.familyId).toBe("sarashina");
  });

  it("configures special tokens, stop tokens, sampling defaults, and Sarashina chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 9,
      specials: ["<|assistant|>", "<|user|>", "</s>"],
      stop_tokens: [1, 2, 7, 8, 9],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Chat template tokens align with registered special tokens and preserve literal $ patterns.
    expect(entry.template).toBe("{prompt}</s><|assistant|>");
    if (!entry.template) return;
    expect(entry.options?.specials).toContain("</s>");
    expect(entry.options?.specials).toContain("<|assistant|>");
    expect(filled(entry.template, entry.prompt)).toBe(
      "これからの流行りを3つ挙げてください。</s><|assistant|>",
    );
    expect(filled(entry.template, "price is $& and $$100")).toBe(
      "price is $& and $$100</s><|assistant|>",
    );
  });

  it("computes int8/int6 byte estimates, auto-int6 low-RAM selection, and device compatibility", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 845 MB GGUF download exceeds UNASKED_BYTES (500 MB) -> asks before starting.
    expect(asksBefore(entry)).toBe(true);

    // 892 MB + 300 MB PAGE_MEMORY ≈ 1.19 GB: triggers automatic int6 on 1 GB & 2 GB devices.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("SB Intuitions sarashina2.2 0.5B Instruct");
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 892 MB int8 footprint exceeds iPhone Safari's 683 MiB WebGPU maxBufferSize ceiling.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);

    expect(assessCompatibility(entry, { deviceMemory: 1, hasWebGpu: false }).level).toBe("exceeds");
    expect(assessCompatibility(entry, { deviceMemory: 2, hasWebGpu: false }).level).toBe("heavy");

    const iphoneWebGpu = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneWebGpu.level).toBe("heavy");
    expect(iphoneWebGpu.bufferWarning).toContain("maxBufferSize");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
