// T2438: Audit & regression tests for catalog model `hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking`
// (Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)) — split catalog consistency, pinned HF GGUF & tokenizer
// fetch URLs, Apache 2.0 license attribution, byte estimates, thinking template/tokenizer config, and compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSES } from "../../src/models/licenses.ts";
import { entryOf, sourceOf, sources } from "../../src/models/listed.ts";
import {
  asksBefore,
  exceedsMaxBuffer,
  fits,
  MOBILE_MAX_BUFFER_BYTES,
  memoryWarning,
  modelBytes,
  requiredMemoryGb,
} from "../../src/models/memory.ts";
import { assessCompatibility, deviceClassOf, normalizeModelMeta } from "../../src/models/picker-meta.ts";
import { THOUGHT_BUDGET, thinks } from "../../src/models/sampling.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking";
const PAIR_ID = "hf-qwen3.5-0.8b-japanese-sft-v2.5";
const WEIGHTS_REPO = "Takenoko12345678/Qwen3.5-0.8B-Japanese-SFT-v2.5-GGUF";
const VOCAB_REPO = "Takenoko12345678/Qwen3.5-0.8B-Japanese-SFT-v2.5";
const WEIGHTS_REV = "101c43b482a00d8d7cb5f1fb0de9e7c1bf30e447";
const VOCAB_REV = "b069f75cda9f72cb979be84a78411ee48f75ff50";
const EXPECTED_DOWNLOAD = 811_842_912;
const EXPECTED_CONVERTED = 850_000_000;
const SHA_RE = /^[0-9a-f]{40}$/;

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

describe("T2438: catalog model hf-qwen3.5-0.8b-japanese-sft-v2.5-thinking audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(thinks(entry)).toBe(true);
    expect(entry.note.startsWith("thinks")).toBe(true);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe(deviceClassOf(EXPECTED_DOWNLOAD));

    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(0.8);
    expect(entry.context_length).toBe(131072);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(VOCAB_REPO);
    expect(entry.shares).toEqual([MODEL_ID, PAIR_ID]);

    // Source catalog/models.json stays in sync with generated index & entry.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD / 1e6)} MB`);
    expect(entry.note).toContain(`${Math.round(EXPECTED_CONVERTED / 1e6)} MB`);
    expect(entry.note).toContain("GGUF");
  });

  it("resolves pinned Hugging Face GGUF weights and vocabulary tokenizer HTTPS URLs cleanly", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(WEIGHTS_REPO);
    expect(entry.hf.revision).toBe(WEIGHTS_REV);
    expect(entry.hf.revision).toMatch(SHA_RE);
    expect(entry.hf.weights).toBe("Qwen3.5-0.8B-Japanese-SFT-v2.5-Q8_0.gguf");
    expect(sourceOf(entry)).toBe(WEIGHTS_REPO);

    const safeRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf.repo).toMatch(safeRepo);
    expect(entry.hf.weights).toMatch(safeFilename);

    const weightsUrl = new URL(`https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`);
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(`/${WEIGHTS_REPO}/resolve/${WEIGHTS_REV}/Qwen3.5-0.8B-Japanese-SFT-v2.5-Q8_0.gguf`);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(VOCAB_REPO);
    expect(vocab.revision).toBe(VOCAB_REV);
    expect(vocab.revision).toMatch(SHA_RE);
    expect(vocab.tokenizer).toBe("tokenizer.json");
    expect(vocab.repo).toMatch(safeRepo);
    expect(vocab.tokenizer).toMatch(safeFilename);

    const tokUrl = new URL(`https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`);
    expect(tokUrl.protocol).toBe("https:");
    expect(tokUrl.pathname).toBe(`/${VOCAB_REPO}/resolve/${VOCAB_REV}/tokenizer.json`);
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const expectedLicense = "Apache License 2.0";
    for (const repo of [WEIGHTS_REPO, VOCAB_REPO]) {
      expect(LICENSES[repo]).toBe(expectedLicense);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(expectedLicense);
      expect(raw.licenses[repo]).toBe(expectedLicense);
    }

    const grouped = sources().find((item) => item.repo === VOCAB_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(expectedLicense);
    expect(grouped?.names).toContain("Atemoya Qwen3.5 0.8B Japanese SFT v2.5 (thinking)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(WEIGHTS_REPO);
    expect(pickerMeta.license).toBe(expectedLicense);
    expect(pickerMeta.familyId).toBe("qwen3.5");
  });

  it("configures thinking template, BOS/stop/special tokens, and THOUGHT_BUDGET sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.options.bos).toBe(248045);
    expect(entry.options.stop_tokens).toEqual([248044, 248045, 248046]);
    expect(entry.options.specials).toContain("<think>");
    expect(entry.options.specials).toContain("</think>");
    expect(entry.options.specials).toContain("<|im_start|>");
    expect(entry.options.specials).toContain("<|im_end|>");

    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      thinking: THOUGHT_BUDGET,
    });
    expect(entry.template).toBe("user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n");

    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`);
  });

  it("evaluates byte estimates, memory budgets, and device compatibility consistently", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBeGreaterThanOrEqual(EXPECTED_CONVERTED);
    expect(asksBefore(entry)).toBe(true);
    // 850 MB converted int8 exceeds the 256 MiB mobile single-buffer cap but fits within a 1 GiB desktop buffer limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(false);

    for (const memGb of [4, 8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(requiredMemoryGb(entry)).toBeLessThanOrEqual(4);

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
