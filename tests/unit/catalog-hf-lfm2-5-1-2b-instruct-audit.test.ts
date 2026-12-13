// T2448: Audit & regression tests for catalog model `hf-lfm2.5-1.2b-instruct` (Liquid AI LFM2.5 1.2B Instruct) —
// split catalog consistency, pinned HF GGUF & tokenizer fetch URLs, LFM Open License v1.0 attribution,
// byte estimates, ChatML template & special tokens, and mobile/desktop device compatibility.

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

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-lfm2.5-1.2b-instruct";
const WEIGHTS_REPO = "LiquidAI/LFM2.5-1.2B-Instruct-GGUF";
const VOCAB_REPO = "LiquidAI/LFM2.5-1.2B-Instruct";
const WEIGHTS_REV = "8ed288026e23958ad9dfa92d53ed773a8eee7125";
const VOCAB_REV = "0f604ada3f766f9f257460c4c9f0b5d6f69d431b";
const EXPECTED_DOWNLOAD = 1_246_253_888;
const EXPECTED_CONVERTED = 1_300_000_000;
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

describe("T2448: catalog model hf-lfm2.5-1.2b-instruct (Liquid AI LFM2.5 1.2B Instruct) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Liquid AI LFM2.5 1.2B Instruct");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe(deviceClassOf(EXPECTED_DOWNLOAD));

    expect(entry.family).toBe("lfm2.5");
    expect(entry.architecture).toBe("lfm2");
    expect(entry.params_b).toBe(1.2);
    expect(entry.context_length).toBe(32768);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(VOCAB_REPO);

    // Source catalog/models.json stays in sync with generated index & entry.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.2 GB");
    expect(entry.note).toContain("1.3 GB");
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
    expect(entry.hf.weights).toBe("LFM2.5-1.2B-Instruct-Q8_0.gguf");
    expect(sourceOf(entry)).toBe(WEIGHTS_REPO);

    const safeRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf.repo).toMatch(safeRepo);
    expect(entry.hf.weights).toMatch(safeFilename);

    const weightsUrl = new URL(`https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`);
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(`/${WEIGHTS_REPO}/resolve/${WEIGHTS_REV}/LFM2.5-1.2B-Instruct-Q8_0.gguf`);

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

  it("maintains consistent LFM Open License v1.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const expectedLicense = "LFM Open License v1.0";
    for (const repo of [WEIGHTS_REPO, VOCAB_REPO]) {
      expect(LICENSES[repo]).toBe(expectedLicense);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(expectedLicense);
      expect(raw.licenses[repo]).toBe(expectedLicense);
    }

    const grouped = sources().find((item) => item.repo === VOCAB_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(expectedLicense);
    expect(grouped?.names).toContain("Liquid AI LFM2.5 1.2B Instruct");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(WEIGHTS_REPO);
    expect(pickerMeta.license).toBe(expectedLicense);
    expect(pickerMeta.familyId).toBe("lfm2.5");
  });

  it("configures special tokens, ChatML prompt template, and conservative sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.options).toEqual({
      specials: [
        "<|tool_call_start|>",
        "<|tool_call_end|>",
        "<|im_start|>",
        "<|im_end|>",
        "</think>",
        "<think>",
        "Mathias",
        "python",
      ],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.1,
      topp: 1,
      repetition_penalty: 1.05,
    });
    expect(entry.template).toBe("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(`<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`);
  });

  it("evaluates byte estimates, memory budgets, and device compatibility consistently", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBeGreaterThanOrEqual(EXPECTED_CONVERTED);
    expect(asksBefore(entry)).toBe(true);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    // 1.3 GB converted model fits comfortably on 8 GB+ devices and warns on constrained 2 GB devices.
    expect(fits(entry, 2, true)).toBe(false);
    expect(memoryWarning(entry, 2)).not.toBe("");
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
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
