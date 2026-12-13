// T2451: Audit & regression tests for catalog model `hf-japanese-gpt-1b`
// (rinna japanese-gpt 1B) — split catalog consistency, pinned Hugging Face URLs,
// MIT license attribution, int8/int6 byte estimates, SentencePiece tokenizer & prompt
// config, and low-RAM/mobile WebGPU device compatibility.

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
const EXPECTED_ID = "hf-japanese-gpt-1b";
const EXPECTED_NAME = "rinna japanese-gpt 1B";
const EXPECTED_DOWNLOAD = 2_655_791_788;
const EXPECTED_CONVERTED = 1_500_000_000;
const EXPECTED_REPO = "rinna/japanese-gpt-1b";
const EXPECTED_REVISION = "33fc2e4b4e97e229d24a2973073a1361157ecef6";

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

describe("T2451: catalog model hf-japanese-gpt-1b (rinna japanese-gpt 1B) audit", () => {
  const entry = loadModelEntry(EXPECTED_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === EXPECTED_ID);
  const raw = loadRawCatalogModel(EXPECTED_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(EXPECTED_ID)).toEqual(entry);
    expect(entry.id).toBe(EXPECTED_ID);
    expect(entry.name).toBe(EXPECTED_NAME);
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("rinna-japanese-gpt");
    expect(entry.architecture).toBe("gpt2");
    expect(entry.params_b).toBe(1.0);
    expect(entry.context_length).toBe(2048);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("2.7 GB");
    expect(entry.note).toContain("int8 1.5 GB");
  });

  it("defines pinned Hugging Face safetensors & SentencePiece URLs with valid SHA revision", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf.repo).toBe(EXPECTED_REPO);
    expect(sourceOf(entry)).toBe(EXPECTED_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_REVISION);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.weights).toBe("model.safetensors");
    expect(entry.hf.config).toBe("config.json");
    expect(entry.hf.tokenizer).toBe("spiece.model");

    const safeFilename = /^[A-Za-z0-9._-]+$/;
    for (const file of [entry.hf.weights, entry.hf.config, entry.hf.tokenizer]) {
      expect(file).toBeDefined();
      if (!file) continue;
      expect(file).toMatch(safeFilename);
      const resolved = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${file}`,
      );
      expect(resolved.protocol).toBe("https:");
      expect(resolved.hostname).toBe("huggingface.co");
      expect(resolved.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REVISION}/${file}`);
    }
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_REPO]).toBe("MIT License");
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe("MIT License");
    expect(raw.licenses[EXPECTED_REPO]).toBe("MIT License");
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === EXPECTED_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe("MIT License");
    expect(grouped?.names).toContain(EXPECTED_NAME);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe("MIT License");
    expect(pickerMeta.makerId).toBe("rinna");
    expect(pickerMeta.familyId).toBe("rinna-japanese-gpt");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures SentencePiece tokenizer, default sampling, and base-model prompt handling", () => {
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
    expect(entry.prompt).toBe("これからの流行りは");
    expect(entry.placeholder).toContain("富士山");

    // Continuation base model: no chat template wrapper, and passthrough preserves prompt verbatim.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
    expect(filled("{prompt}", "価格 $& / $$ テスト")).toBe("価格 $& / $$ テスト");
  });

  it("computes int8/int6 byte estimates, download confirmation gate, and device compatibility", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Converted int8 size is 1.5 GB; int6 scales by SIX_OF_EIGHT.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 2.66 GB safetensors download exceeds UNASKED_BYTES (500 MB) -> asks before starting.
    expect(asksBefore(entry)).toBe(true);

    // Dynamic quantization: 1 GB & 2 GB trigger automatic int6; 4 GB / 8 GB leave default; explicit ?bits= honored.
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 1)).toBe("int8");

    // Memory fit boundaries: 1.5 GB + 300 MB PAGE_MEMORY = 1.8 GB (> 1 GiB for 2 GB, <= 2 GiB for 4 GB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(EXPECTED_NAME);
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);

    const lowRam1Gb = assessCompatibility(entry, { deviceMemory: 1, hasWebGpu: false });
    expect(lowRam1Gb.level).toBe("exceeds");
    expect(lowRam1Gb.alternativeId).toBeDefined();

    const lowRam2Gb = assessCompatibility(entry, { deviceMemory: 2, hasWebGpu: false });
    expect(lowRam2Gb.level).toBe("heavy");

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");
    expect(mobile4Gb.bufferWarning).toContain("maxBufferSize");
    expect(mobile4Gb.alternativeId).toBeDefined();

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
    expect(desktop8Gb.bufferWarning).toBeUndefined();
  });
});
