// T2421: Audit & regression tests for catalog model `hf-japanese-gpt2-medium`
// (rinna japanese-gpt2 medium) — split catalog consistency, pinned Hugging Face URLs,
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
const EXPECTED_DOWNLOAD = 1_369_713_080;
const EXPECTED_CONVERTED = 379_000_000;
const EXPECTED_REPO = "rinna/japanese-gpt2-medium";
const EXPECTED_REVISION = "8ce2399c33e99013a593ea9389378fd86662b9c7";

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

describe("T2421: catalog model hf-japanese-gpt2-medium (rinna japanese-gpt2 medium) audit", () => {
  const entry = loadModelEntry("hf-japanese-gpt2-medium");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-japanese-gpt2-medium");
  const raw = loadRawCatalogModel("hf-japanese-gpt2-medium");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-japanese-gpt2-medium")).toEqual(entry);
    expect(entry.id).toBe("hf-japanese-gpt2-medium");
    expect(entry.name).toBe("rinna japanese-gpt2 medium");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("rinna-japanese-gpt2");
    expect(entry.architecture).toBe("gpt2");
    expect(entry.params_b).toBe(0.336);
    expect(entry.context_length).toBe(1024);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.4 GB");
    expect(entry.note).toContain("int8 379 MB");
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
    expect(grouped?.names).toContain("rinna japanese-gpt2 medium");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe("MIT License");
    expect(pickerMeta.familyId).toBe("rinna-japanese-gpt2");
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
  });

  it("computes int8/int6 byte estimates, download confirmation gate, and device compatibility", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Converted int8 size is 379 MB; int6 scales by SIX_OF_EIGHT.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 1.37 GB safetensors download exceeds UNASKED_BYTES (500 MB) -> asks before starting.
    expect(asksBefore(entry)).toBe(true);

    // Dynamic quantization: 1 GB device triggers automatic int6; 2 GB+ leaves default; explicit ?bits= honored.
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBeUndefined();
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 1)).toBe("int8");

    // Memory fit boundaries: 379 MB + 300 MB PAGE_MEMORY = 679 MB (> 512 MiB for 1 GB, <= 1 GiB for 2 GB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);
    expect(fits(entry, 1)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("rinna japanese-gpt2 medium");
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const lowRam1Gb = assessCompatibility(entry, { deviceMemory: 1, hasWebGpu: false });
    expect(lowRam1Gb.level).toBe("heavy");

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("comfortable");
  });
});
