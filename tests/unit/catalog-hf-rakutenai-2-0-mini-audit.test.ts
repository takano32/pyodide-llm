// T2458: Audit & regression tests for catalog model `hf-rakutenai-2.0-mini`
// (RakutenAI 2.0 mini) — split catalog consistency, Hugging Face safetensors
// fetch URLs, Apache License 2.0 attribution, byte estimates, base continuation
// template/tokenizer config, and device-fit / WebGPU buffer limits.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { CONTINUES_JAPANESE } from "../../src/models/formats.ts";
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
const MODEL_ID = "hf-rakutenai-2.0-mini";
const EXPECTED_DOWNLOAD = 3_069_389_424;
const EXPECTED_CONVERTED = 1_700_000_000;
const EXPECTED_REPO = "Rakuten/RakutenAI-2.0-mini";
const EXPECTED_REV = "3740b0473010eb05d59143858408358bead777ba";
const EXPECTED_WEIGHTS = "model.safetensors";
const EXPECTED_CONFIG = "config.json";
const EXPECTED_TOKENIZER = "tokenizer.model";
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

describe("T2458: catalog model hf-rakutenai-2.0-mini (RakutenAI 2.0 mini) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("RakutenAI 2.0 mini");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(EXPECTED_REPO);
    expect(entry.family).toBe("rakutenai");
    expect(entry.architecture).toBe("mistral");
    expect(entry.params_b).toBe(1.5);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("int8");
  });

  it("pins valid Hugging Face safetensors, config, and SentencePiece tokenizer fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    const ownerRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const commitSha = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toBe(EXPECTED_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_REV);
    expect(entry.hf.weights).toBe(EXPECTED_WEIGHTS);
    expect(entry.hf.config).toBe(EXPECTED_CONFIG);
    expect(entry.hf.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.safetensors$/);
    expect(entry.hf.config).toMatch(safeFilename);
    expect(entry.hf.tokenizer).toMatch(safeFilename);

    for (const file of [EXPECTED_WEIGHTS, EXPECTED_CONFIG, EXPECTED_TOKENIZER]) {
      const resolveUrl = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${file}`,
      );
      expect(resolveUrl.protocol).toBe("https:");
      expect(resolveUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/${file}`);
    }
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_REPO);
    expect(LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const allSources = sources();
    const repoGroup = allSources.find((item) => item.repo === EXPECTED_REPO);
    expect(repoGroup).toBeDefined();
    expect(repoGroup?.license).toBe(EXPECTED_LICENSE);
    expect(repoGroup?.names).toContain("RakutenAI 2.0 mini");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("rakuten");
    expect(pickerMeta.familyId).toBe("rakutenai");
  });

  it("configures BOS/stop tokens, base continuation template, and Japanese sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 1,
      stop_tokens: [1, 2],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.template).toBe("{prompt}");
    expect(entry.prompt).toBe(CONTINUES_JAPANESE.prompt);
    expect(entry.placeholder).toBe(CONTINUES_JAPANESE.placeholder);

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe("これからの流行りは");
  });

  it("verifies download confirmation, int6 downshift on 2 GB RAM, and WebGPU maxBufferSize limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED * SIX_OF_EIGHT, 0);

    // 3.1 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 4/8 GB, auto-downshifts to int6 at 2 GB & 1 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    // 1,700 MB + 300 MB = 2,000 MB fits in 4 GB (2 GiB half budget), 8 GB, unknown, but not 2 GB (1 GiB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 2, true)).toBe(false);
    expect(memoryWarning(entry, 2)).toContain(entry.name);
    expect(memoryWarning(entry, 2)).toContain("2,000 MB");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 1.7 GB int8 weights exceed iPhone Safari's 683 MiB WebGPU maxBufferSize ceiling.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("heavy");
    expect(iphoneSe.label).toBe("GPU buffer limit");
    expect(iphoneSe.reason).toContain("maxBufferSize");
    expect(iphoneSe.alternativeId).toBeDefined();
    expect(iphoneSe.alternativeName).toBeDefined();

    // 2,000 MB exceeds 85% of 2 GiB (1,825 MB), so 2 GB RAM reports "exceeds".
    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
  });
});
