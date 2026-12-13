// T2594: Audit & baseline criteria tests for the default selected model (initial load)
// — verifies fetch speed/size budget, response quality & localization metadata, pinned
// Hugging Face URLs, license attribution, mobile RAM/WebGPU safety, and deterministic
// fallback when no `?model=` query parameter or saved preference is set.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_DEFAULT_ID,
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import {
  DEFAULT_MODEL,
  entryOf,
  MODELS,
  sourceOf,
  sources,
} from "../../src/models/listed.ts";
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
const OPENING_TS_PATH = path.resolve(ROOT, "src/page/opening.ts");

// Baseline review thresholds for the initial-load default model (T2594).
const EXPECTED_DEFAULT_ID = "hf-shisa-v2.1c-lfm2-350m";
const EXPECTED_NAME = "Shisa V2.1c LFM2 350M";
const EXPECTED_ORIGINAL_REPO = "shisa-ai/shisa-v2.1c-lfm2-350m";
const EXPECTED_GGUF_REPO = "mradermacher/shisa-v2.1c-lfm2-350m-GGUF";
const EXPECTED_GGUF_REV = "38445ae70be89a0d3d870707696a8f967eb08d5e";
const EXPECTED_VOCAB_REV = "a902123e67f297bfce7e1961104ebb4fee2ba538";
const EXPECTED_WEIGHTS = "shisa-v2.1c-lfm2-350m.Q8_0.gguf";
const EXPECTED_DOWNLOAD_BYTES = 379_216_512;
const EXPECTED_CONVERTED_BYTES = 399_000_000;
const EXPECTED_LICENSE = "LFM Open License v1.0";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function loadRawCatalog(): {
  defaultModel: string;
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (
    !isRecord(parsed) ||
    typeof parsed.defaultModel !== "string" ||
    !Array.isArray(parsed.models) ||
    !isRecord(parsed.licenses)
  ) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === parsed.defaultModel);
  if (!isRecord(found)) {
    throw new Error(`Default model ${parsed.defaultModel} not found in catalog/models.json`);
  }
  return { defaultModel: parsed.defaultModel, model: found, licenses: parsed.licenses };
}

describe("T2594: default selected model (initial load) audit & baseline criteria", () => {
  const raw = loadRawCatalog();
  const entry = loadModelEntry(CATALOG_DEFAULT_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === CATALOG_DEFAULT_ID);

  it("resolves a consistent default model across catalog/models.json, split artifacts, and runtime loaders", () => {
    expect(raw.defaultModel).toBe(EXPECTED_DEFAULT_ID);
    expect(CATALOG_INDEX.defaultModel).toBe(EXPECTED_DEFAULT_ID);
    expect(CATALOG_DEFAULT_ID).toBe(EXPECTED_DEFAULT_ID);
    expect(DEFAULT_MODEL.id).toBe(EXPECTED_DEFAULT_ID);
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(DEFAULT_MODEL).toEqual(entry);
    expect(entryOf(CATALOG_DEFAULT_ID)).toEqual(entry);
    expect(MODELS.some((m) => m.id === DEFAULT_MODEL.id)).toBe(true);

    expect(entry.name).toBe(EXPECTED_NAME);
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("shisa-v2.1c-lfm2");
    expect(entry.architecture).toBe("lfm2");
    expect(entry.params_b).toBe(0.35);
    expect(entry.context_length).toBe(32768);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
  });

  it("meets fast first-load fetch size budget and pins valid non-gated HTTPS Hugging Face URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Initial load must stay under UNASKED_BYTES (500 MB) so first-time visitors start without a confirmation gate.
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(EXPECTED_DOWNLOAD_BYTES).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // Pinned Hugging Face GGUF & vocabulary commit SHAs with safe filenames and valid HTTPS resolve URLs.
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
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
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("maintains response quality metadata, bilingual instruct capability, and license attribution", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Bilingual JP/EN instruction-following defaults with GGUF-embedded chat template and calibrated sampling.
    expect(entry.japanese).toBe(true);
    expect(entry.note).toContain("answers instructions");
    expect(entry.note).toContain("日本語 / English");
    expect(entry.note).toContain("379 MB (GGUF)");
    expect(entry.note).toContain("int8 399 MB");
    expect(entry.note).not.toContain("desktop only");

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.3,
      topp: 1,
      repetition_penalty: 1.05,
    });
    expect(entry.prompt.length).toBeGreaterThan(0);
    expect(entry.placeholder.length).toBeGreaterThan(0);
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);

    // Non-empty license attribution synchronized across licenses.ts, recipes, models.json, sources(), and picker metadata.
    const allSources = sources();
    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const grouped = allSources.find((item) => item.repo === repo);
      expect(grouped).toBeDefined();
      expect(grouped?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel = repo === EXPECTED_GGUF_REPO ? `${EXPECTED_NAME} (GGUF)` : EXPECTED_NAME;
      expect(grouped?.names).toContain(expectedLabel);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("shisa-ai");
    expect(pickerMeta.familyId).toBe("shisa-v2.1c-lfm2");
    expect(pickerMeta.sizeBand).toBe("small");
    expect(pickerMeta.deviceClass).toBe("iphone-se");
  });

  it("satisfies mobile RAM and WebGPU maxBufferSize safety criteria across mobile and desktop profiles", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 399 MB + 300 MB PAGE_MEMORY = 699 MB fits 2 GB+ half-budgets and iPhone Safari's 683 MiB WebGPU buffer ceiling.
    const totalEstimated = EXPECTED_CONVERTED_BYTES + PAGE_MEMORY;
    expect(totalEstimated).toBe(699_000_000);
    expect(totalEstimated).toBeLessThan(1024 * 1024 * 1024);

    expect(fits(entry, 1, true)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("699 MB");
    expect(weightsFor(entry, null, 1)).toBe("int6");

    for (const memGb of [2, 4, 8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
    expect(iphoneSe.bufferWarning).toBeUndefined();

    const lowRam2gbWasm = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
    });
    expect(lowRam2gbWasm.level).toBe("comfortable");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const unknownMemory = assessCompatibility(entry, {
      hasWebGpu: false,
    });
    expect(unknownMemory.level).toBe("comfortable");
  });

  it("provides deterministic fallback to DEFAULT_MODEL when no ?model= query or saved preference is present", () => {
    // Unknown or absent query IDs never resolve to a stray catalog entry.
    expect(entryOf(null)).toBeUndefined();
    expect(entryOf(undefined)).toBeUndefined();
    expect(entryOf("")).toBeUndefined();
    expect(entryOf("nonexistent-model-id")).toBeUndefined();

    // Mirrors src/page/opening.ts precedence: fromUrl ?? entryOf(requested) ?? recalled ?? DEFAULT_MODEL.
    const resolveInitialModel = (
      fromUrl: typeof DEFAULT_MODEL | undefined,
      requestedId: string | null | undefined,
      recalled: typeof DEFAULT_MODEL | undefined,
    ) => fromUrl ?? entryOf(requestedId) ?? recalled ?? DEFAULT_MODEL;

    expect(resolveInitialModel(undefined, null, undefined)).toBe(DEFAULT_MODEL);
    expect(resolveInitialModel(undefined, "", undefined)).toBe(DEFAULT_MODEL);
    expect(resolveInitialModel(undefined, "unknown-id", undefined)).toBe(DEFAULT_MODEL);
    expect(resolveInitialModel(undefined, null, undefined).id).toBe(EXPECTED_DEFAULT_ID);

    // Explicit query parameter overrides the default deterministically.
    const firstNonDefault = MODELS.find((m) => m.id !== DEFAULT_MODEL.id);
    expect(firstNonDefault).toBeDefined();
    if (firstNonDefault) {
      expect(resolveInitialModel(undefined, firstNonDefault.id, undefined)).toBe(firstNonDefault);
      expect(resolveInitialModel(undefined, null, firstNonDefault)).toBe(firstNonDefault);
    }

    // Verify src/page/opening.ts retains the documented fallback chain ending in DEFAULT_MODEL.
    const openingSource = fs.readFileSync(OPENING_TS_PATH, "utf8");
    expect(openingSource).toContain("opensWith(fromUrl ?? entryOf(requested) ?? recalled ?? DEFAULT_MODEL)");
  });
});
