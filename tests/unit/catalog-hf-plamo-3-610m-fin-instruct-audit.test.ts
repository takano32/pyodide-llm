// T2443: Audit & regression tests for catalog model `hf-plamo-3-610m-fin-instruct`
// (PFN PLaMo 3 610M Fin Instruct) — split catalog consistency, Hugging Face
// safetensors/config/tokenizer.jsonl fetch URLs, PLaMo Community License +
// mandatory "Built with PLaMo" notice & license text URL attribution, byte
// estimates, thinking generation config, and mobile/desktop device-fit judgment.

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
const MODEL_ID = "hf-plamo-3-610m-fin-instruct";
const EXPECTED_DOWNLOAD = 1_780_709_128;
const EXPECTED_CONVERTED = 1_000_000_000;
const EXPECTED_REPO = "pfnet/plamo-3-610m-fin-instruct";
const EXPECTED_REV = "a000b59209f1688322c0804009dc9f3fd67e62c1";
const EXPECTED_WEIGHTS = "model.safetensors";
const EXPECTED_CONFIG = "config.json";
const EXPECTED_TOKENIZER = "tokenizer.jsonl";
const EXPECTED_LICENSE = "PLaMo Community License";
const EXPECTED_NOTICE = "Built with PLaMo";
const EXPECTED_LICENSE_TEXT_URL = "https://plamo.preferredai.jp/info/plamo-community-license-en";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
  notices: Record<string, unknown>;
  licenseTexts: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (
    !isRecord(parsed) ||
    !Array.isArray(parsed.models) ||
    !isRecord(parsed.licenses) ||
    !isRecord(parsed.notices) ||
    !isRecord(parsed.licenseTexts)
  ) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return {
    model: found,
    licenses: parsed.licenses,
    notices: parsed.notices,
    licenseTexts: parsed.licenseTexts,
  };
}

describe("T2443: catalog model hf-plamo-3-610m-fin-instruct (PFN PLaMo 3 610M Fin Instruct) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("PFN PLaMo 3 610M Fin Instruct");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBeUndefined();
    expect(entry.thinks).toBe(true);
    expect(entry.family).toBe("plamo-3");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(0.61);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("1.8 GB");
    expect(entry.note).toContain("int8 1.0 GB");
    expect(entry.note).toContain(EXPECTED_NOTICE);
  });

  it("pins valid Hugging Face safetensors, config.json, and tokenizer.jsonl fetch URLs", () => {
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
    expect(entry.hf.vocabulary).toBeUndefined();

    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.safetensors$/);
    expect(entry.hf.config).toMatch(safeFilename);
    expect(entry.hf.tokenizer).toMatch(safeFilename);
    expect(entry.hf.tokenizer).toMatch(/\.jsonl$/);

    for (const filename of [EXPECTED_WEIGHTS, EXPECTED_CONFIG, EXPECTED_TOKENIZER]) {
      const url = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${filename}`,
      );
      expect(url.protocol).toBe("https:");
      expect(url.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/${filename}`);
    }
  });

  it("maintains PLaMo Community License, Built with PLaMo notice, and license text URL across all registries", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_REPO);
    expect(LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);

    expect(NOTICES[EXPECTED_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[EXPECTED_REPO]).toBe(EXPECTED_NOTICE);

    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBe(EXPECTED_LICENSE_TEXT_URL);
    expect(CATALOG_RECIPES.licenseTexts[EXPECTED_REPO]).toBe(EXPECTED_LICENSE_TEXT_URL);
    expect(raw.licenseTexts[EXPECTED_REPO]).toBe(EXPECTED_LICENSE_TEXT_URL);
    const licenseUrl = new URL(LICENSE_TEXTS[EXPECTED_REPO]);
    expect(licenseUrl.protocol).toBe("https:");

    const grouped = sources().find((item) => item.repo === EXPECTED_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(EXPECTED_LICENSE);
    expect(grouped?.notice).toBe(EXPECTED_NOTICE);
    expect(grouped?.names).toContain(entry.name);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("pfn");
    expect(pickerMeta.familyId).toBe("plamo-3");
  });

  it("configures PLaMo 3 jsonl tokenizer defaults, thinking budget, and prompt metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    // Chat template is read from the repository's tokenizer_config.json during conversion.
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies download confirmation, int6 downshift on <=2 GB RAM, and mobile GPU maxBufferSize limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED * SIX_OF_EIGHT, 0);

    // 1.78 GB download exceeds the 500 MB confirmation threshold.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 4/8 GB, auto-downshifts to int6 at <=2 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    // 1.0 GB + 300 MB = 1.3 GB fits in 4 GB (2 GiB half budget), 8 GB, unknown, but not 2 GB (1 GiB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 2, true)).toBe(false);
    expect(memoryWarning(entry, 2)).toContain(entry.name);
    expect(memoryWarning(entry, 2)).toContain("1,300 MB");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);

    // 1.0 GB int8 weights exceed iPhone Safari's 683 MiB WebGPU maxBufferSize, but fit desktop 2 GiB GPU buffer.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    const mobileWebGpu = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobileWebGpu.level).toBe("heavy");
    expect(mobileWebGpu.bufferWarning).toContain("maxBufferSize");
    expect(mobileWebGpu.alternativeId).toBeDefined();

    // 2 GB RAM: exceeds 1 GiB half-budget but below 2 GiB total ("heavy"); 1 GB RAM: exceeds total ("exceeds").
    const twoGbDevice = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
    });
    expect(twoGbDevice.level).toBe("heavy");

    const oneGbDevice = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: false,
    });
    expect(oneGbDevice.level).toBe("exceeds");

    const desktopWebGpu = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktopWebGpu.level).toBe("comfortable");
    expect(desktopWebGpu.bufferWarning).toBeUndefined();
  });
});
