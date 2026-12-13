// T2456: Audit & regression tests for catalog model `hf-gpt-neox-japanese-1.4b`
// (Stockmark gpt-neox-japanese 1.4B) — split catalog consistency, Hugging Face
// safetensors/config/tokenizer fetch URLs, MIT license attribution, byte estimates,
// base-model prompt/tokenizer config, and device-fit / WebGPU buffer limits.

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
const MODEL_ID = "hf-gpt-neox-japanese-1.4b";
const EXPECTED_DOWNLOAD = 2_852_015_168;
const EXPECTED_CONVERTED = 1_600_000_000;
const EXPECTED_REPO = "stockmark/gpt-neox-japanese-1.4b";
const EXPECTED_REVISION = "c8f1288a46ac11cf4445dfd18147605d9b692261";
const EXPECTED_LICENSE = "MIT License";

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

describe("T2456: catalog model hf-gpt-neox-japanese-1.4b (Stockmark gpt-neox-japanese 1.4B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Stockmark gpt-neox-japanese 1.4B");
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
    expect(entry.family).toBe("stockmark-gpt-neox-japanese");
    expect(entry.architecture).toBe("gpt_neox");
    expect(entry.params_b).toBe(1.4);
    expect(entry.context_length).toBe(2048);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`int8 ${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
  });

  it("pins valid Hugging Face repository, commit revision, and safetensors/config/tokenizer URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-hosted model uses `hf` descriptor rather than site-hosted `checkpoint` / `url`.
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_REPO,
      revision: EXPECTED_REVISION,
      weights: "model.safetensors",
      config: "config.json",
      tokenizer: "tokenizer.json",
    });
    expect(sourceOf(entry)).toBe(EXPECTED_REPO);

    // Repository identifier adheres to owner/repo format and revision is a 40-char commit SHA.
    expect(entry.hf?.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf?.revision).toMatch(/^[0-9a-f]{40}$/);

    const repoUrl = new URL(`https://huggingface.co/${EXPECTED_REPO}`);
    expect(repoUrl.protocol).toBe("https:");
    expect(repoUrl.pathname).toBe(`/${EXPECTED_REPO}`);

    // All HF asset filenames contain no path traversal and resolve cleanly under HTTPS.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    const hfFiles = [entry.hf?.weights, entry.hf?.config, entry.hf?.tokenizer];
    for (const file of hfFiles) {
      expect(typeof file).toBe("string");
      if (typeof file !== "string") continue;
      expect(file).toMatch(safeFilename);
      const resolveUrl = new URL(
        `https://huggingface.co/${EXPECTED_REPO}/resolve/${EXPECTED_REVISION}/${file}`,
      );
      expect(resolveUrl.protocol).toBe("https:");
      expect(resolveUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REVISION}/${file}`);
    }
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === EXPECTED_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(EXPECTED_LICENSE);
    expect(grouped?.names).toContain("Stockmark gpt-neox-japanese 1.4B");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("stockmark");
    expect(pickerMeta.familyId).toBe("stockmark-gpt-neox-japanese");
  });

  it("configures GPT-NeoX base-model continuation prompt, options, and sampling defaults", () => {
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

    // Continuation base model: no chat template wrapper, and passthrough template preserves prompt verbatim.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("enforces download confirmation, int6 auto-fallback on 2 GB devices, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download (~2.85 GB) exceeds 500 MB unasked ceiling, so the page confirms before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Byte estimates: int8 (1.6 GB) vs explicit int6 quantization.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      2,
    );

    // On 2 GB devices (1024 MiB half budget < 1.6 GB + 300 MB = 1.9 GB), weightsFor selects int6 automatically.
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // Memory fit boundaries: 1.9 GB exceeds 1 GB and 2 GB half budgets, fits 4 GB (2048 MiB) and above.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Stockmark gpt-neox-japanese 1.4B");
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 1.6 GB exceeds iPhone Safari 683 MiB and 1 GiB maxBufferSize, fits 2 GiB desktop WebGPU limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    // Picker compatibility assessment: desktop 8 GB with 2 GiB WebGPU buffer is comfortable; 2 GB mobile is not.
    const desktop8gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const mobile2gb = assessCompatibility(entry, {
      deviceMemoryGb: 2,
      isMobile: true,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile2gb.level).not.toBe("comfortable");
  });
});
