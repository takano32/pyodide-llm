// T2411: Audit & regression tests for catalog model `llm-jp-3-150m-f16`
// (llm-jp-3 150M (original)) — split catalog consistency, pinned Hugging Face URLs,
// Apache 2.0 license attribution, float16 loaded-byte estimates, tokenizer/template
// config, and device/WebGPU compatibility boundaries.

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
const EXPECTED_DOWNLOAD = 304_649_360;
const EXPECTED_LOADED = 915_483_732;
const EXPECTED_REPO = "llm-jp/llm-jp-3-150m";
const EXPECTED_REVISION = "b112feef602fff752e4dac4c30af6a2c2fa41c7a";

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

describe("T2411: catalog model llm-jp-3-150m-f16 (llm-jp-3 150M (original)) audit", () => {
  const entry = loadModelEntry("llm-jp-3-150m-f16");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "llm-jp-3-150m-f16");
  const raw = loadRawCatalogModel("llm-jp-3-150m-f16");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("llm-jp-3-150m-f16")).toEqual(entry);
    expect(entry.id).toBe("llm-jp-3-150m-f16");
    expect(entry.name).toBe("llm-jp-3 150M (original)");
    expect(entry.group).toBe("original");
    expect(entry.japanese).toBe(true);

    expect(indexItem.group).toBe("original");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.15);
    expect(entry.context_length).toBe(4096);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("original");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD / 1e6)} MB`);
    expect(entry.note).toContain("float16");
  });

  it("defines pinned Hugging Face safetensors URLs with valid SHA revision and filenames", () => {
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
    expect(entry.hf.tokenizer).toBe("tokenizer.json");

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

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_REPO]).toBe("Apache License 2.0");
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe("Apache License 2.0");
    expect(raw.licenses[EXPECTED_REPO]).toBe("Apache License 2.0");
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === EXPECTED_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe("Apache License 2.0");
    expect(grouped?.names).toContain("llm-jp-3 150M (original)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe("Apache License 2.0");
    expect(pickerMeta.familyId).toBe("llm-jp-3");
  });

  it("configures float16 conversion, stop tokens, sampling defaults, and base-model prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({ dtype: "float16" });
    expect(entry.options).toEqual({ stop_tokens: [1, 2, 7] });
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

  it("accounts for widened float16 loaded footprint across low-RAM, 4 GB, and mobile WebGPU limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // float16 original reports explicit widened loaded footprint (~915 MB ≈ 3x 305 MB download).
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(EXPECTED_LOADED).toBeGreaterThan(EXPECTED_DOWNLOAD * 2.5);
    expect(asksBefore(entry)).toBe(false);

    // Explicit conversion.dtype ("float16") takes precedence over ?bits= overrides.
    expect(weightsFor(entry, null, 4)).toBe("float16");
    expect(weightsFor(entry, "6", 4)).toBe("float16");
    expect(weightsFor(entry, "8", 2)).toBe("float16");

    // Low-RAM boundaries: 915 MB + 300 MB PAGE_MEMORY ≈ 1.22 GB exceeds 1 GB and 2 GB half-budgets,
    // fits within 4 GB (2 GiB half-budget), 8 GB, and unknown-memory devices.
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);

    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("llm-jp-3 150M (original)");
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // Loaded footprint (915 MB) exceeds iPhone Safari's 683 MiB WebGPU maxBufferSize ceiling.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);

    const lowRam1Gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: false,
    });
    expect(lowRam1Gb.level).toBe("exceeds");

    const lowRam2Gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
    });
    expect(lowRam2Gb.level).toBe("heavy");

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
