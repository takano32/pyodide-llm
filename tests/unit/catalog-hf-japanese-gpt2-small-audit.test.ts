// T2415: Audit & regression tests for catalog model `hf-japanese-gpt2-small`
// (rinna japanese-gpt2 small) — split catalog consistency, pinned HF resolve URLs,
// MIT license attribution, byte estimates, tokenizer/template/generation config,
// and low-RAM mobile device compatibility.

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
const EXPECTED_DOWNLOAD_BYTES = 454_274_094;
const EXPECTED_CONVERTED_BYTES = 125_000_000;
const EXPECTED_REPO = "rinna/japanese-gpt2-small";
const EXPECTED_REVISION = "f7fdefe2941d9629a7b2894564435e0e035df6a6";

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

describe("T2415: catalog model hf-japanese-gpt2-small (rinna japanese-gpt2 small) audit", () => {
  const entry = loadModelEntry("hf-japanese-gpt2-small");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-japanese-gpt2-small");
  const raw = loadRawCatalogModel("hf-japanese-gpt2-small");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-japanese-gpt2-small")).toEqual(entry);
    expect(entry.id).toBe("hf-japanese-gpt2-small");
    expect(entry.name).toBe("rinna japanese-gpt2 small");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("rinna-japanese-gpt2");
    expect(entry.architecture).toBe("gpt2");
    expect(entry.params_b).toBe(0.11);
    expect(entry.context_length).toBe(1024);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB`);
    expect(entry.note).toContain(`${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("int8");
  });

  it("resolves pinned Hugging Face safetensors, config, and SentencePiece URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-converted model uses hf descriptor (no site checkpoint/url fields).
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_REPO,
      revision: EXPECTED_REVISION,
      weights: "model.safetensors",
      config: "config.json",
      tokenizer: "spiece.model",
    });
    expect(sourceOf(entry)).toBe(EXPECTED_REPO);

    // Repository uses owner/repo format and revision is a pinned 40-char lowercase SHA-1.
    expect(entry.hf?.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf?.revision).toMatch(/^[0-9a-f]{40}$/);

    const safeFilename = /^[A-Za-z0-9._-]+$/;
    for (const file of [entry.hf?.weights, entry.hf?.config, entry.hf?.tokenizer]) {
      expect(file).toBeDefined();
      if (!file) continue;
      expect(file).toMatch(safeFilename);
      const resolveUrl = new URL(
        `https://huggingface.co/${EXPECTED_REPO}/resolve/${EXPECTED_REVISION}/${file}`,
      );
      expect(resolveUrl.protocol).toBe("https:");
      expect(resolveUrl.hostname).toBe("huggingface.co");
      expect(resolveUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REVISION}/${file}`);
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
    expect(grouped?.names).toContain("rinna japanese-gpt2 small");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe("MIT License");
    expect(pickerMeta.makerId).toBe("rinna");
    expect(pickerMeta.familyId).toBe("rinna-japanese-gpt2");
  });

  it("configures SentencePiece tokenizer, default conversion/options, and base-model prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.tokenizer).toBe("spiece.model");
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

    // Base continuation model: no chat template wrapper; passthrough preserves prompt verbatim.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("fits comfortably on low-RAM mobile devices and within mobile WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Converted int8 footprint is 125 MB (well below 500 MB confirmation threshold).
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(weightsFor(entry, null, 2)).toBeUndefined();

    // Low-RAM device checks: 1 GB (512 MiB half budget > 425 MB), 2 GB, 4 GB (iPhone SE), 8 GB, unknown.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on constrained mobile devices (2 GB / 4 GB).
    const lowRamMobile = assessCompatibility(entry, {
      deviceMemoryGb: 2,
      isMobile: true,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRamMobile.level).toBe("comfortable");

    const iphoneSe = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
  });
});
