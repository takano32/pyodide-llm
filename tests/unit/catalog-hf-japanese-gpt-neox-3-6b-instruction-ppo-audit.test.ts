// T2495: Audit & regression tests for catalog model `hf-japanese-gpt-neox-3.6b-instruction-ppo`
// (rinna japanese-gpt-neox 3.6B instruction-ppo) — split catalog consistency, pinned HF safetensors URLs,
// MIT license attribution, byte estimates, SentencePiece + <NL> replacement & instruction template,
// and 16 GB+ desktop-gpu memory & WebGPU buffer compatibility.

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
const MODEL_ID = "hf-japanese-gpt-neox-3.6b-instruction-ppo";
const EXPECTED_DOWNLOAD_BYTES = 7_365_554_624;
const EXPECTED_CONVERTED_BYTES = 4_100_000_000;
const EXPECTED_REPO = "rinna/japanese-gpt-neox-3.6b-instruction-ppo";
const EXPECTED_REVISION = "018e1f11cfe7ceeaad26c5c6f7dc570281516a51";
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

describe("T2495: catalog model hf-japanese-gpt-neox-3.6b-instruction-ppo audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("rinna japanese-gpt-neox 3.6B instruction-ppo");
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
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("rinna-japanese-gpt-neox");
    expect(entry.architecture).toBe("gpt_neox");
    expect(entry.params_b).toBe(3.6);
    expect(entry.context_length).toBe(2048);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("7.4 GB");
    expect(entry.note).toContain("4.1 GB");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
  });

  it("resolves pinned Hugging Face safetensors, config, and SentencePiece URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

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

    expect(LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === EXPECTED_REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(EXPECTED_LICENSE);
    expect(grouped?.names).toContain("rinna japanese-gpt-neox 3.6B instruction-ppo");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("rinna");
    expect(pickerMeta.familyId).toBe("rinna-japanese-gpt-neox");
  });

  it("configures SentencePiece tokenizer, BOS=2, <NL> replacement, and Japanese instruction template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.tokenizer).toBe("spiece.model");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 2,
      replaced: [["\n", "<NL>"]],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 1,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBe("ユーザー: {prompt}<NL>システム: ");
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(`ユーザー: ${entry.prompt}<NL>システム: `);
  });

  it("prompts before 7.4 GB download, requires 8 GB+ desktop RAM, and checks WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(asksBefore(entry)).toBe(true);
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 16)).toBeUndefined();

    // 4.1 GB + 300 MB PAGE_MEMORY = 4.4 GB > 4,096 MiB (8 GB half-budget).
    // navigator.deviceMemory caps at 8 GB, so fits() treats 8+ GB as uncapped while warning on <=4 GB.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(4096 * 1024 * 1024);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb).length).toBeGreaterThan(0);
    }

    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemoryGb: 16,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 * 1024 * 1024,
    });
    expect(desktop16gb.level).toBe("heavy");
    expect(desktop16gb.bufferWarning).toBeUndefined();
  });
});
