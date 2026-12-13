// T2490: Audit & regression tests for catalog model `hf-cat-translate-3.3b`
// (CyberAgent CAT-Translate 3.3B) — split catalog consistency, Hugging Face
// safetensors/config/SentencePiece fetch URLs, MIT license attribution, byte
// estimates, sarashina-style translation tokenizer/template config, and
// desktop-only device fit / WebGPU buffer limits.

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
import { sarashina } from "../../src/models/formats.ts";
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
const MODEL_ID = "hf-cat-translate-3.3b";
const EXPECTED_DOWNLOAD = 6_711_252_920;
const EXPECTED_CONVERTED = 3_800_000_000;
const EXPECTED_REPO = "cyberagent/CAT-Translate-3.3b";
const EXPECTED_REV = "47e382331d005acd54a42cdf088a76aa88788e0c";
const EXPECTED_WEIGHTS = "model.safetensors";
const EXPECTED_CONFIG = "config.json";
const EXPECTED_TOKENIZER = "tokenizer.model";
const EXPECTED_LICENSE = "MIT License";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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

describe("T2490: catalog model hf-cat-translate-3.3b (CyberAgent CAT-Translate 3.3B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("CyberAgent CAT-Translate 3.3B");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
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
    expect(entry.loaded).toBeUndefined();
    expect(entry.original).toBeUndefined();
    expect(entry.family).toBe("cat-translate");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(3.3);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("translates 日本語 ⇄ English");
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).not.toContain("GGUF");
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
    expect(entry.hf.vocabulary).toBeUndefined();
    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.safetensors$/);
    expect(entry.hf.config).toMatch(safeFilename);
    expect(entry.hf.tokenizer).toMatch(safeFilename);

    for (const filename of [EXPECTED_WEIGHTS, EXPECTED_CONFIG, EXPECTED_TOKENIZER]) {
      const fetchUrl = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${filename}`,
      );
      expect(fetchUrl.protocol).toBe("https:");
      expect(fetchUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/${filename}`);
    }
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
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
    expect(repoGroup?.names).toContain(entry.name);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("cyberagent");
    expect(pickerMeta.architecture).toBe("qwen3");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures sarashina BOS/specials/stop tokens, translation template, and greedy decoding", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(sarashina);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0,
    });
    expect(entry.template).toBe("{prompt}</s><|assistant|>");
    expect(entry.prompt).toBe(
      "Translate the following Japanese text into English.\n\n富士山は日本でいちばん高い山で、夏には多くの人が登ります。",
    );
    expect(entry.placeholder).toBe(
      "Translate the following Japanese text into English.\n\n{日本語の文} (or English into Japanese)",
    );

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "Translate the following Japanese text into English.\n\n富士山は日本でいちばん高い山で、夏には多くの人が登ります。</s><|assistant|>",
    );
  });

  it("verifies download confirmation, int6 downshift, desktop-only 8 GB fit, and WebGPU maxBufferSize limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED * SIX_OF_EIGHT, 0);

    // 6.7 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at 4/2/1 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 3,800 MB + 300 MB = 4,100 MB exceeds 2 GiB (4 GB half-budget) and fits 4 GiB (8 GB half-budget).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(4 * 1024 * 1024 * 1024);
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 4, true)).toBe(false);
    expect(memoryWarning(entry, 4)).toContain(entry.name);
    expect(memoryWarning(entry, 4)).toContain("4,100 MB");

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 3.8 GB int8 weights exceed 683 MiB and 2 GiB buffers, fitting 4 GiB desktop WebGPU buffers.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const desktop2gbBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop2gbBuf.level).toBe("heavy");
    expect(desktop2gbBuf.reason).toContain("maxBufferSize");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
    expect(mobile4gb.alternativeName).toBeDefined();
  });
});
