// T2428: Audit & regression tests for catalog model `hf-llm-jp-3-440m-instruct3` (llm-jp-3 440M instruct3) —
// split catalog consistency, pinned HF safetensors/config/tokenizer fetch URLs, Apache 2.0 license attribution,
// byte estimates, Japanese instruction template & stop tokens, and mobile/desktop device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSES } from "../../src/models/licenses.ts";
import { entryOf, sourceOf, sources } from "../../src/models/listed.ts";
import {
  asksBefore,
  exceedsMaxBuffer,
  fits,
  MOBILE_MAX_BUFFER_BYTES,
  memoryWarning,
  modelBytes,
  PAGE_MEMORY,
  requiredMemoryGb,
} from "../../src/models/memory.ts";
import { assessCompatibility, deviceClassOf, normalizeModelMeta } from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-llm-jp-3-440m-instruct3";
const REPO = "llm-jp/llm-jp-3-440m-instruct3";
const REVISION = "a308f143bd5824c4033b3a2efaa1c00afbb3aa9e";
const EXPECTED_DOWNLOAD = 894_519_624;
const EXPECTED_CONVERTED = 503_000_000;
const SHA_RE = /^[0-9a-f]{40}$/;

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

describe("T2428: catalog model hf-llm-jp-3-440m-instruct3 (llm-jp-3 440M instruct3) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("llm-jp-3 440M instruct3");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe(deviceClassOf(EXPECTED_DOWNLOAD));

    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.44);
    expect(entry.context_length).toBe(4096);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);

    // Source catalog/models.json stays in sync with generated index & entry.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("0.9 GB");
    expect(entry.note).toContain(`${Math.round(EXPECTED_CONVERTED / 1e6)} MB`);
    expect(entry.note).toContain("int8");
  });

  it("resolves pinned Hugging Face safetensors, config, and tokenizer HTTPS URLs cleanly", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(REPO);
    expect(entry.hf.revision).toBe(REVISION);
    expect(entry.hf.revision).toMatch(SHA_RE);
    expect(entry.hf.weights).toBe("model.safetensors");
    expect(entry.hf.config).toBe("config.json");
    expect(entry.hf.tokenizer).toBe("tokenizer.json");
    expect(sourceOf(entry)).toBe(REPO);

    const safeRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf.repo).toMatch(safeRepo);

    for (const filename of [entry.hf.weights, entry.hf.config, entry.hf.tokenizer]) {
      expect(typeof filename).toBe("string");
      if (typeof filename !== "string") continue;
      expect(filename).toMatch(safeFilename);
      const url = new URL(`https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${filename}`);
      expect(url.protocol).toBe("https:");
      expect(url.pathname).toBe(`/${REPO}/resolve/${REVISION}/${filename}`);
    }
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const expectedLicense = "Apache License 2.0";
    expect(LICENSES[REPO]).toBe(expectedLicense);
    expect(CATALOG_RECIPES.licenses[REPO]).toBe(expectedLicense);
    expect(raw.licenses[REPO]).toBe(expectedLicense);

    const grouped = sources().find((item) => item.repo === REPO);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(expectedLicense);
    expect(grouped?.names).toContain("llm-jp-3 440M instruct3");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(REPO);
    expect(pickerMeta.license).toBe(expectedLicense);
    expect(pickerMeta.familyId).toBe("llm-jp-3");
  });

  it("configures stop tokens, Japanese instruction template, and JAPANESE_SAMPLING defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.options).toEqual({
      stop_tokens: [1, 2, 7],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.template).toContain("### 指示:\n{prompt}\n\n### 応答:\n");
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain(`### 指示:\n${entry.prompt}\n\n### 応答:\n`);
  });

  it("evaluates byte estimates, memory budgets, and device compatibility consistently", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBeGreaterThanOrEqual(EXPECTED_CONVERTED);
    // ~895 MB download exceeds the confirmation threshold before fetching.
    expect(asksBefore(entry)).toBe(true);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);

    for (const memGb of [4, 8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(requiredMemoryGb(entry)).toBeLessThanOrEqual(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("comfortable");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
