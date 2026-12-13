// T2416: Audit & regression tests for catalog model `hf-llm-jp-3-150m-instruct3` (llm-jp-3 150M instruct3) —
// split catalog consistency, Hugging Face fetch URLs & pinned revision, Apache 2.0 license attribution,
// byte estimates, tokenizer/template/generation config, and low-RAM device compatibility.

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
const EXPECTED_DOWNLOAD_BYTES = 304_649_360;
const EXPECTED_CONVERTED_BYTES = 171_000_000;
const EXPECTED_REPO = "llm-jp/llm-jp-3-150m-instruct3";
const EXPECTED_REVISION = "5be263e1a3613cd5c163f41ad828c8de6a2aa6ec";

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

describe("T2416: catalog model hf-llm-jp-3-150m-instruct3 (llm-jp-3 150M instruct3) audit", () => {
  const entry = loadModelEntry("hf-llm-jp-3-150m-instruct3");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-llm-jp-3-150m-instruct3");
  const raw = loadRawCatalogModel("hf-llm-jp-3-150m-instruct3");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-llm-jp-3-150m-instruct3")).toEqual(entry);
    expect(entry.id).toBe("hf-llm-jp-3-150m-instruct3");
    expect(entry.name).toBe("llm-jp-3 150M instruct3");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.15);
    expect(entry.context_length).toBe(4096);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB`);
    expect(entry.note).toContain(`int8 ${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
  });

  it("resolves valid Hugging Face repository, pinned revision, and safetensors/config/tokenizer URLs", () => {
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

    const repoUrl = new URL(`https://huggingface.co/${entry.hf?.repo}`);
    expect(repoUrl.protocol).toBe("https:");
    expect(repoUrl.pathname).toBe(`/${EXPECTED_REPO}`);

    // All HF asset filenames contain no path traversal and build valid HTTPS resolve URLs.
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
    expect(grouped?.names).toContain("llm-jp-3 150M instruct3");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe("Apache License 2.0");
    expect(pickerMeta.makerId).toBe("llm-jp");
    expect(pickerMeta.familyId).toBe("llm-jp-3");
  });

  it("configures HF tokenizer, stop tokens, sampling defaults, and Japanese instruct template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      stop_tokens: [1, 2, 7],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Instruction-tuned template wraps the prompt with Japanese instruction/response markers.
    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("{prompt}");
    expect(entry.template).toContain("### 指示:");
    expect(entry.template).toContain("### 応答:");

    const rendered = filled(entry.template, entry.prompt);
    expect(rendered).toContain(entry.prompt);
    expect(rendered).not.toContain("{prompt}");
    expect(rendered.endsWith("### 応答:\n")).toBe(true);
  });

  it("fits comfortably on low-RAM mobile devices and supports int8/int6 quantization sizing", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Converted int8 footprint and download threshold (< 500 MB unasked fetch ceiling).
    expect(EXPECTED_DOWNLOAD_BYTES).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);

    // Explicit ?bits=6 shrinks converted weight footprint by SIX_OF_EIGHT.
    expect(weightsFor(entry, null, 2)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      5,
    );

    // Low-RAM device checks: 1 GB (512 MiB half budget > 471 MB), 2 GB, 4 GB (iPhone SE), 8 GB, unknown.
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
