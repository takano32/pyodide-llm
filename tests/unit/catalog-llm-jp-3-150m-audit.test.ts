// T2405: Audit & regression tests for catalog model `llm-jp-3-150m` (llm-jp-3 150M) —
// split catalog consistency, fetch URLs, Apache 2.0 license attribution, byte estimates,
// tokenizer/template/generation config, and low-RAM device compatibility.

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
const PART_BYTES = 8 * 1024 * 1024;
const EXPECTED_BYTES = 171_395_100;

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

describe("T2405: catalog model llm-jp-3-150m (llm-jp-3 150M) audit", () => {
  const entry = loadModelEntry("llm-jp-3-150m");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "llm-jp-3-150m");
  const raw = loadRawCatalogModel("llm-jp-3-150m");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("llm-jp-3-150m")).toEqual(entry);
    expect(entry.id).toBe("llm-jp-3-150m");
    expect(entry.name).toBe("llm-jp-3 150M");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBeUndefined();
    expect(indexItem.group).toBe("site");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.15);
    expect(entry.context_length).toBe(4096);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.bytes).toBe(EXPECTED_BYTES);
    expect(raw.model.source).toBe("llm-jp/llm-jp-3-150m");
    expect(raw.model.checkpoint).toBe("llm-jp-3-150m.bin");
    expect(raw.model.tokenizer).toBe("llm-jp-3-150m.tokenizer.bin");
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("int8");
  });

  it("resolves valid site-hosted checkpoint/tokenizer URLs and Hugging Face source repo", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Site-hosted model uses checkpoint + tokenizer (no hf/url fields).
    expect(entry.hf).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.checkpoint).toBe("llm-jp-3-150m.bin");
    expect(entry.tokenizer).toBe("llm-jp-3-150m.tokenizer.bin");
    expect(entry.source).toBe("llm-jp/llm-jp-3-150m");
    expect(sourceOf(entry)).toBe("llm-jp/llm-jp-3-150m");

    // Repository identifier adheres to owner/repo format and builds a valid HTTPS HF URL.
    expect(entry.source).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    const repoUrl = new URL(`https://huggingface.co/${entry.source}`);
    expect(repoUrl.protocol).toBe("https:");
    expect(repoUrl.pathname).toBe("/llm-jp/llm-jp-3-150m");

    // Site asset filenames contain no path traversal and resolve cleanly under models/.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.checkpoint).toMatch(safeFilename);
    expect(entry.tokenizer).toMatch(safeFilename);

    const siteRoot = new URL("https://example.invalid/app/");
    const partsCount = Math.ceil(EXPECTED_BYTES / PART_BYTES);
    expect(partsCount).toBe(21);
    for (let part = 0; part < partsCount; part += 1) {
      const partUrl = new URL(
        `models/${entry.checkpoint}.${String(part).padStart(3, "0")}`,
        siteRoot,
      );
      expect(partUrl.origin).toBe(siteRoot.origin);
      expect(partUrl.pathname).toBe(
        `/app/models/llm-jp-3-150m.bin.${String(part).padStart(3, "0")}`,
      );
    }
    const tokenizerUrl = new URL(`models/${entry.tokenizer}`, siteRoot);
    expect(tokenizerUrl.origin).toBe(siteRoot.origin);
    expect(tokenizerUrl.pathname).toBe("/app/models/llm-jp-3-150m.tokenizer.bin");
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const repo = "llm-jp/llm-jp-3-150m";
    expect(LICENSES[repo]).toBe("Apache License 2.0");
    expect(CATALOG_RECIPES.licenses[repo]).toBe("Apache License 2.0");
    expect(raw.licenses[repo]).toBe("Apache License 2.0");
    expect(NOTICES[repo]).toBeUndefined();
    expect(LICENSE_TEXTS[repo]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === repo);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe("Apache License 2.0");
    expect(grouped?.names).toContain("llm-jp-3 150M");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(repo);
    expect(pickerMeta.license).toBe("Apache License 2.0");
    expect(pickerMeta.makerId).toBe("llm-jp");
    expect(pickerMeta.familyId).toBe("llm-jp-3");
  });

  it("configures unigram tokenizer, stop tokens, sampling defaults, and base-model prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.options).toEqual({
      dtype: "int8",
      tokenizer_kind: "unigram",
      stop_tokens: [1, 2, 7],
    });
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

  it("fits comfortably on low-RAM mobile devices and within mobile WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Exact loaded bytes (int8 site checkpoint, not widened like float16).
    expect(modelBytes(entry, true)).toBe(EXPECTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(weightsFor(entry, null, 2)).toBeUndefined();

    // Low-RAM device checks: 1 GB (512 MiB half budget > 471 MB), 2 GB, 4 GB (iPhone SE), 8 GB, unknown.
    expect(EXPECTED_BYTES + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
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
