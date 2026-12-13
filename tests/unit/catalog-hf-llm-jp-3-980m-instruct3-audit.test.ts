// T2444: Audit & regression tests for catalog model `hf-llm-jp-3-980m-instruct3`
// (llm-jp-3 980M instruct3) — split catalog consistency, pinned Hugging Face GGUF
// & vocabulary fetch URLs, Apache License 2.0 attribution, byte estimates,
// tokenizer/Alpaca-ja instruction template/generation config, and device-fit checks.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, MODELS, sourceOf, sources } from "../../src/models/listed.ts";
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
const MODEL_ID = "hf-llm-jp-3-980m-instruct3";
const EXPECTED_WEIGHTS_REPO = "mmnga/llm-jp-3-980m-instruct3-gguf";
const EXPECTED_WEIGHTS_REV = "5966bc9958a7d313da9b8cb4679cfdf6814b6d42";
const EXPECTED_VOCAB_REPO = "llm-jp/llm-jp-3-980m-instruct3";
const EXPECTED_VOCAB_REV = "c079dbf3f88aa2ab702b9696231fc3336c46b1be";
const EXPECTED_DOWNLOAD_BYTES = 1_054_638_240;
const EXPECTED_CONVERTED_BYTES = 1_100_000_000;
const EXPECTED_LICENSE = "Apache License 2.0";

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

describe("T2444: catalog model hf-llm-jp-3-980m-instruct3 (llm-jp-3 980M instruct3) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === MODEL_ID)).toBe(true);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("llm-jp-3 980M instruct3");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_VOCAB_REPO);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("llm-jp-3");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.98);
    expect(entry.context_length).toBe(4096);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_VOCAB_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.1 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
  });

  it("uses pinned Hugging Face GGUF & vocabulary repos/revisions and builds valid HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.translation).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf || !entry.hf.vocabulary) return;

    expect(entry.hf.repo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_WEIGHTS_REV);
    expect(entry.hf.weights).toBe("llm-jp-3-980m-instruct3-Q8_0.gguf");
    expect(entry.hf.vocabulary).toEqual({
      repo: EXPECTED_VOCAB_REPO,
      revision: EXPECTED_VOCAB_REV,
      tokenizer: "tokenizer.json",
    });
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
    expect(entry.hf.vocabulary.revision).toMatch(shaPattern);

    expect(typeof entry.hf.weights).toBe("string");
    if (typeof entry.hf.weights === "string") {
      expect(entry.hf.weights).toMatch(safeFilename);
      const weightsUrl = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
      );
      expect(weightsUrl.protocol).toBe("https:");
      expect(weightsUrl.hostname).toBe("huggingface.co");
      expect(weightsUrl.pathname).toBe(
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/llm-jp-3-980m-instruct3-Q8_0.gguf`,
      );
    }

    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);
    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across weights repo, base repo, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_VOCAB_REPO]) {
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
      const expectedListedName =
        repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(grouped?.names).toContain(expectedListedName);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("llm-jp");
    expect(pickerMeta.familyId).toBe("llm-jp-3");
  });

  it("configures tokenizer.json, stop tokens, Japanese instruction template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry || !entry.hf?.vocabulary) return;

    expect(entry.hf.vocabulary.tokenizer).toBe("tokenizer.json");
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
    expect(entry.template).toBe(
      "以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。\n\n### 指示:\n{prompt}\n\n### 応答:\n",
    );
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain("### 指示:\nこれからの流行りを3つ挙げてください。");
    expect(rendered.endsWith("\n\n### 応答:\n")).toBe(true);
  });

  it("verifies byte estimates, download confirmation threshold, and device-fit classification", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);

    // 1.05 GB GGUF download exceeds UNASKED_BYTES (500 MB), so user confirmation is requested.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);
    expect(asksBefore(indexItem)).toBe(true);
    expect(weightsFor(entry, null, 4)).toBeUndefined();

    // 1.1 GB + 300 MB PAGE_MEMORY = 1.4 GB: exceeds 2 GB half-budget (1024 MiB), fits 4 GB+ (2048 MiB+).
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(2048 * 1024 * 1024);

    for (const smallMemGb of [1, 2]) {
      expect(fits(entry, smallMemGb, false)).toBe(false);
      expect(memoryWarning(entry, smallMemGb)).toContain(entry.name);
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 1.1 GB model exceeds mobile WebGPU maxBufferSize (~683 MiB), but fits desktop 2 GiB WebGPU buffer.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");

    const android8GbWasm = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: true,
      hasWebGpu: false,
    });
    expect(android8GbWasm.level).toBe("comfortable");
  });
});
