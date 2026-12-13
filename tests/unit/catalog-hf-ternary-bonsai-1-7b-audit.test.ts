// T2426: Audit & regression tests for catalog model `hf-ternary-bonsai-1.7b` (Prism ML Ternary Bonsai 1.7B) —
// split catalog consistency, Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 license attribution,
// ternary quantization & byte estimates, tokenizer/template/generation config, and device compatibility.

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
  TERNARY_OF_EIGHT,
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
const EXPECTED_DOWNLOAD_BYTES = 463_290_464;
const EXPECTED_CONVERTED_BYTES = 457_000_000;
const EXPECTED_GGUF_REPO = "prism-ml/Ternary-Bonsai-1.7B-gguf";
const EXPECTED_GGUF_REVISION = "983b5dec2ff16aab79990711ba0f828a499a7e6a";
const EXPECTED_ORIGINAL_REPO = "prism-ml/Ternary-Bonsai-1.7B-unpacked";
const EXPECTED_VOCAB_REVISION = "3aca840085293d026ce6f6b80fafdae937fd2eeb";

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

describe("T2426: catalog model hf-ternary-bonsai-1.7b (Prism ML Ternary Bonsai 1.7B) audit", () => {
  const entry = loadModelEntry("hf-ternary-bonsai-1.7b");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-ternary-bonsai-1.7b");
  const raw = loadRawCatalogModel("hf-ternary-bonsai-1.7b");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-ternary-bonsai-1.7b")).toEqual(entry);
    expect(entry.id).toBe("hf-ternary-bonsai-1.7b");
    expect(entry.name).toBe("Prism ML Ternary Bonsai 1.7B");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(entry.weights).toBe("ternary");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf", "ternary"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("ternary-bonsai");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(1.7);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.weights).toBe("ternary");
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB (GGUF)`);
    expect(entry.note).toContain(`ternary ${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
  });

  it("resolves valid Hugging Face GGUF & vocabulary repositories, pinned revisions, and asset URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-hosted GGUF model uses `hf` with separate `vocabulary` repo (no site `checkpoint` / `url`).
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "Ternary-Bonsai-1.7B-PQ2_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    // Both repo identifiers adhere to owner/repo format and revisions are 40-char commit SHAs.
    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);

    // Asset filenames contain no path traversal and build valid HTTPS resolve URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/Ternary-Bonsai-1.7B-PQ2_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across GGUF and original repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe("Apache License 2.0");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("Apache License 2.0");
      expect(raw.licenses[repo]).toBe("Apache License 2.0");
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe("Apache License 2.0");
    expect(groupedOriginal?.names).toContain("Prism ML Ternary Bonsai 1.7B");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe("Apache License 2.0");
    expect(groupedGguf?.names).toContain("Prism ML Ternary Bonsai 1.7B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe("Apache License 2.0");
    expect(pickerMeta.makerId).toBe("prism-ml");
    expect(pickerMeta.familyId).toBe("ternary-bonsai");
  });

  it("configures Qwen3 stop tokens, non-thinking chat template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
      rope_scaling: {},
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 0.85,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // ChatML template pre-closes empty <think> block so the model answers directly.
    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("<|im_start|>user\n{prompt}<|im_end|>");
    expect(entry.template).toContain("<|im_start|>assistant\n<think>\n\n</think>\n\n");

    const rendered = filled(entry.template, entry.prompt);
    expect(rendered).toContain(entry.prompt);
    expect(rendered).not.toContain("{prompt}");
    expect(rendered.endsWith("<think>\n\n</think>\n\n")).toBe(true);
  });

  it("preserves ternary quantization sizing and fits mobile devices with >= 2 GB RAM", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download stays below 500 MB unasked ceiling; default conversion preserves native ternary weights.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(weightsFor(entry, null, 2)).toBe("ternary");
    expect(weightsFor(entry, null, 4)).toBe("ternary");
    expect(weightsFor(entry, "8", 4)).toBe("int8");
    expect(weightsFor(entry, "6", 4)).toBe("int6");

    // Byte estimates: native ternary (457 MB) vs explicit int8 / int6 widening.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    const expectedInt8 = EXPECTED_CONVERTED_BYTES / TERNARY_OF_EIGHT;
    expect(modelBytes({ ...entry, conversion: { dtype: "int8" } })).toBeCloseTo(expectedInt8, 2);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      expectedInt8 * SIX_OF_EIGHT,
      2,
    );

    // Memory fit boundaries: 457 MB + 300 MB = 757 MB exceeds 1 GB half budget (512 MiB) but fits >= 2 GB.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);
    expect(fits(entry, 1, true)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("Prism ML Ternary Bonsai 1.7B");
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on 2 GB and 4 GB mobile devices.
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
