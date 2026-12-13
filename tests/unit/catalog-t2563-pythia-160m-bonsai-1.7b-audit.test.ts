// T2563: Audit & regression tests for catalog models `hf-pythia-160m` (EleutherAI Pythia 160M)
// and `hf-bonsai-1.7b` (Prism ML Bonsai 1.7B) — split catalog consistency, pinned Hugging Face
// GGUF & vocabulary fetch URLs, Apache License 2.0 attribution, int8 vs 1-bit binary weight
// byte estimates, tokenizer/template/sampling config, and mobile-friendly (iphone-se) device-fit checks.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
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
  BINARY_OF_EIGHT,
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
const EXPECTED_LICENSE = "Apache License 2.0";

interface TargetModelSpec {
  id: string;
  name: string;
  tags: readonly string[];
  download: number;
  downloadMbLabel: string;
  converted: number;
  convertedMbLabel: string;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weightsFile: string;
  vocabRev: string;
  weightsDtype?: "binary";
  makerId: string;
  family: string;
  architecture: string;
  paramsB: number;
  contextLength: number;
  options: Record<string, unknown>;
  template?: string;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
  };
  prompt: string;
  placeholder: string;
  fits1Gb: boolean;
}

const TARGET_MODELS: readonly TargetModelSpec[] = [
  {
    id: "hf-pythia-160m",
    name: "EleutherAI Pythia 160M",
    tags: ["gguf"],
    download: 174_602_272,
    downloadMbLabel: "175 MB",
    converted: 183_000_000,
    convertedMbLabel: "int8 183 MB",
    originalRepo: "EleutherAI/pythia-160m",
    ggufRepo: "mradermacher/pythia-160m-GGUF",
    ggufRev: "7a79d8f693376ce9f1ba21e2c0586c3bc874e68c",
    weightsFile: "pythia-160m.Q8_0.gguf",
    vocabRev: "50f5173d932e8e61f858120bcb800b97af589f46",
    makerId: "eleutherai",
    family: "pythia",
    architecture: "gpt_neox",
    paramsB: 0.16,
    contextLength: 2048,
    options: {},
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    prompt: "Once upon a time",
    placeholder: "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
    fits1Gb: true,
  },
  {
    id: "hf-bonsai-1.7b",
    name: "Prism ML Bonsai 1.7B",
    tags: ["gguf", "binary"],
    download: 248_302_272,
    downloadMbLabel: "248 MB",
    converted: 242_000_000,
    convertedMbLabel: "1-bit 242 MB",
    originalRepo: "prism-ml/Bonsai-1.7B-unpacked",
    ggufRepo: "prism-ml/Bonsai-1.7B-gguf",
    ggufRev: "210a9e99f79cb184909d49595906526eb2b3dd9a",
    weightsFile: "Bonsai-1.7B-Q1_0.gguf",
    vocabRev: "a7f720bd688d7563714f3118edd97b83d06f0615",
    weightsDtype: "binary",
    makerId: "prism-ml",
    family: "bonsai",
    architecture: "qwen3",
    paramsB: 1.7,
    contextLength: 32768,
    options: {
      bos: 151643,
      stop_tokens: [151643, 151645],
      rope_scaling: {},
    },
    template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    generation: {
      steps: 0,
      temperature: 0.5,
      topp: 0.85,
      repetition_penalty: 1,
    },
    prompt: "What will be popular next? Name three things.",
    placeholder: "Ask or instruct (e.g. What is the capital of Japan?)",
    fits1Gb: false,
  },
];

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

describe.each(TARGET_MODELS)("T2563: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const raw = loadRawCatalogModel(spec.id);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === spec.id)).toBe(true);
    expect(entryOf(spec.id)).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.weights).toBe(spec.weightsDtype);
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(spec.tags);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(spec.download);
    expect(raw.model.converted).toBe(spec.converted);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.weights).toBe(spec.weightsDtype);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${spec.downloadMbLabel} (GGUF)`);
    expect(entry.note).toContain(spec.convertedMbLabel);
    expect(entry.note).not.toContain("desktop only");
  });

  it("pins valid Hugging Face GGUF weights and tokenizer.json fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRev,
      weights: spec.weightsFile,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRev,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(spec.ggufRepo);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weightsFile}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weightsFile}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${spec.originalRepo}/resolve/${spec.vocabRev}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.originalRepo}/resolve/${spec.vocabRev}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across original repo, GGUF repo, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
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
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(grouped?.names).toContain(expectedLabel);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(spec.ggufRepo);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe(spec.makerId);
    expect(pickerMeta.sizeBand).toBe("small");
    expect(pickerMeta.deviceClass).toBe("iphone-se");
  });

  it("configures tokenizer options, template, prompt, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(spec.options);
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);

    if (spec.template) {
      const rendered = filled(spec.template, spec.prompt);
      expect(rendered).toBe(
        `<|im_start|>user\n${spec.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
      );
      expect(rendered).not.toContain("{prompt}");
    } else {
      expect(filled("{prompt}", entry.prompt)).toBe(spec.prompt);
    }
  });

  it("verifies unasked mobile download, int8/binary quantization bytes, and mobile WebGPU compatibility", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Both downloads (< 500 MB) start without a confirmation prompt.
    expect(spec.download).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);

    if (spec.weightsDtype === "binary") {
      // Binary 1-bit weights keep "binary" automatically and widen via BINARY_OF_EIGHT when int8/int6 is requested.
      expect(weightsFor(entry, null, 4)).toBe("binary");
      expect(weightsFor(entry, null, 8)).toBe("binary");
      expect(weightsFor(entry, "8", 4)).toBe("int8");
      expect(weightsFor(entry, "6", 4)).toBe("int6");
      expect(modelBytes({ ...entry, conversion: { dtype: "int8" } }, true)).toBeCloseTo(
        spec.converted / BINARY_OF_EIGHT,
        0,
      );
      expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
        (spec.converted / BINARY_OF_EIGHT) * SIX_OF_EIGHT,
        0,
      );
    } else {
      expect(weightsFor(entry, null, 4)).toBeUndefined();
      expect(weightsFor(entry, null, 8)).toBeUndefined();
      expect(weightsFor(entry, "6", 4)).toBe("int6");
      expect(weightsFor(entry, "8", 4)).toBe("int8");
      expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
        spec.converted * SIX_OF_EIGHT,
        0,
      );
    }

    expect(fits(entry, 1, true)).toBe(spec.fits1Gb);
    if (!spec.fits1Gb) {
      expect(memoryWarning(entry, 1)).toContain(
        `${Math.round((spec.converted + PAGE_MEMORY) / 1e6)} MB`,
      );
    }
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // Both fit comfortably inside iPhone Safari's 683 MiB WebGPU maxBufferSize ceiling.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
    expect(iphoneSe.bufferWarning).toBeUndefined();

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
    });
    expect(lowRam2gb.level).toBe("comfortable");
  });
});
