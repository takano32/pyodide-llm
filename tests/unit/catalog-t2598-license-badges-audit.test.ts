import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_LICENSES, CATALOG_LICENSE_TEXTS, CATALOG_NOTICES } from "../../src/models/catalog.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { MODELS, sourceOf, sources } from "../../src/models/listed.ts";
import { normalizeModelMeta, PICKER_MODELS } from "../../src/models/picker-meta.ts";

type LicenseBadgeTier =
  | "permissive"
  | "weak-copyleft"
  | "community-custom"
  | "non-commercial-research"
  | "unknown";

interface LicenseClassification {
  readonly tier: LicenseBadgeTier;
  readonly commercialUse: "yes" | "conditional" | "no" | "unknown";
  readonly redistribution: "permissive" | "copyleft" | "conditional" | "restricted" | "unknown";
}

const EXACT_LICENSE_TAXONOMY: Readonly<Record<string, LicenseClassification>> = {
  // Pure permissive OSI licenses (commercial use & redistribution allowed with attribution)
  "Apache License 2.0": {
    tier: "permissive",
    commercialUse: "yes",
    redistribution: "permissive",
  },
  "MIT License": {
    tier: "permissive",
    commercialUse: "yes",
    redistribution: "permissive",
  },

  // File-level weak copyleft (not equivalent to MIT/Apache-2.0 permissive)
  "Mozilla Public License 2.0": {
    tier: "weak-copyleft",
    commercialUse: "yes",
    redistribution: "copyleft",
  },

  // Custom / community / acceptable-use / upstream-derived licenses
  "Gemma Terms of Use": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "LFM Open License v1.0": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "HyperCLOVA X SEED Model License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "Kanana Open License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "CC BY-NC 4.0": {
    commercialUse: "no",
    redistribution: "yes",
    badgeCategory: "non-commercial",
  },
  "SeaLLMs License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "AMD Open RAIL-MSD License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "GPL-3.0": {
    commercialUse: "yes",
    redistribution: "yes",
    badgeCategory: "copyleft",
  },
  "CC BY-NC-SA 4.0": {
    commercialUse: "no",
    redistribution: "yes",
    badgeCategory: "non-commercial",
  },
  "Llama 3.3 Community License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "NexusRaven-V2 License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "AI Singapore SEA-LION Research License": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "Swift Open License 1.0": {
    commercialUse: "conditional",
    redistribution: "conditional",
    badgeCategory: "custom",
  },
  "CC BY 4.0": {
    commercialUse: "yes",
    redistribution: "yes",
    badgeCategory: "permissive",
  },
  "Llama 2 Community License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Meta Llama 3 Community License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Llama 3.1 Community License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Llama 3.2 Community License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "PLaMo Community License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Modified MIT License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Llama 3.1 Community License and Gemma Terms of Use": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Meta Llama 3.1 Community License and Gemma Terms of Use": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Apache License 2.0 (derived from Qwen), and the Gemma Terms of Use and Prohibited Use Policy (trained on Gemma data)":
    {
      tier: "community-custom",
      commercialUse: "conditional",
      redistribution: "conditional",
    },
  "MIT License (derived from Llama 3.1 8B, originally under the Llama 3.1 Community License)": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },

  "Health AI Developer Foundations Terms of Use": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "NVIDIA Open Model License Agreement": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "Stability AI Community License": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },
  "DeepSeek License Agreement": {
    tier: "community-custom",
    commercialUse: "conditional",
    redistribution: "conditional",
  },

  // Research-only or non-commercial licenses
  "Qwen Research License Agreement": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
  "Microsoft Research License Terms": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
  "Sarashina Model NonCommercial License Agreement": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
  "Mistral AI Research License": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
  "Creative Commons Attribution-NonCommercial 4.0": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
  "Creative Commons Attribution-NonCommercial-ShareAlike 4.0": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
  "Mistral AI Non-Production License": {
    tier: "non-commercial-research",
    commercialUse: "no",
    redistribution: "restricted",
  },
};

function classifyLicenseBadge(license: string): LicenseClassification {
  const trimmed = license.trim();
  const matched = EXACT_LICENSE_TAXONOMY[trimmed];
  if (matched) return matched;
  return {
    tier: "unknown",
    commercialUse: "unknown",
    redistribution: "unknown",
  };
}

const PLACEHOLDER_PATTERN = /^(?:tbd|todo|unknown|none|n\/a)$/i;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  readonly models: Record<string, unknown>[];
  readonly licenses: Record<string, string>;
  readonly notices: Record<string, string>;
  readonly licenseTexts: Record<string, string>;
}

function toStringMap(value: unknown, label: string): Record<string, string> {
  if (!isRecord(value)) {
    throw new Error(`Expected object map for ${label}`);
  }
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(value)) {
    if (typeof v !== "string") {
      throw new Error(`Expected string value for ${label}[${k}]`);
    }
    out[k] = v;
  }
  return out;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"));
  if (!isRecord(raw) || !Array.isArray(raw.models)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return {
    models,
    licenses: toStringMap(raw.licenses, "licenses"),
    notices: toStringMap(raw.notices, "notices"),
    licenseTexts: toStringMap(raw.licenseTexts, "licenseTexts"),
  };
}

function collectModelRepos(rawModel: Record<string, unknown>): string[] {
  const repos = new Set<string>();
  if (typeof rawModel.original === "string" && rawModel.original.trim()) {
    repos.add(rawModel.original);
  }
  if (typeof rawModel.source === "string" && rawModel.source.trim()) {
    repos.add(rawModel.source);
  }
  if (isRecord(rawModel.hf)) {
    if (typeof rawModel.hf.repo === "string" && rawModel.hf.repo.trim()) {
      repos.add(rawModel.hf.repo);
    }
    if (isRecord(rawModel.hf.vocabulary) && typeof rawModel.hf.vocabulary.repo === "string") {
      repos.add(rawModel.hf.vocabulary.repo);
    }
    if (isRecord(rawModel.hf.mmproj) && typeof rawModel.hf.mmproj.repo === "string") {
      repos.add(rawModel.hf.mmproj.repo);
    }
  }
  return [...repos];
}

const rawCatalog = readRawCatalog();

describe("T2598: commercial use & redistribution license badge classification audit", () => {
  it("ensures every catalog model has a non-empty, non-placeholder license and valid license URLs", () => {
    expect(rawCatalog.models.length).toBeGreaterThan(0);
    expect(MODELS).toHaveLength(rawCatalog.models.length);
    expect(PICKER_MODELS).toHaveLength(rawCatalog.models.length);

    expect(LICENSES).toEqual(rawCatalog.licenses);
    expect(CATALOG_LICENSES).toEqual(rawCatalog.licenses);
    expect(NOTICES).toEqual(rawCatalog.notices);
    expect(CATALOG_NOTICES).toEqual(rawCatalog.notices);
    expect(LICENSE_TEXTS).toEqual(rawCatalog.licenseTexts);
    expect(CATALOG_LICENSE_TEXTS).toEqual(rawCatalog.licenseTexts);

    for (const rawModel of rawCatalog.models) {
      const modelId = typeof rawModel.id === "string" ? rawModel.id : "<missing-id>";
      const repos = collectModelRepos(rawModel);
      expect(repos.length, `${modelId} must declare at least one source repository`).toBeGreaterThan(0);

      for (const repo of repos) {
        const lic = rawCatalog.licenses[repo];
        expect(lic, `${modelId} repo ${repo} must have a license entry`).toBeDefined();
        const trimmed = (lic ?? "").trim();
        expect(trimmed.length, `${modelId} repo ${repo} license must be non-empty`).toBeGreaterThan(0);
        expect(PLACEHOLDER_PATTERN.test(trimmed), `${modelId} repo ${repo} license must not be a placeholder`).toBe(
          false,
        );
      }

      // If both original and hf.repo exist, their license attributions must stay aligned
      if (typeof rawModel.original === "string" && isRecord(rawModel.hf) && typeof rawModel.hf.repo === "string") {
        expect(
          rawCatalog.licenses[rawModel.hf.repo],
          `${modelId} hf.repo license must match original repo license`,
        ).toBe(rawCatalog.licenses[rawModel.original]);
      }
    }

    // Verify picker metadata & sources() surface non-empty licenses for every model
    for (const entry of MODELS) {
      const repo = sourceOf(entry);
      expect(repo, `${entry.id} must resolve sourceOf()`).toBeDefined();
      const meta = normalizeModelMeta(entry);
      expect(meta.license.trim().length, `${entry.id} picker meta must have a non-empty license`).toBeGreaterThan(0);
      expect(PLACEHOLDER_PATTERN.test(meta.license.trim())).toBe(false);
      if (repo) {
        expect(meta.license).toBe(LICENSES[repo]);
      }
    }

    for (const src of sources()) {
      expect(src.license.trim().length, `sources() repo ${src.repo} must have a non-empty license`).toBeGreaterThan(0);
      expect(PLACEHOLDER_PATTERN.test(src.license.trim())).toBe(false);
    }

    // Every specified licenseTexts URL must be a valid HTTPS URL
    const licenseTextEntries = Object.entries(rawCatalog.licenseTexts);
    expect(licenseTextEntries.length).toBeGreaterThan(0);
    for (const [repo, urlStr] of licenseTextEntries) {
      expect(rawCatalog.licenses[repo], `licenseTexts repo ${repo} must exist in licenses`).toBeDefined();
      const parsed = new URL(urlStr);
      expect(parsed.protocol, `licenseTexts[${repo}] must use https:`).toBe("https:");
      expect(parsed.hostname.length, `licenseTexts[${repo}] must have a hostname`).toBeGreaterThan(0);
    }

    // Every notice must be non-empty, non-placeholder, and bound to a licensed repo
    for (const [repo, notice] of Object.entries(rawCatalog.notices)) {
      expect(rawCatalog.licenses[repo], `notices repo ${repo} must exist in licenses`).toBeDefined();
      expect(notice.trim().length).toBeGreaterThan(0);
      expect(PLACEHOLDER_PATTERN.test(notice.trim())).toBe(false);
    }
  });

  it("classifies permissive vs copyleft, community/custom, and non-commercial/research licenses without false permissive labels", () => {
    const byId = new Map(PICKER_MODELS.map((m) => [m.id, m]));

    // Pure permissive models (Apache-2.0 and MIT)
    for (const id of ["llm-jp-3-150m", "hf-qwen3-0.6b", "hf-mistral-7b-instruct-v0.3", "tiny-lm", "hf-bitnet-b1.58-2b-4t"]) {
      const meta = byId.get(id);
      expect(meta, `Expected model ${id} in PICKER_MODELS`).toBeDefined();
      const cls = classifyLicenseBadge(meta?.license ?? "");
      expect(cls).toEqual({
        tier: "permissive",
        commercialUse: "yes",
        redistribution: "permissive",
      });
    }

    // Weak copyleft (MPL-2.0) must NOT be misclassified as permissive
    for (const id of ["firefox-en-ja", "firefox-ja-en", "firefox-ja-en-android"]) {
      const meta = byId.get(id);
      expect(meta, `Expected model ${id} in PICKER_MODELS`).toBeDefined();
      const cls = classifyLicenseBadge(meta?.license ?? "");
      expect(cls.tier).toBe("weak-copyleft");
      expect(cls.tier).not.toBe("permissive");
      expect(cls.redistribution).toBe("copyleft");
    }

    // Custom/community licenses (Gemma, Llama 2/3/3.1/3.2, PLaMo, LFM, Modified MIT) must NOT be permissive
    const communityCases = [
      "hf-gemma-3-1b",
      "hf-llama-3.2-1b-instruct",
      "hf-llama-3.1-8b-instruct",
      "hf-llama-3-youko-8b",
      "hf-elyza-japanese-llama-2-7b-instruct",
      "hf-plamo-3-translate-0.8b",
      "hf-lfm2.5-350m",
      "hf-gpt2",
    ];
    for (const id of communityCases) {
      const meta = byId.get(id);
      expect(meta, `Expected model ${id} in PICKER_MODELS`).toBeDefined();
      const cls = classifyLicenseBadge(meta?.license ?? "");
      expect(cls.tier, `${id} (${meta?.license}) must be community-custom`).toBe("community-custom");
      expect(cls.commercialUse).toBe("conditional");
      expect(cls.redistribution).toBe("conditional");
    }

    // Compound licenses mentioning Apache-2.0 or MIT alongside Gemma/Llama terms must NEVER get permissive labels
    const compoundDerivedIds = [
      "hf-tinyswallow-1.5b-instruct", // Apache 2.0 + Gemma Terms of Use & Prohibited Use Policy
      "hf-deepseek-r1-llama-8b", // MIT derived from Llama 3.1 Community License
      "hf-arrowcanaria-llama-8b-rl", // Llama 3.1 Community License + Gemma Terms of Use
      "hf-llama-3.1-swallow-8b-instruct", // Meta Llama 3.1 Community License + Gemma Terms of Use
    ];
    for (const id of compoundDerivedIds) {
      const meta = byId.get(id);
      expect(meta, `Expected compound-licensed model ${id}`).toBeDefined();
      const cls = classifyLicenseBadge(meta?.license ?? "");
      expect(cls.tier, `${id} must not be falsely labeled permissive`).toBe("community-custom");
      expect(cls.commercialUse).toBe("conditional");
    }

    // Research-only / NonCommercial licenses must flag commercialUse = "no"
    const restrictedIds = [
      "hf-qwen2.5-3b-instruct",
      "hf-qwen2.5-coder-3b-instruct",
      "hf-evollm-jp-v1-7b",
      "hf-sarashina2.1-1b",
    ];
    for (const id of restrictedIds) {
      const meta = byId.get(id);
      expect(meta, `Expected restricted model ${id}`).toBeDefined();
      const cls = classifyLicenseBadge(meta?.license ?? "");
      expect(cls.tier, `${id} (${meta?.license}) must be non-commercial-research`).toBe("non-commercial-research");
      expect(cls.commercialUse).toBe("no");
      expect(cls.redistribution).toBe("restricted");
    }
  });

  it("ensures required attribution notices exist for Google Gemma base repos and PLaMo repos", () => {
    for (const [repo, license] of Object.entries(rawCatalog.licenses)) {
      if (repo.startsWith("google/gemma-") && license === "Gemma Terms of Use") {
        expect(rawCatalog.notices[repo], `Google Gemma repo ${repo} must carry Gemma Terms notice`).toContain(
          "Gemma Terms of Use",
        );
      }
      if (license === "PLaMo Community License") {
        expect(rawCatalog.notices[repo], `PLaMo repo ${repo} must carry "Built with PLaMo" notice`).toBe(
          "Built with PLaMo",
        );
        expect(rawCatalog.licenseTexts[repo], `PLaMo repo ${repo} must link to license text`).toBeDefined();
      }
    }
  });

  it("maps 100% of catalog license strings explicitly with zero unknown/unmapped entries", () => {
    const unknownCatalogLicenses: string[] = [];
    for (const [repo, license] of Object.entries(rawCatalog.licenses)) {
      const cls = classifyLicenseBadge(license);
      if (cls.tier === "unknown") {
        unknownCatalogLicenses.push(`${repo}: ${license}`);
      }
    }
    expect(unknownCatalogLicenses).toEqual([]);

    const unknownPickerLicenses: string[] = [];
    for (const meta of PICKER_MODELS) {
      const cls = classifyLicenseBadge(meta.license);
      if (cls.tier === "unknown") {
        unknownPickerLicenses.push(`${meta.id}: ${meta.license}`);
      }
    }
    expect(unknownPickerLicenses).toEqual([]);

    // Sanity check: unmapped/unknown strings must explicitly resolve to "unknown", never permissive
    for (const synthetic of ["", "   ", "Custom Proprietary License", "CC-BY-NC-4.0", "MIT-like custom terms"]) {
      const cls = classifyLicenseBadge(synthetic);
      expect(cls).toEqual({
        tier: "unknown",
        commercialUse: "unknown",
        redistribution: "unknown",
      });
    }
  });
});
