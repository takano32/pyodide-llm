import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_MODEL,
  FORMER_IDS,
  GROUPS,
  MODELS,
  entryOf,
  sourceOf,
  sources,
  writesJapanese,
} from "../../src/models/listed.ts";

const ROOT = process.cwd();
const LISTED_PATH = join(ROOT, "src/models/listed.ts");

function stripCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``");
}

describe("T2079: src/models/listed.ts audit (catalog integrity, duplicate-free IDs, strict TS)", () => {
  it("enforces strict TypeScript compliance with zero unsafe casts or suppressions", () => {
    const src = readFileSync(LISTED_PATH, "utf8");
    const codeOnly = stripCommentsAndStrings(src);

    expect(codeOnly).not.toMatch(/\bany\b/);
    expect(src).not.toContain("@ts-ignore");
    expect(src).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+[A-Za-z_{[]/);
    expect(codeOnly).not.toMatch(/\w+!\s*[.;,)\]]/);
  });

  it("ensures MODELS has strictly unique, non-empty IDs, valid groups, and a listed DEFAULT_MODEL", () => {
    expect(MODELS.length).toBeGreaterThan(0);
    const groupKeys = Object.keys(GROUPS);
    expect(groupKeys.length).toBeGreaterThan(0);

    const groupSet = new Set<string>(groupKeys);
    const seenIds = new Set<string>();

    for (const entry of MODELS) {
      expect(entry.id.trim().length).toBeGreaterThan(0);
      expect(entry.name.trim().length).toBeGreaterThan(0);
      expect(seenIds.has(entry.id), `Duplicate model id: ${entry.id}`).toBe(false);
      seenIds.add(entry.id);
      if (entry.group !== undefined) {
        expect(groupSet.has(entry.group), `Model ${entry.id} has unlisted group "${entry.group}"`).toBe(true);
      }
    }

    expect(seenIds.has(DEFAULT_MODEL.id)).toBe(true);
    expect(entryOf(DEFAULT_MODEL.id)).toBe(DEFAULT_MODEL);
  });

  it("resolves active IDs, FORMER_IDS aliases, and missing/nullish inputs safely via entryOf", () => {
    const activeIds = new Set(MODELS.map((m) => m.id));

    for (const [formerId, targetId] of Object.entries(FORMER_IDS)) {
      expect(activeIds.has(formerId), `Former id "${formerId}" should not shadow an active model id`).toBe(false);
      expect(activeIds.has(targetId), `Former id "${formerId}" points to missing target "${targetId}"`).toBe(true);
      const resolved = entryOf(formerId);
      expect(resolved?.id).toBe(targetId);
    }

    expect(entryOf(null)).toBeUndefined();
    expect(entryOf(undefined)).toBeUndefined();
    expect(entryOf("")).toBeUndefined();
    expect(entryOf("__nonexistent_model_id__")).toBeUndefined();
  });

  it("filters Japanese-capable entries via writesJapanese cleanly", () => {
    const jaModels = MODELS.filter(writesJapanese);
    expect(jaModels.length).toBeGreaterThan(0);
    for (const m of jaModels) {
      expect(m.japanese).toBe(true);
    }
    expect(writesJapanese({ japanese: true })).toBe(true);
    expect(writesJapanese({ japanese: false })).toBe(false);
  });

  it("deduplicates source repositories and attaches licenses in sources() / sourceOf()", () => {
    for (const entry of MODELS) {
      const repo = sourceOf(entry);
      expect(typeof repo).toBe("string");
      expect(repo ? repo.trim().length : 0).toBeGreaterThan(0);
    }

    const allSources = sources();
    expect(allSources.length).toBeGreaterThan(0);

    const seenRepos = new Set<string>();
    for (const s of allSources) {
      expect(seenRepos.has(s.repo), `Duplicate repo in sources(): ${s.repo}`).toBe(false);
      seenRepos.add(s.repo);
      expect(s.names.length).toBeGreaterThan(0);
      expect(typeof s.license, `Missing license for repo ${s.repo}`).toBe("string");
      expect(s.license.trim().length, `Empty license for repo ${s.repo}`).toBeGreaterThan(0);
    }

    expect(sources([])).toEqual([]);
  });
});
