// T2599: Audit test for `docs/notes/adding/new-model-pr-checklist.md` —
// verifies required checklist coverage (conversion, PPL/sanity, license/URL, size/memory,
// catalog build/contracts/types/dist-check) and checks that every referenced repository
// file path, npm script, and catalog schema field actually exists.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const CHECKLIST_PATH = path.resolve(ROOT, "docs/notes/adding/new-model-pr-checklist.md");
const PACKAGE_JSON_PATH = path.resolve(ROOT, "package.json");
const SCHEMA_JSON_PATH = path.resolve(ROOT, "catalog/schema.json");

const REPO_PATH_PATTERN =
  /(?:^|[\s(`"'[])((?:catalog|docs|scripts|src|tests)\/[A-Za-z0-9._/-]+\.(?:json|md|py|ts|sh)|README\.md|Makefile|package\.json)(?=$|[\s)`"',:;\]])/gm;

const NPM_RUN_PATTERN = /\bnpm run ([A-Za-z0-9:_-]+)\b/g;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readChecklist(): string {
  return fs.readFileSync(CHECKLIST_PATH, "utf8");
}

function extractReferencedPaths(markdown: string): string[] {
  const found = new Set<string>();
  for (const match of markdown.matchAll(REPO_PATH_PATTERN)) {
    const candidate = match[1];
    if (candidate && !candidate.includes("*")) {
      found.add(candidate);
    }
  }
  return [...found].sort();
}

function extractNpmScripts(markdown: string): string[] {
  const found = new Set<string>();
  for (const match of markdown.matchAll(NPM_RUN_PATTERN)) {
    const name = match[1];
    if (name) {
      found.add(name);
    }
  }
  return [...found].sort();
}

function collectSchemaPropertyKeys(node: unknown, out: Set<string>): void {
  if (!isRecord(node)) return;
  if (isRecord(node.properties)) {
    for (const key of Object.keys(node.properties)) {
      out.add(key);
    }
  }
  for (const value of Object.values(node)) {
    if (Array.isArray(value)) {
      for (const item of value) {
        collectSchemaPropertyKeys(item, out);
      }
    } else if (isRecord(value)) {
      collectSchemaPropertyKeys(value, out);
    }
  }
}

describe("T2599: new-model PR checklist & automated verification guide audit", () => {
  it("exists and covers conversion, PPL/sanity, license/URL, size/memory, and build/contracts/dist-check", () => {
    expect(fs.existsSync(CHECKLIST_PATH)).toBe(true);
    const content = readChecklist();
    expect(content.trim().length).toBeGreaterThan(500);

    // Markdown checklist items are present
    const checkboxes = content.match(/^- \[ \] /gm) ?? [];
    expect(checkboxes.length).toBeGreaterThanOrEqual(12);

    // Section 1: conversion recipe & schema
    expect(content).toContain("Conversion Recipe");
    expect(content).toContain("catalog/models.json");
    expect(content).toContain("catalog/schema.json");
    expect(content).toContain("tests/eval/gguf_check.py");
    expect(content).toContain("tests/eval/format_check.py");
    expect(content).toContain("tests/contracts/bos-check.ts");

    // Section 2: PPL / accuracy / sanity check
    expect(content).toContain("PPL");
    expect(content).toContain("tests/eval/perplexity.py");
    expect(content).toContain("tests/eval/quant_quality.py");
    expect(content).toContain("tests/runtime/start_check.py");
    expect(content).toContain("tests/runtime/answers.ts");

    // Section 3: license & URL verification
    expect(content).toContain("License");
    expect(content).toContain("src/models/licenses.ts");
    expect(content).toContain("scripts/check_hf_links.py");
    expect(content).toContain("40 桁");

    // Section 4: file size & memory tier
    expect(content).toContain("File Size & Memory Tier");
    expect(content).toContain("tests/runtime/quant_sizes.py");
    expect(content).toContain("src/models/memory.ts");
    expect(content).toContain("src/models/picker-meta.ts");
    expect(content).toContain("tests/contracts/sizes-check.ts");

    // Section 5: catalog build / contracts / types / dist-check
    expect(content).toContain("scripts/verify_catalog.py");
    expect(content).toContain("scripts/build_catalog_split.py");
    expect(content).toContain("tests/checks/dist-check.ts");
    expect(content).toContain("npm run codegen");
    expect(content).toContain("npm run types");
    expect(content).toContain("npm run contracts");
  });

  it("verifies every repository file path referenced in the checklist exists on disk", () => {
    const content = readChecklist();
    const paths = extractReferencedPaths(content);
    expect(paths.length).toBeGreaterThanOrEqual(20);

    const missing = paths.filter((relPath) => !fs.existsSync(path.resolve(ROOT, relPath)));
    expect(missing).toEqual([]);
  });

  it("verifies every npm run script referenced in the checklist exists in package.json", () => {
    const content = readChecklist();
    const referencedScripts = extractNpmScripts(content);
    expect(referencedScripts.length).toBeGreaterThanOrEqual(6);

    const parsed: unknown = JSON.parse(fs.readFileSync(PACKAGE_JSON_PATH, "utf8"));
    expect(isRecord(parsed) && isRecord(parsed.scripts)).toBe(true);
    if (!isRecord(parsed) || !isRecord(parsed.scripts)) return;

    const missingScripts = referencedScripts.filter((name) => typeof parsed.scripts[name] !== "string");
    expect(missingScripts).toEqual([]);
  });

  it("verifies catalog schema fields cited in the checklist exist in catalog/schema.json", () => {
    const content = readChecklist();
    const parsed: unknown = JSON.parse(fs.readFileSync(SCHEMA_JSON_PATH, "utf8"));
    const schemaKeys = new Set<string>();
    collectSchemaPropertyKeys(parsed, schemaKeys);

    const citedFields = [
      "id",
      "name",
      "note",
      "japanese",
      "options",
      "generation",
      "prompt",
      "placeholder",
      "family",
      "architecture",
      "params_b",
      "context_length",
      "hf",
      "download",
      "converted",
      "loaded",
      "conversion",
      "thinks",
      "licenses",
      "notices",
      "licenseTexts",
    ];

    for (const field of citedFields) {
      expect(content).toContain(`\`${field}\``);
      expect(schemaKeys.has(field)).toBe(true);
    }
  });
});
