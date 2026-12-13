// T1998: Automated kernel-test coverage matrix and deduplication contract across
// kernels/**/*.ts, tests/kernels/, tests/kernels-browser/, tests/unit/kernels-*.test.ts,
// and src/runtime/built/*.wasm.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const KERNELS_DIR = path.resolve(ROOT, "kernels");
const TESTS_KERNELS_DIR = path.resolve(ROOT, "tests/kernels");
const TESTS_KERNELS_BROWSER_DIR = path.resolve(ROOT, "tests/kernels-browser");
const TESTS_UNIT_DIR = path.resolve(ROOT, "tests/unit");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");

function walkFiles(dir: string, predicate: (filePath: string) => boolean): string[] {
  if (!fs.existsSync(dir)) return [];
  const results: string[] = [];
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full, predicate));
    } else if (entry.isFile() && predicate(full)) {
      results.push(full);
    }
  }
  return results.sort();
}

function toRelPosix(absPath: string): string {
  return path.relative(ROOT, absPath).split(path.sep).join("/");
}

function extractExportedSymbols(source: string): string[] {
  const symbols = new Set<string>();
  const declRe = /export\s+(?:function|const|let|type|interface|class)\s+([A-Za-z0-9_]+)/g;
  for (const match of source.matchAll(declRe)) {
    if (match[1]) symbols.add(match[1]);
  }
  const reExportRe = /export\s*\{([^}]+)\}/g;
  for (const match of source.matchAll(reExportRe)) {
    const body = match[1] ?? "";
    for (const part of body.split(",")) {
      const cleaned = part.trim().split(/\s+as\s+/).pop()?.trim();
      if (cleaned && /^[A-Za-z0-9_]+$/.test(cleaned)) {
        symbols.add(cleaned);
      }
    }
  }
  return Array.from(symbols).sort();
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function loadCorpus(files: string[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const file of files) {
    map.set(toRelPosix(file), fs.readFileSync(file, "utf8"));
  }
  return map;
}

const KERNEL_SOURCES = walkFiles(KERNELS_DIR, (f) => f.endsWith(".ts"));
const KERNEL_CHECK_FILES = walkFiles(TESTS_KERNELS_DIR, (f) => f.endsWith(".ts") || f.endsWith(".py"));
const KERNEL_BROWSER_FILES = walkFiles(TESTS_KERNELS_BROWSER_DIR, (f) => f.endsWith(".ts"));
const KERNEL_UNIT_FILES = walkFiles(TESTS_UNIT_DIR, (f) => {
  const base = path.basename(f);
  return base.startsWith("kernels-") && base.endsWith(".test.ts") && base !== "kernels-test-coverage-matrix.test.ts";
});
const ALL_UNIT_FILES = walkFiles(TESTS_UNIT_DIR, (f) => {
  const base = path.basename(f);
  return base.endsWith(".test.ts") && base !== "kernels-test-coverage-matrix.test.ts";
});

const TEST_CORPUS = loadCorpus([...KERNEL_CHECK_FILES, ...KERNEL_BROWSER_FILES, ...ALL_UNIT_FILES]);

describe("Kernel source-to-test coverage matrix (T1998)", () => {
  it("covers 100% of AssemblyScript files in kernels/**/*.ts across kernel test suites", () => {
    expect(KERNEL_SOURCES.length).toBeGreaterThanOrEqual(25);
    expect(KERNEL_CHECK_FILES.length).toBeGreaterThan(0);
    expect(KERNEL_BROWSER_FILES.length).toBeGreaterThan(0);
    expect(KERNEL_UNIT_FILES.length).toBeGreaterThan(0);

    const uncovered: string[] = [];
    for (const absPath of KERNEL_SOURCES) {
      const rel = toRelPosix(absPath);
      const base = path.basename(absPath);
      const src = fs.readFileSync(absPath, "utf8");
      const exportsList = extractExportedSymbols(src);
      const symbolRegexes = exportsList.map((sym) => new RegExp(`\\b${escapeRegExp(sym)}\\b`));

      let covered = false;
      for (const content of TEST_CORPUS.values()) {
        if (content.includes(rel) || content.includes(base)) {
          covered = true;
          break;
        }
        if (symbolRegexes.some((re) => re.test(content))) {
          covered = true;
          break;
        }
      }
      if (!covered) uncovered.push(rel);
    }

    expect(uncovered, `Uncovered kernel sources: ${uncovered.join(", ")}`).toEqual([]);
  });

  it("covers all top-level WASM entry-point barrels and their exported ceiling/block functions", () => {
    const entryPoints = [
      "kernels/kernel.ts",
      "kernels/kernel_relaxed.ts",
      "kernels/blocks.ts",
      "kernels/blocks_relaxed.ts",
      "kernels/ceilings.ts",
      "kernels/ceilings_relaxed.ts",
    ] as const;

    const allTestText = Array.from(TEST_CORPUS.values()).join("\n");
    for (const rel of entryPoints) {
      const abs = path.resolve(ROOT, rel);
      expect(fs.existsSync(abs), `${rel} must exist`).toBe(true);
      const symbols = extractExportedSymbols(fs.readFileSync(abs, "utf8"));
      expect(symbols.length, `${rel} must export symbols`).toBeGreaterThan(0);
      const missingSymbols = symbols.filter((sym) => !new RegExp(`\\b${escapeRegExp(sym)}\\b`).test(allTestText));
      expect(missingSymbols, `${rel} untested exports: ${missingSymbols.join(", ")}`).toEqual([]);
    }
  });
});

describe("Kernel test deduplication and suite hygiene (T1998)", () => {
  it("has zero overlapping basenames between tests/kernels/ and tests/kernels-browser/", () => {
    const kernelBasenames = new Set(KERNEL_CHECK_FILES.map((f) => path.basename(f)));
    const overlaps = KERNEL_BROWSER_FILES.map((f) => path.basename(f)).filter((name) => kernelBasenames.has(name));
    expect(overlaps).toEqual([]);
  });

  it("has zero duplicate it() test titles within any tests/unit/kernels-*.test.ts file", () => {
    const duplicates: string[] = [];
    for (const file of KERNEL_UNIT_FILES) {
      const rel = toRelPosix(file);
      const text = fs.readFileSync(file, "utf8");
      const seen = new Set<string>();
      for (const match of text.matchAll(/\bit\s*\(\s*(["'])(.*?)\1/g)) {
        const title = match[2] ?? "";
        if (seen.has(title)) {
          duplicates.push(`${rel}: ${title}`);
        }
        seen.add(title);
      }
    }
    expect(duplicates).toEqual([]);
  });

  it("covers every built .wasm artifact family in src/runtime/built/ within kernel test suites", () => {
    const wasmFiles = walkFiles(BUILT_DIR, (f) => f.endsWith(".wasm")).map((f) => path.basename(f));
    expect(wasmFiles.length).toBeGreaterThanOrEqual(12);

    const kernelSuiteCorpus = loadCorpus([...KERNEL_CHECK_FILES, ...KERNEL_BROWSER_FILES, ...KERNEL_UNIT_FILES]);
    const combined = Array.from(kernelSuiteCorpus.values()).join("\n");
    const uncoveredWasms = wasmFiles.filter((name) => !combined.includes(name));
    expect(uncoveredWasms, `Built .wasm files not referenced in kernel tests: ${uncoveredWasms.join(", ")}`).toEqual(
      [],
    );
  });
});
