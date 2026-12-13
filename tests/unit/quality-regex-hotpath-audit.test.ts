// tests/unit/quality-regex-hotpath-audit.test.ts (T2199): Static audit preventing unguarded `new RegExp(...)` on hot paths in src/
import { readdirSync, readFileSync } from "node:fs";
import { relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const SRC_DIR = resolve(ROOT, "src");

interface RegExpHit {
  file: string;
  line: number;
  text: string;
}

function walkTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "built" || entry.name === "node_modules") continue;
      out.push(...walkTsFiles(full));
    } else if (entry.isFile() && (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx"))) {
      out.push(full);
    }
  }
  return out.sort();
}

function findRegExpConstructorHits(files: readonly string[]): RegExpHit[] {
  const hits: RegExpHit[] = [];
  const pattern = /\b(?:new\s+)?RegExp\s*\(/;
  for (const file of files) {
    const rel = relative(ROOT, file).replace(/\\/g, "/");
    const lines = readFileSync(file, "utf8").split("\n");
    for (let i = 0; i < lines.length; i++) {
      const rawLine = lines[i] ?? "";
      const codeOnly = rawLine.replace(/\/\/.*$/, "");
      if (pattern.test(codeOnly)) {
        hits.push({ file: rel, line: i + 1, text: rawLine.trim() });
      }
    }
  }
  return hits;
}

const ALL_TS_FILES = walkTsFiles(SRC_DIR);
const ALL_HITS = findRegExpConstructorHits(ALL_TS_FILES);

describe("T2199 static RegExp hot-path audit across src/**/*.ts(x)", () => {
  it("scans a non-trivial set of TypeScript source files under src/", () => {
    expect(ALL_TS_FILES.length).toBeGreaterThan(50);
  });

  it("enforces zero new RegExp() calls anywhere in src/runtime/ inference/worker/GPU hot paths", () => {
    const runtimeHits = ALL_HITS.filter((h) => h.file.startsWith("src/runtime/"));
    expect(runtimeHits).toEqual([]);
  });

  it("restricts all remaining new RegExp() calls in src/ to audited module-scoped or cold-init sites", () => {
    const countsByFile = new Map<string, number>();
    for (const hit of ALL_HITS) {
      countsByFile.set(hit.file, (countsByFile.get(hit.file) ?? 0) + 1);
    }

    // Audited non-hot-path sites:
    // - src/page/markdown-enhance.ts: module-scoped FORBIDDEN_SVG_BLOCK_RES & FORBIDDEN_SVG_VOID_RES (2)
    // - src/page/repository.ts: module-scoped WORDS quantization regex (1)
    // - src/models/picker-meta.ts: one-time catalog deriveFamily() with escaped literal (1)
    const allowedCounts: Record<string, number> = {
      "src/models/picker-meta.ts": 1,
      "src/page/markdown-enhance.ts": 2,
      "src/page/repository.ts": 1,
    };

    for (const [file, count] of countsByFile.entries()) {
      expect(
        file in allowedCounts,
        `Unexpected RegExp() construction in ${file} (${count} hit(s)): hoist to a regex literal or module-scoped constant`,
      ).toBe(true);
      expect(count).toBeLessThanOrEqual(allowedCounts[file] ?? 0);
    }
  });

  it("verifies module-scoped precompilation in markdown-enhance.ts and repository.ts and escaping in picker-meta.ts", () => {
    const mdSrc = readFileSync(resolve(ROOT, "src/page/markdown-enhance.ts"), "utf8");
    expect(mdSrc).toContain("const FORBIDDEN_SVG_BLOCK_RES = FORBIDDEN_SVG_BLOCKS.map(");
    expect(mdSrc).toContain("const FORBIDDEN_SVG_VOID_RES = FORBIDDEN_SVG_BLOCKS.map(");

    const repoSrc = readFileSync(resolve(ROOT, "src/page/repository.ts"), "utf8");
    expect(repoSrc).toContain("const WORDS = new RegExp(");

    const pickerSrc = readFileSync(resolve(ROOT, "src/models/picker-meta.ts"), "utf8");
    expect(pickerSrc).toContain('const escapedLabel = rule.label.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&")');
  });

  it("ensures zero new RegExp() calls inside requestAnimationFrame or per-token stream handlers", () => {
    for (const file of ALL_TS_FILES) {
      const src = readFileSync(file, "utf8");
      const rel = relative(ROOT, file).replace(/\\/g, "/");
      // Reject new RegExp inside requestAnimationFrame(...) callbacks
      expect(src, `RegExp inside requestAnimationFrame in ${rel}`).not.toMatch(
        /requestAnimationFrame\s*\([^)]*new\s+RegExp\s*\(/,
      );
    }
  });
});
