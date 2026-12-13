import { readdirSync, readFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = resolve(__dirname, "../..");
const SRC_DIR = join(ROOT, "src");

interface AllowlistEntry {
  readonly file: string;
  readonly method: "log" | "debug";
  readonly expectedSnippet: string;
  readonly maxOccurrences: number;
  readonly rationale: string;
}

const CONSOLE_LOG_DEBUG_ALLOWLIST: readonly AllowlistEntry[] = [
  {
    file: "src/page/receiver.ts",
    method: "log",
    expectedSnippet: "console.log(markdown);",
    maxOccurrences: 1,
    rationale: "Intentional benchmark Markdown report output in heardBench for ?benchmark runs",
  },
  {
    file: "src/runtime/worker/runtime.ts",
    method: "debug",
    expectedSnippet: 'console.debug("dropRemovedParts:", error);',
    maxOccurrences: 1,
    rationale: "Best-effort retired Cache Storage cleanup diagnostic in dropRemovedParts",
  },
] as const;

interface ConsoleMatch {
  readonly file: string;
  readonly line: number;
  readonly method: string;
  readonly text: string;
}

function collectSourceFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const fullPath = join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(fullPath));
    } else if (entry.isFile() && (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx"))) {
      results.push(fullPath);
    }
  }
  return results.sort();
}

function stripCommentsPreservingLines(source: string): string {
  let out = "";
  let i = 0;
  const len = source.length;
  let quote: '"' | "'" | "`" | null = null;

  while (i < len) {
    const ch = source[i];
    const next = i + 1 < len ? source[i + 1] : "";

    if (quote !== null) {
      out += ch;
      if (ch === "\\" && i + 1 < len) {
        out += next;
        i += 2;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      i += 1;
      continue;
    }

    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      out += ch;
      i += 1;
      continue;
    }

    if (ch === "/" && next === "/") {
      while (i < len && source[i] !== "\n") {
        i += 1;
      }
      continue;
    }

    if (ch === "/" && next === "*") {
      i += 2;
      while (i < len) {
        if (source[i] === "*" && i + 1 < len && source[i + 1] === "/") {
          i += 2;
          break;
        }
        if (source[i] === "\n") {
          out += "\n";
        }
        i += 1;
      }
      continue;
    }

    out += ch;
    i += 1;
  }

  return out;
}

function scanPattern(files: readonly string[], pattern: RegExp): ConsoleMatch[] {
  const matches: ConsoleMatch[] = [];
  for (const absPath of files) {
    const relPath = relative(ROOT, absPath).split("\\").join("/");
    const raw = readFileSync(absPath, "utf8");
    const stripped = stripCommentsPreservingLines(raw);
    const lines = stripped.split("\n");
    for (let idx = 0; idx < lines.length; idx += 1) {
      const lineText = lines[idx] ?? "";
      const match = pattern.exec(lineText);
      if (match) {
        matches.push({
          file: relPath,
          line: idx + 1,
          method: match[1] ?? match[0],
          text: lineText.trim(),
        });
      }
    }
  }
  return matches;
}

describe("T2200: src/ production console.log / console.debug & diagnostic logging audit", () => {
  const sourceFiles = collectSourceFiles(SRC_DIR);

  it("scans a full TypeScript/TSX source tree under src/", () => {
    expect(sourceFiles.length).toBeGreaterThan(100);
  });

  it("contains zero unallowlisted console.log or console.debug calls in src/", () => {
    const dotMatches = scanPattern(sourceFiles, /\bconsole\.(log|debug)\s*\(/);
    const bracketMatches = scanPattern(sourceFiles, /\bconsole\[\s*["'`](log|debug)["'`]\s*\]/);
    expect(bracketMatches).toEqual([]);

    const unallowlisted: ConsoleMatch[] = [];
    for (const hit of dotMatches) {
      const allowed = CONSOLE_LOG_DEBUG_ALLOWLIST.find(
        (entry) =>
          entry.file === hit.file &&
          entry.method === hit.method &&
          hit.text.includes(entry.expectedSnippet),
      );
      if (!allowed) {
        unallowlisted.push(hit);
      }
    }

    expect(unallowlisted).toEqual([]);
  });

  it("keeps allowlisted console.log/console.debug sites accurate and bounded", () => {
    const dotMatches = scanPattern(sourceFiles, /\bconsole\.(log|debug)\s*\(/);

    for (const entry of CONSOLE_LOG_DEBUG_ALLOWLIST) {
      const fileHits = dotMatches.filter(
        (hit) => hit.file === entry.file && hit.method === entry.method,
      );
      expect(fileHits.length).toBeGreaterThanOrEqual(1);
      expect(fileHits.length).toBeLessThanOrEqual(entry.maxOccurrences);
      expect(fileHits.some((hit) => hit.text.includes(entry.expectedSnippet))).toBe(true);
    }

    expect(dotMatches.length).toBe(CONSOLE_LOG_DEBUG_ALLOWLIST.length);
  });

  it("enforces diagnostic logging discipline with no debugger statements or noisy debug helpers", () => {
    const debuggerHits = scanPattern(sourceFiles, /\bdebugger\b/);
    expect(debuggerHits).toEqual([]);

    const noisyConsoleHits = scanPattern(
      sourceFiles,
      /\bconsole\.(trace|table|dir|group|groupCollapsed|groupEnd|time|timeEnd)\s*\(/,
    );
    expect(noisyConsoleHits).toEqual([]);

    const emptyDiagnosticHits = scanPattern(sourceFiles, /\bconsole\.(warn|error|info)\s*\(\s*\)/);
    expect(emptyDiagnosticHits).toEqual([]);

    const structuredDiagnostics = scanPattern(sourceFiles, /\bconsole\.(warn|error|info)\s*\(/);
    expect(structuredDiagnostics.length).toBeGreaterThan(0);
  });
});
