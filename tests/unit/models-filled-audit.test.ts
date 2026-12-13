import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { filled as filledFromBarrel } from "../../src/models.ts";
import { filled } from "../../src/models/filled.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const FILLED_PATH = resolve(ROOT, "src/models/filled.ts");

function readSource(filePath: string): string {
  return readFileSync(filePath, "utf8");
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/models/filled.ts audit (T2076)", () => {
  it("satisfies strict TypeScript hygiene and zero-dependency purity", () => {
    const src = readSource(FILLED_PATH);
    const code = stripComments(src);

    expect(code).not.toMatch(/^\s*import\s/m);
    expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(code).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/[a-zA-Z0-9_)\]]!\./);
    expect(filledFromBarrel).toBe(filled);
  });

  it("hydrates {date} defaults and all strftime directives accurately", () => {
    const fixedDate = new Date(2026, 2, 5, 7, 8, 9); // Thu Mar 05 2026 07:08:09 local

    expect(filled("Today: {date}", "", fixedDate)).toBe("Today: 2026-03-05");
    expect(filled("Llama3: {date:%d %b %Y}", "", fixedDate)).toBe("Llama3: 05 Mar 2026");
    expect(
      filled("{date:%A, %a %B %y %m/%d %H:%M:%S %% %Z}", "", fixedDate),
    ).toBe("Thursday, Thu March 26 03/05 07:08:09 % %Z");
    // Multiple {date} occurrences in one template are all hydrated.
    expect(filled("{date} / {date:%Y}", "", fixedDate)).toBe("2026-03-05 / 2026");
    // Default today parameter produces a YYYY-MM-DD string.
    expect(filled("{date}", "")).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  });

  it("preserves raw prompt verbatim and prevents replacement-pattern or {date} injection", () => {
    const fixedDate = new Date(2026, 11, 13, 12, 0, 0);
    const trickyPrompt = "Price $$100 $& $` $' $1 and literal {date} and {date:%Y}";
    const out = filled("<|user|>{prompt}<|end|> ({date})", trickyPrompt, fixedDate);
    expect(out).toBe(`<|user|>${trickyPrompt}<|end|> (2026-12-13)`);
  });

  it("matches Python str.isspace() trimming for {prompt:trim} without ReDoS", () => {
    // Strips ASCII control separators (U+001C..U+001F), NEL (U+0085), and Unicode spaces (U+3000)
    const pythonSpaces = "\t\n\r\x1c\x1d\x1e\x1f \x85\u3000hello world\u2000\u202f\x85\x1f ";
    expect(filled("[{prompt:trim}]", pythonSpaces)).toBe("[hello world]");

    // Preserves U+FEFF (BOM), which JS trim() strips but Python str.isspace() does not.
    expect(filled("[{prompt:trim}]", "\ufeffhello\ufeff")).toBe("[\ufeffhello\ufeff]");

    // Whitespace-only input trims to empty string.
    expect(filled("[{prompt:trim}]", " \t\n\x1c\x85\u3000 ")).toBe("[]");

    // Linear-time O(n) scan handles 100,000 interior spaces without backtracking stall.
    const huge = `  a${" ".repeat(100_000)}b  `;
    const started = performance.now();
    const result = filled("{prompt:trim}", huge);
    const elapsedMs = performance.now() - started;
    expect(result).toBe(`a${" ".repeat(100_000)}b`);
    expect(elapsedMs).toBeLessThan(200);
  });
});
