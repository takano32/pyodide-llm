import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const REPO_ROOT = resolve(__dirname, "..", "..");
const HTML_TARGETS = [
  "index.html",
  "benchmark/index.html",
  "decide/index.html",
] as const;

interface TabIndexMatch {
  readonly file: string;
  readonly line: number;
  readonly raw: string;
  readonly value: number;
}

function collectSourceFiles(dir: string): string[] {
  const results: string[] = [];
  const entries = readdirSync(dir).sort();
  for (const entry of entries) {
    const full = join(dir, entry);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      results.push(...collectSourceFiles(full));
    } else if (entry.endsWith(".ts") || entry.endsWith(".tsx")) {
      results.push(full);
    }
  }
  return results;
}

function getAllAuditFiles(): string[] {
  const htmlFiles = HTML_TARGETS.map((rel) => join(REPO_ROOT, rel));
  const pageFiles = collectSourceFiles(join(REPO_ROOT, "src", "page"));
  return [...htmlFiles, ...pageFiles];
}

function lineNumberAt(content: string, index: number): number {
  let line = 1;
  for (let i = 0; i < index; i += 1) {
    if (content.charCodeAt(i) === 10) {
      line += 1;
    }
  }
  return line;
}

function extractTabIndexAssignments(
  filePath: string,
  content: string,
): TabIndexMatch[] {
  const rel = relative(REPO_ROOT, filePath);
  const matches: TabIndexMatch[] = [];

  // 1. HTML / JSX attributes: tabindex="-1", tabindex='0', tabindex=1 (excluding CSS [tabindex=...])
  const attrRe = /(?<!\[)\btabindex\s*=\s*(?:"([^"]*)"|'([^']*)'|(-?\d+))/gi;
  for (const m of content.matchAll(attrRe)) {
    const rawVal = m[1] ?? m[2] ?? m[3] ?? "";
    const parsed = Number.parseInt(rawVal.trim(), 10);
    matches.push({
      file: rel,
      line: lineNumberAt(content, m.index ?? 0),
      raw: m[0],
      value: parsed,
    });
  }

  // 2. JSX numeric expression: tabIndex={-1} or tabIndex={0}
  const jsxExprRe = /\btabIndex\s*=\s*\{\s*(-?\d+)\s*\}/g;
  for (const m of content.matchAll(jsxExprRe)) {
    const rawVal = m[1] ?? "";
    matches.push({
      file: rel,
      line: lineNumberAt(content, m.index ?? 0),
      raw: m[0],
      value: Number.parseInt(rawVal, 10),
    });
  }

  // 3. DOM property assignment: .tabIndex = 0 / .tabIndex = -1
  const propAssignRe = /\.tabIndex\s*=\s*(-?\d+)/g;
  for (const m of content.matchAll(propAssignRe)) {
    const rawVal = m[1] ?? "";
    matches.push({
      file: rel,
      line: lineNumberAt(content, m.index ?? 0),
      raw: m[0],
      value: Number.parseInt(rawVal, 10),
    });
  }

  // 4. setAttribute("tabindex", "-1")
  const setAttrRe =
    /\.setAttribute\(\s*["']tabindex["']\s*,\s*["']([^"']*)["']\s*\)/gi;
  for (const m of content.matchAll(setAttrRe)) {
    const rawVal = m[1] ?? "";
    matches.push({
      file: rel,
      line: lineNumberAt(content, m.index ?? 0),
      raw: m[0],
      value: Number.parseInt(rawVal.trim(), 10),
    });
  }

  return matches;
}

function findElementOpeningTagById(html: string, id: string): string | null {
  const escaped = id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(`<[^>]*\\bid="${escaped}"[^>]*>`, "i");
  const match = html.match(re);
  return match ? match[0] : null;
}

describe("T2895 keyboard focus order and tabindex audit", () => {
  it("contains zero positive tabindex values (> 0) across HTML templates and src/page", () => {
    const files = getAllAuditFiles();
    expect(files.length).toBeGreaterThan(HTML_TARGETS.length);

    const allMatches: TabIndexMatch[] = [];
    for (const file of files) {
      const content = readFileSync(file, "utf8");
      allMatches.push(...extractTabIndexAssignments(file, content));
    }

    const positive = allMatches.filter((m) => m.value > 0);
    expect(positive).toEqual([]);
  });

  it("restricts all explicit tabindex / tabIndex values to -1 or 0", () => {
    const files = getAllAuditFiles();
    const allMatches: TabIndexMatch[] = [];
    for (const file of files) {
      const content = readFileSync(file, "utf8");
      allMatches.push(...extractTabIndexAssignments(file, content));
    }

    expect(allMatches.length).toBeGreaterThan(0);
    const invalid = allMatches.filter(
      (m) => Number.isNaN(m.value) || (m.value !== -1 && m.value !== 0),
    );
    expect(invalid).toEqual([]);
  });

  it("keeps primary interactive controls and landmarks keyboard-reachable in index.html", () => {
    const html = readFileSync(join(REPO_ROOT, "index.html"), "utf8");

    expect(html).toMatch(/<header\b/i);
    expect(html).toMatch(/<main\b[^>]*\bid="chat"/i);
    expect(html).toMatch(/<footer\b/i);
    expect(html).toMatch(/<form\b[^>]*\bid="composer"/i);

    const primaryControlIds = [
      "model",
      "local-folder-btn",
      "settings-open",
      "attach-open",
      "prompt",
      "run",
    ];
    for (const id of primaryControlIds) {
      const tag = findElementOpeningTagById(html, id);
      expect(tag, `expected element #${id} in index.html`).not.toBeNull();
      if (tag !== null) {
        expect(tag).not.toMatch(/tabindex\s*=\s*["']?-1["']?/i);
        expect(tag).not.toMatch(/aria-hidden\s*=\s*["']true["']/i);
      }
    }

    // Hidden camera file input must remain excluded from tab order
    const cameraInput = findElementOpeningTagById(html, "image-camera-file");
    expect(cameraInput).not.toBeNull();
    if (cameraInput !== null) {
      expect(cameraInput).toMatch(/aria-hidden="true"/i);
      expect(cameraInput).toMatch(/tabindex="-1"/i);
    }
  });

  it("keeps landmarks and primary controls keyboard-reachable in benchmark and decide pages", () => {
    const benchHtml = readFileSync(
      join(REPO_ROOT, "benchmark/index.html"),
      "utf8",
    );
    expect(benchHtml).toMatch(/<header\b/i);
    expect(benchHtml).toMatch(/<main\b/i);

    for (const id of ["run-quick", "run-all", "model", "size"]) {
      const tag = findElementOpeningTagById(benchHtml, id);
      expect(
        tag,
        `expected element #${id} in benchmark/index.html`,
      ).not.toBeNull();
      if (tag !== null) {
        expect(tag).not.toMatch(/tabindex\s*=\s*["']?-1["']?/i);
        expect(tag).not.toMatch(/aria-hidden\s*=\s*["']true["']/i);
      }
    }

    const decideHtml = readFileSync(
      join(REPO_ROOT, "decide/index.html"),
      "utf8",
    );
    expect(decideHtml).toMatch(/<header\b/i);
    expect(decideHtml).toMatch(/<nav\b[^>]*aria-label="Primary navigation"/i);
    expect(decideHtml).toMatch(/<main\b[^>]*\bid="decide-root"/i);
  });

  it("excludes tabindex=-1 elements in modal focus-trap selectors", () => {
    const shortcutsSrc = readFileSync(
      join(REPO_ROOT, "src/page/shortcuts.ts"),
      "utf8",
    );
    const pickerSrc = readFileSync(
      join(REPO_ROOT, "src/page/components/ModelPicker.tsx"),
      "utf8",
    );

    expect(shortcutsSrc).toContain('[tabindex]:not([tabindex="-1"])');
    expect(pickerSrc).toContain('[tabindex]:not([tabindex="-1"])');
    expect(pickerSrc).toContain("tabIndex={-1}");
  });
});
