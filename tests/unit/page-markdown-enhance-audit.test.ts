import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  extractSafeSvgPreview,
  getLoadedShikiLanguages,
  hasFencedCode,
  hasMath,
  highlightCodeToHtml,
  isKatexLoaded,
  MAX_DIAGRAM_PREVIEW_CHARS,
  MAX_ENHANCE_EXPR_CHARS,
  MAX_HIGHLIGHT_CODE_CHARS,
  MAX_MERMAID_PREVIEW_LINES,
  renderMathToHtml,
  SVG_PREVIEW_PURIFY_CONFIG,
  summarizeMermaidDiagram,
} from "../../src/page/markdown-enhance.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const ENHANCE_PATH = resolve(ROOT, "src/page/markdown-enhance.ts");
const DRAW_PATH = resolve(ROOT, "src/page/draw.ts");

function readSource(filePath: string): string {
  return readFileSync(filePath, "utf8");
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/page/markdown-enhance.ts audit (T2041)", () => {
  it("enforces lazy-load boundary for KaTeX, Shiki, DOMPurify, and Mermaid", () => {
    const src = readSource(ENHANCE_PATH);
    const code = stripComments(src);
    const drawSrc = readSource(DRAW_PATH);

    // Every top-level import in markdown-enhance.ts must be type-only.
    const topLevelImports = code.match(/^\s*import\s+[^\n]+/gm) ?? [];
    expect(topLevelImports.length).toBeGreaterThan(0);
    for (const line of topLevelImports) {
      expect(line).toMatch(/^\s*import\s+type\s+/);
    }

    // Dynamic imports gate heavy optional dependencies.
    expect(code).toContain('import("katex")');
    expect(code).toContain('import("katex/dist/katex.min.css")');
    expect(code).toContain('import("shiki/core")');
    expect(code).toContain('import("shiki/engine/javascript")');
    expect(code).toContain('import("./shiki-langs.ts")');
    expect(code).toContain('import("dompurify")');
    // Mermaid uses a lightweight safe text preview without pulling in a mermaid runtime bundle.
    expect(code).not.toMatch(/import\(["']mermaid["']\)/);

    // Caller loads markdown-enhance.ts dynamically, never statically.
    expect(drawSrc).not.toMatch(/^\s*import\s+[^\n]*markdown-enhance\.ts/m);
    expect(drawSrc).toContain('import("./markdown-enhance.ts")');
  });

  it("satisfies strict TypeScript hygiene without unsafe casts or suppressions", () => {
    const src = readSource(ENHANCE_PATH);
    const code = stripComments(src);

    expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(code).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/[a-zA-Z0-9_)\]]!\./);
  });

  it("enforces mobile 375px layout cleanliness and accessibility hooks", () => {
    const src = readSource(ENHANCE_PATH);
    const code = stripComments(src);

    // No hardcoded inline pixel widths; responsive wrappers delegate layout to CSS.
    expect(code).not.toMatch(/\b(?:min-)?width\s*:\s*\d+px/i);
    expect(code).toContain('"katex-block"');
    expect(code).toContain('"katex-inline"');
    expect(code).toContain('"shiki-block"');
    expect(code).toContain('region.setAttribute("role", "region")');
    expect(code).toContain('button.type = "button"');
    expect(code).toContain('button.setAttribute("aria-label", "Copy source")');
    expect(code).toContain("signal.addEventListener(");
  });

  it("sanitizes hostile SVG payloads and enforces strict DOMPurify policy", () => {
    // Policy invariants
    expect(SVG_PREVIEW_PURIFY_CONFIG.USE_PROFILES).toEqual({
      svg: true,
      svgFilters: false,
      html: false,
      mathMl: false,
    });
    expect(SVG_PREVIEW_PURIFY_CONFIG.ALLOW_DATA_ATTR).toBe(false);
    expect(SVG_PREVIEW_PURIFY_CONFIG.ALLOW_ARIA_ATTR).toBe(false);
    expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_TAGS).toContain("script");
    expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_TAGS).toContain("foreignObject");
    expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_TAGS).toContain("use");
    expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_ATTR).toContain("href");
    expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_ATTR).toContain("xlink:href");

    // Nested script bypass, event handler, foreignObject, entity-encoded javascript:, external url()
    const hostile = [
      '<!DOCTYPE svg><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" onload="alert(1)">',
      "<scr<script>ipt>alert(2)</scr</script>ipt>",
      "<foreignObject><body onload=alert(3)>x</body></foreignObject>",
      '<rect width="50" height="50" fill="url(https://evil.example/a#x)" onclick="alert(4)" />',
      '<circle cx="20" cy="20" r="10" fill="&#x6a;avascript:alert(5)" />',
      '<path d="M0 0 L10 10" stroke="#333" clip-path="url(#ok)" />',
      "</svg>",
    ].join("");

    const safe = extractSafeSvgPreview(hostile);
    expect(safe).not.toBeNull();
    expect(safe).not.toMatch(/<script/i);
    expect(safe).not.toMatch(/foreignObject/i);
    expect(safe).not.toMatch(/on(?:load|click)/i);
    expect(safe).not.toMatch(/javascript:/i);
    expect(safe).not.toContain("evil.example");
    expect(safe).toContain('clip-path="url(#ok)"');
    expect(safe).toContain('viewBox="0 0 100 100"');

    // Oversized input rejected by MAX_DIAGRAM_PREVIEW_CHARS
    const oversized = `<svg>${"a".repeat(MAX_DIAGRAM_PREVIEW_CHARS)}</svg>`;
    expect(extractSafeSvgPreview(oversized)).toBeNull();
    expect(extractSafeSvgPreview("<div>not svg</div>")).toBeNull();
  });

  it("summarizes Mermaid diagrams safely with bounded preview lines and type detection", () => {
    const lines = [
      "%% comment line should be skipped for type detection",
      "sequenceDiagram",
      ...Array.from({ length: MAX_MERMAID_PREVIEW_LINES + 5 }, (_, i) => `A->>B: msg ${i} ${"x".repeat(220)}`),
    ].join("\n");

    const summary = summarizeMermaidDiagram(lines);
    expect(summary.diagramType).toBe("sequenceDiagram");
    expect(summary.lineCount).toBe(MAX_MERMAID_PREVIEW_LINES + 7);
    expect(summary.previewLines).toHaveLength(MAX_MERMAID_PREVIEW_LINES);
    expect(summary.previewLines[2]?.endsWith("…")).toBe(true);
    expect(summary.previewLines[2]?.length).toBe(201);

    const unknown = summarizeMermaidDiagram("customUnknown\nA --> B");
    expect(unknown.diagramType).toBe("diagram");
    expect(unknown.lineCount).toBe(2);
  });

  it("detects math/fenced code and lazily renders bounded KaTeX and Shiki output", async () => {
    expect(hasMath("plain text $5 and no closing")).toBe(false);
    expect(hasMath("Euler $e^{i\\pi}+1=0$")).toBe(true);
    expect(hasMath("$$\nx^2 + y^2 = z^2\n$$")).toBe(true);
    expect(hasFencedCode("no code here")).toBe(false);
    expect(hasFencedCode("```ts\nconst x = 1;\n```")).toBe(true);

    // KaTeX trust:false blocks \href{javascript:...} from emitting an <a> or href attribute
    expect(MAX_ENHANCE_EXPR_CHARS).toBe(4096);
    expect(MAX_HIGHLIGHT_CODE_CHARS).toBe(100_000);
    const mathHtml = await renderMathToHtml("\\href{javascript:alert(1)}{click} + x^2", false);
    expect(isKatexLoaded()).toBe(true);
    expect(mathHtml).toContain("katex");
    expect(mathHtml).not.toMatch(/<a\b|\bhref\s*=/i);

    // Shiki alias resolution and unknown language fallback
    const tsHtml = await highlightCodeToHtml("const answer: number = 42;", "ts");
    expect(tsHtml).toContain("shiki");
    expect(getLoadedShikiLanguages().has("typescript")).toBe(true);

    const fallbackHtml = await highlightCodeToHtml("<script>alert(1)</script>", "nonexistent-lang-xyz");
    expect(fallbackHtml).not.toContain("<script>");
    expect(fallbackHtml).toMatch(/(?:&lt;|&#x3c;)script/i);
  });
});
