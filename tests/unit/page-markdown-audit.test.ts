import { readFileSync } from "node:fs";
import { join } from "node:path";
import * as markedModule from "marked";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  MARKDOWN_PURIFY_CONFIG,
  markdownBroke,
  markdownOf,
  markedFor,
  wrapResponsiveTables,
} from "../../src/page/markdown.ts";

const ROOT = process.cwd();
const MARKDOWN_PATH = join(ROOT, "src/page/markdown.ts");

function stripCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``");
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("T2042: src/page/markdown.ts audit (XSS, mobile 375px, lazy-boundary, a11y, i18n, strict TS)", () => {
  it("enforces strict TypeScript compliance and dynamic-import lazy-load boundary", () => {
    const src = readFileSync(MARKDOWN_PATH, "utf8");
    const codeOnly = stripCommentsAndStrings(src);

    // Strict TypeScript guardrails: zero any, @ts-ignore/@ts-expect-error, or `as` casts
    expect(codeOnly).not.toMatch(/\bany\b/);
    expect(src).not.toContain("@ts-ignore");
    expect(src).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+[A-Za-z_{[]/);

    // Lazy-load boundary: only `import type` at top-level; runtime imports are dynamic inside markdownWanted()
    const staticImports = [...src.matchAll(/^import\s+(?!type\b).+$/gm)];
    expect(staticImports).toEqual([]);
    expect(src).toContain('import("marked")');
    expect(src).toContain('import("dompurify")');
    expect(src).toContain("RETURN_DOM_FRAGMENT: true");
  });

  it("enforces strict DOMPurify allowlist/denylist XSS configuration", () => {
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_ATTR).toEqual(["align", "start", "class"]);
    expect(MARKDOWN_PURIFY_CONFIG.ALLOW_DATA_ATTR).toBe(false);
    expect(MARKDOWN_PURIFY_CONFIG.ALLOW_ARIA_ATTR).toBe(false);

    for (const forbidden of ["script", "svg", "math", "iframe", "style", "object", "embed", "form", "input"]) {
      expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_TAGS).not.toContain(forbidden);
      expect(MARKDOWN_PURIFY_CONFIG.FORBID_TAGS).toContain(forbidden);
    }
    // Links and images are also excluded from ALLOWED_TAGS
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_TAGS).not.toContain("a");
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_TAGS).not.toContain("img");

    for (const attr of ["onerror", "onload", "onclick", "style", "href", "src", "srcdoc", "xlink:href"]) {
      expect(MARKDOWN_PURIFY_CONFIG.FORBID_ATTR).toContain(attr);
    }

    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_URI_REGEXP.test("https://example.com")).toBe(true);
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_URI_REGEXP.test("mailto:test@example.com")).toBe(true);
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_URI_REGEXP.test("javascript:alert(1)")).toBe(false);
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_URI_REGEXP.test("data:text/html,<script>alert(1)</script>")).toBe(false);
  });

  it("escapes raw HTML, links, images, and XSS payloads in markedFor while preserving Unicode/CJK i18n", () => {
    const reader = markedFor(markedModule);

    const payloads = [
      "<script>alert(1)</script>",
      '<img src="x" onerror="alert(1)">',
      "<svg onload=alert(1)>",
      "[click me](javascript:alert(1))",
      "![pic](javascript:alert(1))",
    ];
    for (const payload of payloads) {
      const rendered = reader.parse(payload);
      expect(typeof rendered).toBe("string");
      if (typeof rendered !== "string") continue;
      expect(rendered).not.toContain("<script");
      expect(rendered).not.toContain("<img");
      expect(rendered).not.toContain("<svg");
      expect(rendered).not.toContain("<a ");
    }

    // GFM task list renders neutral text checkboxes without <input> elements
    const checklist = reader.parse("- [x] done\n- [ ] todo");
    expect(typeof checklist).toBe("string");
    if (typeof checklist === "string") {
      expect(checklist).toContain("[x] ");
      expect(checklist).toContain("[ ] ");
      expect(checklist).not.toContain("<input");
    }

    // Japanese / CJK / Unicode content preserved intact
    const i18nHtml = reader.parse("## 日本語テスト\n\n**太字**と`コード`");
    expect(typeof i18nHtml).toBe("string");
    if (typeof i18nHtml === "string") {
      expect(i18nHtml).toContain("<h2>日本語テスト</h2>");
      expect(i18nHtml).toContain("<strong>太字</strong>");
      expect(i18nHtml).toContain("<code>コード</code>");
    }
  });

  it("wraps sanitized tables in keyboard-focusable .md-table-wrap for 375px mobile viewports and stays idempotent", () => {
    // Node/SSR safe no-op when document is undefined
    const dummyFrag = Object.create(null);
    expect(wrapResponsiveTables(dummyFrag)).toBe(dummyFrag);

    interface FakeNode {
      className: string;
      tabIndex: number;
      parentElement: FakeNode | null;
      parentNode: FakeNode | null;
      classList: { contains: (cls: string) => boolean };
      children: FakeNode[];
      insertBefore: (node: FakeNode, ref: FakeNode) => void;
      append: (node: FakeNode) => void;
    }

    const makeNode = (cls = ""): FakeNode => {
      const node: FakeNode = {
        className: cls,
        tabIndex: -1,
        parentElement: null,
        parentNode: null,
        classList: { contains: (c) => node.className.split(/\s+/).includes(c) },
        children: [],
        insertBefore(child, ref) {
          const idx = node.children.indexOf(ref);
          if (idx >= 0) node.children.splice(idx, 0, child);
          else node.children.push(child);
          child.parentNode = node;
          child.parentElement = node;
        },
        append(child) {
          const prev = child.parentNode;
          if (prev) {
            const idx = prev.children.indexOf(child);
            if (idx >= 0) prev.children.splice(idx, 1);
          }
          node.children.push(child);
          child.parentNode = node;
          child.parentElement = node;
        },
      };
      return node;
    };

    const root = makeNode("root");
    const table = makeNode("tbl");
    root.append(table);

    vi.stubGlobal("document", {
      createElement: () => makeNode(),
    });

    const fragment = Object.assign(root, {
      querySelectorAll: (sel: string) => (sel === "table" ? [table] : []),
    });

    // First pass wraps table in .md-table-wrap with tabIndex = 0
    wrapResponsiveTables(fragment);
    expect(table.parentElement).not.toBe(root);
    expect(table.parentElement?.className).toBe("md-table-wrap");
    expect(table.parentElement?.tabIndex).toBe(0);
    expect(root.children).toHaveLength(1);

    // Second pass is idempotent (does not double-wrap)
    const firstWrapper = table.parentElement;
    wrapResponsiveTables(fragment);
    expect(table.parentElement).toBe(firstWrapper);
  });

  it("passes MARKDOWN_PURIFY_CONFIG + RETURN_DOM_FRAGMENT to purify.sanitize and resets state in markdownBroke", () => {
    const sanitizeCalls: Array<{ html: string; config: unknown }> = [];
    const fakeFragment = Object.create(null);
    const md = markdownOf(markedModule, {
      sanitize(dirty, cfg) {
        sanitizeCalls.push({ html: String(dirty), config: cfg });
        return fakeFragment;
      },
    });

    const tokens = md.blocks("# Hello\n\nParagraph");
    expect(tokens.length).toBeGreaterThan(0);
    const out = md.html(tokens[0], tokens.links);
    expect(out).toBe(fakeFragment);
    expect(sanitizeCalls).toHaveLength(1);
    expect(sanitizeCalls[0].html).toContain("<h1>Hello</h1>");
    expect(sanitizeCalls[0].config).toEqual({
      ...MARKDOWN_PURIFY_CONFIG,
      RETURN_DOM_FRAGMENT: true,
    });

    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    markdownBroke(new Error("boom"));
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(warnSpy.mock.calls[0][0]).toContain("falling back to plain text");
  });
});
