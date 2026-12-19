// tests/unit/markdown-diagram-preview.test.ts (T1475):
// Unit tests for safe SVG & Mermaid diagram preview helpers, DOMPurify isolation, and copy-source wiring.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  type DiagramPurifier,
  enhanceRenderedMarkdown,
  extractSafeSvgPreview,
  MAX_DIAGRAM_PREVIEW_CHARS,
  MAX_MERMAID_PREVIEW_LINES,
  SVG_PREVIEW_PURIFY_CONFIG,
  summarizeMermaidDiagram,
} from "../../src/page/markdown-enhance.ts";

class FakeElement {
  readonly tagName: string;
  className = "";
  type = "";
  textContent: string | null = "";
  innerHTML = "";
  dataset: Record<string, string | undefined> = {};
  parentElement: FakeElement | null = null;
  children: FakeElement[] = [];
  childNodes: FakeElement[] = [];
  isConnected = true;
  private readonly attrs = new Map<string, string>();
  private readonly listeners = new Map<string, Set<() => void>>();

  constructor(tagName: string) {
    this.tagName = tagName.toLowerCase();
  }

  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
    if (name === "class") this.className = value;
  }

  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  append(...nodes: FakeElement[]): void {
    for (const node of nodes) {
      if (node.tagName === "#fragment") {
        for (const child of node.children) {
          child.parentElement = this;
          this.children.push(child);
          this.childNodes.push(child);
        }
        continue;
      }
      node.parentElement = this;
      this.children.push(node);
      this.childNodes.push(node);
    }
  }

  replaceChildren(...nodes: FakeElement[]): void {
    this.children = [];
    this.childNodes = [];
    this.append(...nodes);
  }

  prepend(...nodes: FakeElement[]): void {
    for (const node of [...nodes].reverse()) {
      node.parentElement = this;
      this.children.unshift(node);
      this.childNodes.unshift(node);
    }
  }

  replaceWith(replacement: FakeElement): void {
    const parent = this.parentElement;
    if (!parent) return;
    const idx = parent.children.indexOf(this);
    if (idx !== -1) {
      replacement.parentElement = parent;
      parent.children.splice(idx, 1, replacement);
      parent.childNodes.splice(idx, 1, replacement);
    }
    this.parentElement = null;
    this.isConnected = false;
  }

  addEventListener(event: string, listener: () => void, options?: { signal?: AbortSignal }): void {
    if (options?.signal?.aborted) return;
    let bucket = this.listeners.get(event);
    if (!bucket) {
      bucket = new Set();
      this.listeners.set(event, bucket);
    }
    bucket.add(listener);
    options?.signal?.addEventListener(
      "abort",
      () => {
        bucket.delete(listener);
      },
      { once: true },
    );
  }

  click(): void {
    for (const listener of this.listeners.get("click") ?? []) {
      listener();
    }
  }

  querySelectorAll(selector: string): FakeElement[] {
    const results: FakeElement[] = [];
    const visit = (node: FakeElement): void => {
      for (const child of node.children) {
        if (matchesSimpleSelector(child, selector)) {
          results.push(child);
        }
        visit(child);
      }
    };
    visit(this);
    return results;
  }

  querySelector(selector: string): FakeElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

function matchesSimpleSelector(el: FakeElement, selector: string): boolean {
  const parts = selector.split(",").map((part) => part.trim());
  for (const part of parts) {
    if (part === "pre:not(.shiki):not([data-shiki-pending]) > code") {
      const parent = el.parentElement;
      if (
        el.tagName === "code" &&
        parent?.tagName === "pre" &&
        !parent.className.split(/\s+/).includes("shiki") &&
        !parent.dataset.shikiPending
      ) {
        return true;
      }
      continue;
    }
    if (part === "pre:not(.shiki):not([data-shiki-pending]) > code.language-svg") {
      if (matchesSimpleSelector(el, "pre:not(.shiki):not([data-shiki-pending]) > code") && el.className.includes("language-svg")) {
        return true;
      }
      continue;
    }
    if (part === "pre:not(.shiki):not([data-shiki-pending]) > code.language-mermaid") {
      if (matchesSimpleSelector(el, "pre:not(.shiki):not([data-shiki-pending]) > code") && el.className.includes("language-mermaid")) {
        return true;
      }
      continue;
    }
    if (part.startsWith(".")) {
      if (el.className.split(/\s+/).includes(part.slice(1))) return true;
      continue;
    }
    if (part === "[role=\"region\"]") {
      if (el.getAttribute("role") === "region") return true;
      continue;
    }
    if (el.tagName === part.toLowerCase()) return true;
  }
  return false;
}

describe("T1475: extractSafeSvgPreview", () => {
  it("preserves safe SVG markup and canonical SVG element/attribute casing", () => {
    const raw = `
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 40" width="120" height="40">
        <defs>
          <linearGradient id="g1" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#4f46e5" />
            <stop offset="100%" stop-color="#06b6d4" />
          </linearGradient>
        </defs>
        <rect x="2" y="2" width="116" height="36" rx="6" fill="url(#g1)" />
        <text x="60" y="24" text-anchor="middle" fill="#ffffff">OK</text>
      </svg>
    `;
    const safe = extractSafeSvgPreview(raw);
    expect(safe).not.toBeNull();
    expect(safe).toContain('viewBox="0 0 120 40"');
    expect(safe).toContain("<linearGradient");
    expect(safe).toContain('fill="url(#g1)"');
    expect(safe).toContain("<text");
    expect(safe).toMatch(/^<svg[\s>]/);
    expect(safe).toMatch(/<\/svg>$/);
  });

  it("strips script, foreignObject, iframe, object, embed, style, event handlers, and dangerous URLs", () => {
    const malicious = `
      <svg onload="alert(1)" viewBox="0 0 100 100">
        <script>alert('xss')</script>
        <scr<script>ipt>alert('nested')</scr</script>ipt>
        <foreignObject width="100" height="100"><body onload="alert(2)">bad</body></foreignObject>
        <iframe src="javascript:alert(3)"></iframe>
        <object data="javascript:alert(4)"></object>
        <embed src="javascript:alert(5)" />
        <style>@import url(javascript:alert(6));</style>
        <a xlink:href="javascript:alert(7)" href="JaVaScRiPt:alert(8)">
          <rect x="5" y="5" width="20" height="20" onclick='alert(9)' onmouseover=alert(10) fill="url(https://evil.test/x.svg#a)" />
        </a>
        <circle cx="50" cy="50" r="10" fill="#22c55e" OnLoad="evil()" />
      </svg>
    `;
    const safe = extractSafeSvgPreview(malicious);
    expect(safe).not.toBeNull();
    expect(safe).not.toMatch(/<script/i);
    expect(safe).not.toMatch(/<foreignObject/i);
    expect(safe).not.toMatch(/<iframe/i);
    expect(safe).not.toMatch(/<object/i);
    expect(safe).not.toMatch(/<embed/i);
    expect(safe).not.toMatch(/<style/i);
    expect(safe).not.toMatch(/\bon[a-z]+\s*=/i);
    expect(safe).not.toMatch(/javascript:/i);
    expect(safe).not.toContain("https://evil.test");
    expect(safe).toContain('<circle cx="50" cy="50" r="10" fill="#22c55e" />');
  });

  it("rejects entity-encoded javascript: URLs and non-SVG or oversized inputs", () => {
    const entityEncoded = '<svg><rect width="10" height="10" fill="&#106;avascript:alert(1)" /></svg>';
    const safe = extractSafeSvgPreview(entityEncoded);
    expect(safe).not.toBeNull();
    expect(safe).not.toContain("fill=");

    expect(extractSafeSvgPreview("")).toBeNull();
    expect(extractSafeSvgPreview("<div>not an svg</div>")).toBeNull();
    expect(extractSafeSvgPreview("<svg><rect width='10' height='10'/>")).toBeNull();
    expect(extractSafeSvgPreview(`<svg>${"a".repeat(MAX_DIAGRAM_PREVIEW_CHARS + 10)}</svg>`)).toBeNull();
  });

  it("enforces strict SVG_PREVIEW_PURIFY_CONFIG isolation rules", () => {
    expect(SVG_PREVIEW_PURIFY_CONFIG.ALLOW_DATA_ATTR).toBe(false);
    expect(SVG_PREVIEW_PURIFY_CONFIG.ALLOW_ARIA_ATTR).toBe(false);
    for (const tag of ["script", "foreignObject", "iframe", "object", "embed", "style"]) {
      expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_TAGS).toContain(tag);
      expect(SVG_PREVIEW_PURIFY_CONFIG.ALLOWED_TAGS).not.toContain(tag);
    }
    for (const attr of ["onerror", "onload", "onclick", "href", "xlink:href", "src"]) {
      expect(SVG_PREVIEW_PURIFY_CONFIG.FORBID_ATTR).toContain(attr);
      expect(SVG_PREVIEW_PURIFY_CONFIG.ALLOWED_ATTR).not.toContain(attr);
    }
  });
});

describe("T1475: summarizeMermaidDiagram", () => {
  it("detects all supported Mermaid diagram types and falls back to 'diagram'", () => {
    const cases: ReadonlyArray<readonly [string, string]> = [
      ["flowchart TD\n  A --> B", "flowchart"],
      ["graph LR\n  A --> B", "graph"],
      ["sequenceDiagram\n  Alice->>Bob: Hello", "sequenceDiagram"],
      ["classDiagram\n  Animal <|-- Duck", "classDiagram"],
      ["stateDiagram-v2\n  [*] --> Idle", "stateDiagram"],
      ["erDiagram\n  USER ||--o{ ORDER : places", "erDiagram"],
      ["gantt\n  title Roadmap", "gantt"],
      ["pie title Pets\n  \"Dogs\" : 3", "pie"],
      ["mindmap\n  root((Ideas))", "mindmap"],
      ["unknownHeader\n  node A", "diagram"],
      ["   \n\n  ", "diagram"],
    ];

    for (const [source, expectedType] of cases) {
      expect(summarizeMermaidDiagram(source).diagramType).toBe(expectedType);
    }
  });

  it("skips leading %% comments, counts non-empty lines, and bounds previewLines safely", () => {
    const lines = [
      "%% leading comment",
      "",
      "sequenceDiagram",
      ...Array.from({ length: 20 }, (_, idx) => `  Alice->>Bob: msg ${idx + 1} <script>alert(1)</script>`),
    ];
    const summary = summarizeMermaidDiagram(lines.join("\n"));
    expect(summary.diagramType).toBe("sequenceDiagram");
    expect(summary.lineCount).toBe(22);
    expect(summary.previewLines).toHaveLength(MAX_MERMAID_PREVIEW_LINES);
    expect(summary.previewLines[0]).toBe("%% leading comment");
    expect(summary.previewLines[1]).toBe("sequenceDiagram");
  });
});

describe("T1475: enhanceRenderedMarkdown diagram preview & copy-source wiring", () => {
  const originalDocument = globalThis.document;
  const originalNavigator = globalThis.navigator;

  afterEach(() => {
    Object.defineProperty(globalThis, "document", { value: originalDocument, configurable: true, writable: true });
    Object.defineProperty(globalThis, "navigator", { value: originalNavigator, configurable: true, writable: true });
  });

  it("renders DOMPurify-isolated SVG preview and Mermaid summary regions with AbortSignal-managed copy buttons", async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>().mockResolvedValue(undefined);
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      writable: true,
      value: {
        createElement: (tag: string) => new FakeElement(tag),
      },
    });
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      writable: true,
      value: {
        clipboard: { writeText },
      },
    });

    const svgSource = '<svg viewBox="0 0 10 10"><script>alert(1)</script><rect width="10" height="10" /></svg>';
    const mermaidSource = "flowchart TD\n  A[Start] --> B[End]";

    const root = new FakeElement("div");

    const svgPre = new FakeElement("pre");
    const svgCode = new FakeElement("code");
    svgCode.className = "language-svg";
    svgCode.textContent = svgSource;
    svgPre.append(svgCode);

    const mermaidPre = new FakeElement("pre");
    const mermaidCode = new FakeElement("code");
    mermaidCode.className = "language-mermaid";
    mermaidCode.textContent = mermaidSource;
    mermaidPre.append(mermaidCode);

    root.append(svgPre, mermaidPre);

    const sanitizeSpy = vi.fn((dirty: string) => {
      const frag = new FakeElement("#fragment");
      const svgNode = new FakeElement("svg");
      svgNode.innerHTML = dirty;
      frag.append(svgNode);
      return frag as unknown as DocumentFragment;
    });
    const mockPurify: DiagramPurifier = {
      sanitize: sanitizeSpy as unknown as DiagramPurifier["sanitize"],
    };

    const controller = new AbortController();
    const rawMarkdown = `\`\`\`svg\n${svgSource}\n\`\`\`\n\n\`\`\`mermaid\n${mermaidSource}\n\`\`\``;

    await enhanceRenderedMarkdown(root as unknown as ParentNode, rawMarkdown, {
      signal: controller.signal,
      purify: mockPurify,
    });

    // 1 SVG diagram preview + 2 Shiki code blocks sanitized via DOMPurify
    expect(sanitizeSpy).toHaveBeenCalledTimes(3);
    const svgCall = sanitizeSpy.mock.calls.find(
      (call) => typeof call[1] === "object" && call[1] !== null && "ALLOW_DATA_ATTR" in call[1],
    );
    const [sanitizedInput, purifyConfig] = svgCall ?? [];
    expect(sanitizedInput).not.toMatch(/<script/i);
    expect(purifyConfig).toMatchObject({
      RETURN_DOM_FRAGMENT: true,
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
    });

    const regions = root.querySelectorAll('[role="region"]');
    expect(regions).toHaveLength(2);
    expect(regions[0]?.getAttribute("aria-label")).toBe("SVG diagram preview");
    expect(regions[1]?.getAttribute("aria-label")).toBe("Mermaid flowchart preview");
    expect(regions[1]?.dataset.diagramType).toBe("flowchart");
    expect(regions[1]?.dataset.lineCount).toBe("2");

    const copyButtons = root.querySelectorAll(".diagram-copy-btn");
    expect(copyButtons).toHaveLength(2);

    copyButtons[0]?.click();
    copyButtons[1]?.click();
    expect(writeText).toHaveBeenNthCalledWith(1, svgSource);
    expect(writeText).toHaveBeenNthCalledWith(2, mermaidSource);

    // AbortController cleanly detaches copy button listeners.
    controller.abort();
    copyButtons[0]?.click();
    expect(writeText).toHaveBeenCalledTimes(2);
  });
});
