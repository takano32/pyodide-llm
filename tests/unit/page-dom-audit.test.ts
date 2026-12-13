import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

const ROOT = process.cwd();
const DOM_PATH = join(ROOT, "src/page/dom.ts");
const INDEX_PATH = join(ROOT, "index.html");

function stripCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``");
}

class MockHTMLElement {
  readonly style: { height: string; overflowY: string } = { height: "", overflowY: "" };
  readonly dataset: Record<string, string> = {};
  scrollHeight = 40;
  hidden = false;

  removeAttribute(name: string): void {
    if (name === "hidden") this.hidden = false;
  }
}

class MockHTMLSelectElement extends MockHTMLElement {}
class MockHTMLTextAreaElement extends MockHTMLElement {}
class MockHTMLButtonElement extends MockHTMLElement {}
class MockHTMLProgressElement extends MockHTMLElement {}
class MockHTMLInputElement extends MockHTMLElement {}

function setupMockDom(options: { language?: string; maxHeight?: string; random?: number } = {}) {
  const byId = new Map<string, MockHTMLElement>([
    ["chat", new MockHTMLElement()],
    ["model", new MockHTMLSelectElement()],
    ["prompt", new MockHTMLTextAreaElement()],
    ["run", new MockHTMLButtonElement()],
    ["status", new MockHTMLElement()],
    ["status-text", new MockHTMLElement()],
    ["progress", new MockHTMLProgressElement()],
    ["files", new MockHTMLInputElement()],
    ["cancel-load", new MockHTMLButtonElement()],
  ]);

  const ribbon = new MockHTMLElement();
  ribbon.hidden = true;
  const corner = new MockHTMLElement();
  corner.hidden = true;
  const intro = new MockHTMLElement();

  const bySelector = new Map<string, MockHTMLElement>([
    [".ribbon", ribbon],
    [".github-corner", corner],
    [".intro", intro],
  ]);

  vi.stubGlobal("HTMLElement", MockHTMLElement);
  vi.stubGlobal("HTMLSelectElement", MockHTMLSelectElement);
  vi.stubGlobal("HTMLTextAreaElement", MockHTMLTextAreaElement);
  vi.stubGlobal("HTMLButtonElement", MockHTMLButtonElement);
  vi.stubGlobal("HTMLProgressElement", MockHTMLProgressElement);
  vi.stubGlobal("HTMLInputElement", MockHTMLInputElement);
  vi.stubGlobal("document", {
    getElementById: (id: string) => byId.get(id) ?? null,
    querySelector: (sel: string) => bySelector.get(sel) ?? null,
  });
  vi.stubGlobal("window", {
    getComputedStyle: () => ({ maxHeight: options.maxHeight ?? "160px" }),
  });
  vi.stubGlobal("navigator", {
    language: options.language ?? "en-US",
  });
  if (options.random !== undefined) {
    vi.spyOn(Math, "random").mockReturnValue(options.random);
  }

  return { byId, ribbon, corner, intro };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("T2023: src/page/dom.ts audit (mobile 375px, lazy-boundary, selector safety, a11y, i18n, strict TS)", () => {
  it("enforces strict TypeScript compliance and lazy-load module boundary", () => {
    const src = readFileSync(DOM_PATH, "utf8");
    const codeOnly = stripCommentsAndStrings(src);

    // Strict TypeScript guardrails: zero any, @ts-ignore/@ts-expect-error, or `as` casts
    expect(codeOnly).not.toMatch(/\bany\b/);
    expect(src).not.toContain("@ts-ignore");
    expect(src).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+[A-Za-z_{[]/);

    // Lazy-load boundary: only imports computePromptHeight from mobile-ui.ts (no worker/WebGPU/WASM/models)
    const imports = [...src.matchAll(/from\s+["']([^"']+)["']/g)].map((m) => m[1]);
    expect(imports).toEqual(["./mobile-ui.ts"]);

    // Safe optional DOM guards for non-critical decorative/intro elements
    expect(src).toContain('?.removeAttribute("hidden")');
    expect(src).toContain("if (intro) intro.dataset.language =");
  });

  it("matches every required ID, element type, and accessibility attribute in index.html", () => {
    const html = readFileSync(INDEX_PATH, "utf8");

    const expectedElements: Array<{ id: string; tag: string }> = [
      { id: "chat", tag: "main" },
      { id: "model", tag: "select" },
      { id: "prompt", tag: "textarea" },
      { id: "run", tag: "button" },
      { id: "status", tag: "div" },
      { id: "status-text", tag: "summary" },
      { id: "progress", tag: "progress" },
      { id: "files", tag: "input" },
      { id: "cancel-load", tag: "button" },
    ];

    for (const { id, tag } of expectedElements) {
      const tagRe = new RegExp(`<${tag}\\b[^>]*\\bid="${id}"`);
      expect(html, `Expected <${tag} id="${id}"> in index.html`).toMatch(tagRe);
    }

    // Optional UI landmarks referenced by dom.ts
    expect(html).toContain('class="ribbon"');
    expect(html).toContain('class="github-corner"');
    expect(html).toContain('class="intro"');

    // Accessibility landmarks and i18n attributes on core controls
    expect(html).toMatch(/<main\b[^>]*id="chat"[^>]*aria-live="polite"/);
    expect(html).toMatch(/<div\b[^>]*id="status"[^>]*role="status"[^>]*aria-live="polite"/);
    expect(html).toMatch(/<select\b[^>]*id="model"[^>]*aria-label=/);
    expect(html).toMatch(/<textarea\b[^>]*id="prompt"[^>]*aria-label=[^>]*data-i18n-placeholder=/);
    expect(html).toMatch(/<button\b[^>]*id="run"[^>]*aria-label=[^>]*data-i18n-aria=/);
  });

  it("validates $ and $el selector guards and throws descriptive errors on missing or mismatched elements", async () => {
    setupMockDom({ language: "en-US", random: 0.2 });
    const dom = await import("../../src/page/dom.ts");

    expect(dom.chat).toBeInstanceOf(MockHTMLElement);
    expect(dom.select).toBeInstanceOf(MockHTMLSelectElement);
    expect(dom.prompt).toBeInstanceOf(MockHTMLTextAreaElement);
    expect(dom.run).toBeInstanceOf(MockHTMLButtonElement);
    expect(dom.progress).toBeInstanceOf(MockHTMLProgressElement);
    expect(dom.files).toBeInstanceOf(MockHTMLInputElement);

    expect(() => dom.$("does-not-exist")).toThrow("Missing element #does-not-exist");
    expect(() => dom.$el("chat", HTMLSelectElement)).toThrow("Element #chat is not MockHTMLSelectElement");
  });

  it("auto-sizes #prompt cleanly for mobile 375px max-height via fit()", async () => {
    const { byId } = setupMockDom({ maxHeight: "120px", random: 0.8 });
    const dom = await import("../../src/page/dom.ts");
    const promptEl = byId.get("prompt");
    expect(promptEl).toBeDefined();
    if (!promptEl) return;

    // Short text fits below maxHeight -> overflowY hidden
    promptEl.scrollHeight = 48;
    dom.fit();
    expect(promptEl.style.height).toBe("48px");
    expect(promptEl.style.overflowY).toBe("hidden");

    // Tall text exceeds maxHeight -> clamped to 120px with overflowY auto
    promptEl.scrollHeight = 240;
    dom.fit();
    expect(promptEl.style.height).toBe("120px");
    expect(promptEl.style.overflowY).toBe("auto");
  });

  it("sets .intro dataset.language for Japanese vs non-Japanese locales and unhides exactly one GitHub link", async () => {
    const jaSetup = setupMockDom({ language: "ja-JP", random: 0.1 });
    await import("../../src/page/dom.ts");
    expect(jaSetup.intro.dataset.language).toBe("ja");
    expect(jaSetup.ribbon.hidden).toBe(false);
    expect(jaSetup.corner.hidden).toBe(true);

    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.resetModules();

    const enSetup = setupMockDom({ language: "fr-FR", random: 0.9 });
    await import("../../src/page/dom.ts");
    expect(enSetup.intro.dataset.language).toBe("en");
    expect(enSetup.ribbon.hidden).toBe(true);
    expect(enSetup.corner.hidden).toBe(false);
  });
});
