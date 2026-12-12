// tests/unit/intro-prompt-chips.test.ts (T1478):
// Unit tests for model-aware sample prompt chips inside `.intro`, DOM click behavior, and responsive CSS guards.

import fs from "node:fs";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

class FakeHTMLElement {
  readonly tagName: string;
  id = "";
  className = "";
  type = "";
  value = "";
  textContent: string | null = "";
  disabled = false;
  hidden = false;
  open = false;
  pattern = "";
  dataset: Record<string, string | undefined> = {};
  style: Record<string, string> = {};
  parentElement: FakeHTMLElement | null = null;
  children: FakeHTMLElement[] = [];
  focused = false;
  dispatchedEvents: string[] = [];
  private readonly attrs = new Map<string, string>();
  private readonly listeners = new Map<string, Array<(event: Event) => void>>();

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

  append(...nodes: FakeHTMLElement[]): void {
    for (const node of nodes) {
      node.parentElement = this;
      this.children.push(node);
    }
  }

  insertBefore(node: FakeHTMLElement, ref: FakeHTMLElement | null): FakeHTMLElement {
    node.parentElement = this;
    if (!ref) {
      this.children.push(node);
      return node;
    }
    const idx = this.children.indexOf(ref);
    if (idx === -1) {
      this.children.push(node);
    } else {
      this.children.splice(idx, 0, node);
    }
    return node;
  }

  replaceChildren(...nodes: FakeHTMLElement[]): void {
    for (const child of this.children) child.parentElement = null;
    this.children = [];
    this.append(...nodes);
  }

  addEventListener(type: string, listener: (event: Event) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  dispatchEvent(event: Event): boolean {
    this.dispatchedEvents.push(event.type);
    for (const listener of this.listeners.get(event.type) ?? []) {
      listener(event);
    }
    return true;
  }

  click(): void {
    this.dispatchEvent(new Event("click", { bubbles: true }));
  }

  focus(): void {
    this.focused = true;
  }

  hidePopover(): void {}
  showPopover(): void {}
  getBoundingClientRect(): { left: number; bottom: number } {
    return { left: 16, bottom: 48 };
  }

  querySelectorAll(selector: string): FakeHTMLElement[] {
    const out: FakeHTMLElement[] = [];
    const visit = (node: FakeHTMLElement): void => {
      for (const child of node.children) {
        if (matchesSelector(child, selector)) out.push(child);
        visit(child);
      }
    };
    visit(this);
    return out;
  }

  querySelector(selector: string): FakeHTMLElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

class FakeTextAreaElement extends FakeHTMLElement {
  constructor() {
    super("textarea");
  }
}

class FakeInputElement extends FakeHTMLElement {
  constructor() {
    super("input");
  }
}

class FakeFormElement extends FakeHTMLElement {
  onsubmit: ((event: Event) => void) | null = null;
  constructor() {
    super("form");
  }
}

function matchesSelector(el: FakeHTMLElement, selector: string): boolean {
  const trimmed = selector.trim();
  if (trimmed === ".intro .choose") {
    return el.className.split(/\s+/).includes("choose") && el.parentElement?.className.split(/\s+/).includes("intro") === true;
  }
  if (trimmed.startsWith(".")) {
    return el.className.split(/\s+/).includes(trimmed.slice(1));
  }
  return el.tagName === trimmed.toLowerCase();
}

const rootEl = new FakeHTMLElement("main");
const introEl = new FakeHTMLElement("section");
introEl.className = "intro";
introEl.dataset.language = "en";
const detailsEl = new FakeHTMLElement("details");
introEl.append(detailsEl);
rootEl.append(introEl);

const promptEl = new FakeTextAreaElement();
promptEl.id = "prompt";
const selectEl = new FakeHTMLElement("select");
selectEl.value = "hf-shisa-v2.1c-lfm2-350m";
const filesEl = new FakeInputElement();
const runEl = new FakeHTMLElement("button");
const statusTextEl = new FakeHTMLElement("span");
const progressEl = new FakeHTMLElement("progress");
const cancelLoadEl = new FakeHTMLElement("button");
const repositoryEl = new FakeHTMLElement("div");
const repoFileEl = new FakeInputElement();
const repoFormEl = new FakeFormElement();

const elementsById = new Map<string, FakeHTMLElement>([
  ["prompt", promptEl],
  ["repository", repositoryEl],
  ["repository-file", repoFileEl],
  ["repository-form", repoFormEl],
]);

vi.mock("../../src/page/dom.ts", () => ({
  $: (id: string) => elementsById.get(id) ?? new FakeHTMLElement("div"),
  $el: (id: string) => elementsById.get(id) ?? new FakeInputElement(),
  cancelLoad: cancelLoadEl,
  files: filesEl,
  progress: progressEl,
  run: runEl,
  select: selectEl,
  statusText: statusTextEl,
}));
vi.mock("../../src/page/address.ts", () => ({
  FILE: /^[a-z0-9._/-]+$/i,
  fromUrl: undefined,
  hfEntry: vi.fn(),
  weighed: (m: unknown) => m,
}));
vi.mock("../../src/page/repository.ts", () => ({
  looked: vi.fn(),
  unlisted: vi.fn(),
  unnamed: vi.fn(),
}));
vi.mock("../../src/page/parameters.ts", () => ({ addressOf: vi.fn(() => "/") }));
vi.mock("../../src/page/remembered.ts", () => ({ gpuFor: vi.fn(), threadsFor: vi.fn() }));
vi.mock("../../src/page/model.ts", () => ({
  chose: vi.fn(() => 1),
  loads: 0,
  model: { id: "hf-shisa-v2.1c-lfm2-350m", name: "Shisa", note: "" },
  opensWith: vi.fn(),
}));
vi.mock("../../src/page/list.ts", () => ({
  keepsHere: false,
  keptAsBlocks: new Set(),
  keptEntries: new Set(),
  stillKept: vi.fn(),
}));
vi.mock("../../src/page/settings.ts", () => ({ show: vi.fn() }));
vi.mock("../../src/page/draw.ts", () => ({ message: vi.fn(), showStatus: vi.fn() }));
vi.mock("../../src/page/receiver.ts", () => ({
  loadingAwake: { start: vi.fn() },
  root: "/",
  worker: { postMessage: vi.fn() },
}));
vi.mock("../../src/page/folder.ts", () => ({
  isLocalConverted: vi.fn(() => false),
  openHuggingFace: vi.fn(),
  openLegacy: vi.fn(),
}));
vi.mock("../../src/page/offline.ts", () => ({ offlineUncachedMessage: vi.fn(() => "offline") }));
vi.mock("../../src/page/store.ts", () => ({
  activeModelId: { value: "hf-shisa-v2.1c-lfm2-350m" },
  isOffline: { value: false },
}));

type ChooseModule = typeof import("../../src/page/choose.ts");
let chooseMod: ChooseModule;

const originalGlobals = {
  document: globalThis.document,
  HTMLElement: globalThis.HTMLElement,
  HTMLTextAreaElement: globalThis.HTMLTextAreaElement,
  HTMLInputElement: globalThis.HTMLInputElement,
  HTMLFormElement: globalThis.HTMLFormElement,
  navigator: globalThis.navigator,
};

beforeAll(async () => {
  Object.defineProperty(globalThis, "HTMLElement", { value: FakeHTMLElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLTextAreaElement", { value: FakeTextAreaElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLInputElement", { value: FakeInputElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLFormElement", { value: FakeFormElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "navigator", { value: { language: "en-US" }, configurable: true, writable: true });
  Object.defineProperty(globalThis, "document", {
    configurable: true,
    writable: true,
    value: {
      ondragover: null,
      ondrop: null,
      createElement: (tag: string) => new FakeHTMLElement(tag),
      getElementById: (id: string) => elementsById.get(id) ?? null,
      querySelector: (selector: string) => rootEl.querySelector(selector),
      querySelectorAll: (selector: string) => rootEl.querySelectorAll(selector),
    },
  });
  chooseMod = await import("../../src/page/choose.ts");
});

afterAll(() => {
  Object.defineProperty(globalThis, "document", { value: originalGlobals.document, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLElement", { value: originalGlobals.HTMLElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLTextAreaElement", { value: originalGlobals.HTMLTextAreaElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLInputElement", { value: originalGlobals.HTMLInputElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "HTMLFormElement", { value: originalGlobals.HTMLFormElement, configurable: true, writable: true });
  Object.defineProperty(globalThis, "navigator", { value: originalGlobals.navigator, configurable: true, writable: true });
});

describe("T1478: samplePromptsForModel", () => {
  it("returns 3 compact domain-appropriate prompts for code, translate, math, and general models in ja and en", () => {
    const domains = [
      { id: "qwen2.5-coder-0.5b", keywordEn: /python|js|typescript/i, keywordJa: /Python|TypeScript|関数/ },
      { id: "plamo-2-translate", keywordEn: /translate|email/i, keywordJa: /翻訳|訳|英語/ },
      { id: "deepseek-r1-distill-qwen-1.5b", keywordEn: /solve|primes|distance/i, keywordJa: /解く|素数|距離/ },
      { id: "hf-shisa-v2.1c-lfm2-350m", keywordEn: /webassembly|haiku|focused/i, keywordJa: /WebAssembly|俳句|集中/ },
    ];

    for (const { id, keywordEn, keywordJa } of domains) {
      const enPrompts = chooseMod.samplePromptsForModel(id, "en");
      const jaPrompts = chooseMod.samplePromptsForModel(id, "ja");
      expect(enPrompts).toHaveLength(3);
      expect(jaPrompts).toHaveLength(3);
      expect(new Set(enPrompts).size).toBe(3);
      expect(new Set(jaPrompts).size).toBe(3);
      for (const prompt of enPrompts) {
        expect(prompt.length).toBeGreaterThan(0);
        expect(prompt.length).toBeLessThanOrEqual(60);
      }
      for (const prompt of jaPrompts) {
        expect(prompt.length).toBeGreaterThan(0);
        expect(prompt.length).toBeLessThanOrEqual(60);
      }
      expect(enPrompts.some((p) => keywordEn.test(p))).toBe(true);
      expect(jaPrompts.some((p) => keywordJa.test(p))).toBe(true);
    }
  });
});

describe("T1478: .intro-chips DOM mounting & click behavior", () => {
  it("mounts 3 .intro-chip buttons inside .intro and populates/focuses #prompt on click", () => {
    const chipsContainer = introEl.querySelector(".intro-chips");
    expect(chipsContainer).not.toBeNull();
    const chips = introEl.querySelectorAll(".intro-chip");
    expect(chips).toHaveLength(3);
    for (const chip of chips) {
      expect(chip.tagName).toBe("button");
      expect(chip.type).toBe("button");
    }

    promptEl.value = "";
    promptEl.focused = false;
    promptEl.dispatchedEvents = [];

    const firstChip = chips[0];
    expect(firstChip).toBeDefined();
    firstChip?.click();

    expect(promptEl.value).toBe(firstChip?.textContent ?? "");
    expect(promptEl.dispatchedEvents).toContain("input");
    expect(promptEl.focused).toBe(true);
  });

  it("updates chips in-place when switching model or language without duplicating .intro-chips", () => {
    introEl.dataset.language = "ja";
    chooseMod.renderIntroPromptChips("qwen2.5-coder-0.5b");

    expect(introEl.querySelectorAll(".intro-chips")).toHaveLength(1);
    const jaCodeChips = introEl.querySelectorAll(".intro-chip");
    expect(jaCodeChips).toHaveLength(3);
    expect(jaCodeChips.map((c) => c.textContent)).toEqual(chooseMod.samplePromptsForModel("qwen2.5-coder-0.5b", "ja"));
  });

  it("defines wrap-safe responsive .intro-chips/.intro-chip styles in messages.css using theme tokens", () => {
    const cssPath = path.resolve(import.meta.dirname, "../../src/styles/chat/messages.css");
    const css = fs.readFileSync(cssPath, "utf8");
    expect(css).toMatch(/\.intro-chips\s*\{[^}]*display:\s*flex;[^}]*flex-wrap:\s*wrap;[^}]*max-width:\s*100%;/);
    expect(css).toMatch(/\.intro-chip\s*\{[^}]*max-width:\s*100%;[^}]*overflow-wrap:\s*anywhere;/);
  });
});
