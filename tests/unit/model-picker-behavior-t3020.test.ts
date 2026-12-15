// tests/unit/model-picker-behavior-t3020.test.ts (T3020): Behavioral unit tests for
// ModelPicker, ModelPickerFilters, and picker-state (filtering, pinning, selection, and modal lifecycle).

import { h, render } from "preact";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
vi.mock("react/jsx-dev-runtime", () => import("preact/jsx-dev-runtime"));
vi.mock("react/jsx-runtime", () => import("preact/jsx-runtime"));
vi.mock("../../src/page/list.ts", () => ({
  keepsHere: true,
  deleteKeptModel: vi.fn(async () => {}),
}));

import { PICKER_MODELS } from "../../src/models/picker-meta.ts";
import { resetFallbackStorage, type StorageLike } from "../../src/page/picker-state.ts";
import { activeModelId, activeModelName, isGenerating, isOffline, keptModelIds } from "../../src/page/store.ts";

class FakeClassList {
  private readonly tokens = new Set<string>();
  add(...names: string[]): void {
    for (const name of names) if (name) this.tokens.add(name);
  }
  remove(...names: string[]): void {
    for (const name of names) this.tokens.delete(name);
  }
  contains(name: string): boolean {
    return this.tokens.has(name);
  }
  toString(): string {
    return [...this.tokens].join(" ");
  }
}

class FakeNode {
  nodeType: number;
  parentNode: FakeNode | null = null;
  childNodes: FakeNode[] = [];
  nodeValue: string | null = null;

  constructor(nodeType: number) {
    this.nodeType = nodeType;
  }

  get parentElement(): FakeElement | null {
    return this.parentNode instanceof FakeElement ? this.parentNode : null;
  }

  get firstChild(): FakeNode | null {
    return this.childNodes[0] ?? null;
  }

  get lastChild(): FakeNode | null {
    return this.childNodes[this.childNodes.length - 1] ?? null;
  }

  get nextSibling(): FakeNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx >= 0 ? (this.parentNode.childNodes[idx + 1] ?? null) : null;
  }

  appendChild<T extends FakeNode>(child: T): T {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }

  insertBefore<T extends FakeNode>(newNode: T, refNode: FakeNode | null): T {
    if (!refNode) return this.appendChild(newNode);
    if (newNode.parentNode) newNode.parentNode.removeChild(newNode);
    const idx = this.childNodes.indexOf(refNode);
    if (idx < 0) return this.appendChild(newNode);
    newNode.parentNode = this;
    this.childNodes.splice(idx, 0, newNode);
    return newNode;
  }

  remove(): void {
    this.parentNode?.removeChild(this);
  }

  removeChild<T extends FakeNode>(child: T): T {
    const idx = this.childNodes.indexOf(child);
    if (idx >= 0) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  contains(other: FakeNode | null): boolean {
    let cur: FakeNode | null = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  get textContent(): string {
    if (this.nodeType === 3) return this.nodeValue ?? "";
    return this.childNodes.map((c) => c.textContent).join("");
  }

  set textContent(value: string) {
    if (this.nodeType === 3) {
      this.nodeValue = value;
      return;
    }
    for (const child of this.childNodes) child.parentNode = null;
    this.childNodes = [];
    if (value) this.appendChild(new FakeText(value));
  }
}

class FakeText extends FakeNode {
  constructor(text: string) {
    super(3);
    this.nodeValue = text;
  }

  get data(): string {
    return this.nodeValue ?? "";
  }

  set data(value: string) {
    this.nodeValue = value;
  }
}

class FakeEvent {
  type: string;
  bubbles: boolean;
  defaultPrevented = false;
  target: unknown = null;
  currentTarget: unknown = null;

  constructor(type: string, init?: { bubbles?: boolean }) {
    this.type = type;
    this.bubbles = Boolean(init?.bubbles);
  }

  preventDefault(): void {
    this.defaultPrevented = true;
  }
}

class FakeKeyboardEvent extends FakeEvent {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  isComposing: boolean;

  constructor(
    type: string,
    init?: { key?: string; ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean; bubbles?: boolean; isComposing?: boolean },
  ) {
    super(type, { bubbles: init?.bubbles ?? true });
    this.key = init?.key ?? "";
    this.ctrlKey = Boolean(init?.ctrlKey);
    this.metaKey = Boolean(init?.metaKey);
    this.shiftKey = Boolean(init?.shiftKey);
    this.isComposing = Boolean(init?.isComposing);
  }
}

type ListenerEntry = { fn: (event: FakeEvent) => void; capture: boolean };

class FakeElement extends FakeNode {
  tagName: string;
  private readonly attrs = new Map<string, string>();
  private readonly listeners = new Map<string, ListenerEntry[]>();
  readonly classList = new FakeClassList();
  readonly dataset: Record<string, string> = {};
  readonly style: Record<string, string> = {};
  id = "";
  tabIndex = 0;
  disabled = false;
  value = "";
  type = "";
  hidden = false;
  onclick: ((e: FakeEvent) => void) | null = null;
  onkeydown: ((e: FakeEvent) => void) | null = null;
  oninput: ((e: FakeEvent) => void) | null = null;
  onchange: ((e: FakeEvent) => void) | null = null;
  ondblclick: ((e: FakeEvent) => void) | null = null;
  onscroll: ((e: FakeEvent) => void) | null = null;
  offsetParent: FakeElement | null = null;
  private readonly ownerDoc: FakeDocument;

  constructor(tagName: string, ownerDoc: FakeDocument) {
    super(1);
    this.tagName = tagName.toUpperCase();
    this.ownerDoc = ownerDoc;
    this.offsetParent = this;
  }

  get className(): string {
    return this.classList.toString();
  }

  set className(value: string) {
    for (const existing of this.classList.toString().split(/\s+/)) {
      if (existing) this.classList.remove(existing);
    }
    for (const part of value.split(/\s+/)) {
      if (part) this.classList.add(part);
    }
  }

  get children(): FakeElement[] {
    const out: FakeElement[] = [];
    for (const n of this.childNodes) {
      if (n instanceof FakeElement) out.push(n);
    }
    return out;
  }

  get firstElementChild(): FakeElement | null {
    return this.children[0] ?? null;
  }

  setAttribute(name: string, value: string): void {
    const str = String(value);
    if (name === "id") this.id = str;
    else if (name === "class") this.className = str;
    else if (name === "tabindex") this.tabIndex = Number.parseInt(str, 10) || 0;
    else if (name === "disabled") this.disabled = true;
    else if (name.startsWith("data-")) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, ch: string) => ch.toUpperCase());
      this.dataset[camel] = str;
    }
    this.attrs.set(name, str);
  }

  getAttribute(name: string): string | null {
    if (name === "id" && this.id) return this.id;
    if (name === "class") return this.className || null;
    return this.attrs.get(name) ?? null;
  }

  getAttributeNames(): string[] {
    return [...this.attrs.keys()];
  }

  removeAttribute(name: string): void {
    if (name === "disabled") this.disabled = false;
    this.attrs.delete(name);
  }

  addEventListener(type: string, fn: (event: FakeEvent) => void, options?: boolean | { capture?: boolean }): void {
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const list = this.listeners.get(type) ?? [];
    list.push({ fn, capture });
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, fn: (event: FakeEvent) => void, options?: boolean | { capture?: boolean }): void {
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const list = this.listeners.get(type);
    if (!list) return;
    this.listeners.set(
      type,
      list.filter((item) => item.fn !== fn || item.capture !== capture),
    );
  }

  dispatchEvent(event: FakeEvent): boolean {
    if (event.target === null) event.target = this;
    let cur: FakeNode | null = this;
    while (cur instanceof FakeElement) {
      event.currentTarget = cur;
      const list = cur.listeners.get(event.type) ?? [];
      for (const entry of [...list]) entry.fn.call(cur, event);
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }

  click(): void {
    if (this.disabled) return;
    this.dispatchEvent(new FakeEvent("click", { bubbles: true }));
  }

  focus(): void {
    this.ownerDoc.activeElement = this;
  }

  scrollTo(_opts?: { top?: number }): void {}
  scrollIntoView(_opts?: { block?: string }): void {}

  matches(selector: string): boolean {
    const parts = selector.split(",").map((s) => s.trim());
    for (const part of parts) {
      if (this.matchesSingle(part)) return true;
    }
    return false;
  }

  private matchesSingle(sel: string): boolean {
    let rest = sel;
    if (rest.includes(":not([disabled])")) {
      if (this.disabled) return false;
      rest = rest.replace(":not([disabled])", "");
    }
    if (rest.includes(':not([tabindex="-1"])')) {
      if (this.tabIndex === -1) return false;
      rest = rest.replace(':not([tabindex="-1"])', "");
    }
    if (rest.startsWith(".")) {
      return this.classList.contains(rest.slice(1));
    }
    if (rest.startsWith("#")) {
      return this.id === rest.slice(1);
    }
    if (rest.startsWith("[")) {
      const inner = rest.slice(1, -1);
      const eq = inner.indexOf("=");
      if (eq > 0) {
        const key = inner.slice(0, eq);
        const val = inner.slice(eq + 1).replace(/^"|"$/g, "");
        return this.getAttribute(key) === val;
      }
      return this.attrs.has(inner) || (inner === "tabindex" && this.tabIndex !== undefined);
    }
    const dotIdx = rest.indexOf(".");
    if (dotIdx > 0) {
      const tag = rest.slice(0, dotIdx).toUpperCase();
      const cls = rest.slice(dotIdx + 1);
      return this.tagName === tag && this.classList.contains(cls);
    }
    const bracketIdx = rest.indexOf("[");
    if (bracketIdx > 0) {
      const tag = rest.slice(0, bracketIdx).toUpperCase();
      const attr = rest.slice(bracketIdx + 1, -1);
      return this.tagName === tag && this.attrs.has(attr);
    }
    return this.tagName === rest.toUpperCase();
  }

  querySelectorAll(selector: string): FakeElement[] {
    const out: FakeElement[] = [];
    const walk = (node: FakeElement) => {
      for (const child of node.children) {
        if (child.matches(selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector: string): FakeElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  closest(selector: string): FakeElement | null {
    let cur: FakeNode | null = this;
    while (cur instanceof FakeElement) {
      if (cur.matches(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
}

class FakeHTMLButtonElement extends FakeElement {}
class FakeHTMLInputElement extends FakeElement {}
class FakeHTMLTextAreaElement extends FakeElement {}
class FakeHTMLProgressElement extends FakeElement { max = 1; }
class FakeHTMLSelectElement extends FakeElement {
  get options(): FakeElement[] {
    return this.children.filter((c) => c.tagName === "OPTION");
  }
  get selectedOptions(): FakeElement[] {
    return this.options.filter((o) => o.value === this.value);
  }
}

class FakeDocument extends FakeNode {
  body: FakeElement;
  activeElement: FakeElement | null = null;

  constructor() {
    super(9);
    this.body = new FakeElement("body", this);
    this.body.parentNode = this;
  }

  createElement(tag: string): FakeElement {
    const lower = tag.toLowerCase();
    if (lower === "button") return new FakeHTMLButtonElement(tag, this);
    if (lower === "input") return new FakeHTMLInputElement(tag, this);
    if (lower === "select") return new FakeHTMLSelectElement(tag, this);
    if (lower === "textarea") return new FakeHTMLTextAreaElement(tag, this);
    if (lower === "progress") return new FakeHTMLProgressElement(tag, this);
    return new FakeElement(tag, this);
  }

  createElementNS(_ns: string, tag: string): FakeElement {
    return this.createElement(tag);
  }

  createTextNode(text: string): FakeText {
    return new FakeText(text);
  }

  getElementById(id: string): FakeElement | null {
    return this.body.querySelector(`#${id}`);
  }

  querySelector(selector: string): FakeElement | null {
    return this.body.querySelector(selector);
  }

  querySelectorAll(selector: string): FakeElement[] {
    return this.body.querySelectorAll(selector);
  }
}

function createMemoryStorage(): { storage: StorageLike; backing: Map<string, string> } {
  const backing = new Map<string, string>();
  return {
    backing,
    storage: {
      getItem: (key) => backing.get(key) ?? null,
      setItem: (key, value) => {
        backing.set(key, value);
      },
    },
  };
}

async function flushFrame(): Promise<void> {
  for (let i = 0; i < 3; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
}

describe("T3020: ModelPicker behavioral UI flows", () => {
  let doc: FakeDocument;
  let windowListeners: Map<string, Array<(e: FakeEvent) => void>>;
  let storageBacking: Map<string, string>;
  let host: FakeElement;
  let selectEl: FakeHTMLSelectElement;

  beforeEach(async () => {
    vi.resetModules();
    resetFallbackStorage();

    doc = new FakeDocument();
    windowListeners = new Map();
    const mem = createMemoryStorage();
    storageBacking = mem.backing;

    vi.stubGlobal("document", doc);
    vi.stubGlobal("HTMLElement", FakeElement);
    vi.stubGlobal("HTMLButtonElement", FakeHTMLButtonElement);
    vi.stubGlobal("HTMLInputElement", FakeHTMLInputElement);
    vi.stubGlobal("HTMLSelectElement", FakeHTMLSelectElement);
    vi.stubGlobal("HTMLTextAreaElement", FakeHTMLTextAreaElement);
    vi.stubGlobal("HTMLProgressElement", FakeHTMLProgressElement);
    vi.stubGlobal("Event", FakeEvent);
    vi.stubGlobal("KeyboardEvent", FakeKeyboardEvent);
    vi.stubGlobal("localStorage", mem.storage);
    vi.stubGlobal("requestAnimationFrame", (cb: () => void) => setTimeout(cb, 0));
    vi.stubGlobal("matchMedia", () => ({ matches: true }));
    vi.stubGlobal("location", { search: "", href: "https://example.test/", origin: "https://example.test", pathname: "/" });
    vi.stubGlobal("navigator", { platform: "Linux x86_64", language: "en-US", deviceMemory: 8, gpu: {} });
    vi.stubGlobal("window", {
      addEventListener: (type: string, fn: (e: FakeEvent) => void) => {
        const list = windowListeners.get(type) ?? [];
        list.push(fn);
        windowListeners.set(type, list);
      },
      removeEventListener: (type: string, fn: (e: FakeEvent) => void) => {
        const list = windowListeners.get(type);
        if (!list) return;
        windowListeners.set(
          type,
          list.filter((item) => item !== fn),
        );
      },
      dispatchEvent: (event: FakeEvent) => {
        for (const fn of [...(windowListeners.get(event.type) ?? [])]) fn(event);
      },
    });

    activeModelId.value = "";
    activeModelName.value = "";
    isGenerating.value = false;
    isOffline.value = false;
    keptModelIds.value = new Set();

    for (const [id, tag] of [
      ["chat", "div"],
      ["prompt", "textarea"],
      ["run", "button"],
      ["status", "div"],
      ["status-text", "span"],
      ["progress", "progress"],
      ["files", "input"],
      ["cancel-load", "button"],
    ] as const) {
      const el = doc.createElement(tag);
      el.id = id;
      doc.body.appendChild(el);
    }
    selectEl = new FakeHTMLSelectElement("select", doc);
    selectEl.id = "model";
    for (const m of PICKER_MODELS.slice(0, 12)) {
      const opt = doc.createElement("option");
      opt.value = m.id;
      opt.textContent = m.name;
      selectEl.appendChild(opt);
    }
    const defaultOpt = doc.createElement("option");
    defaultOpt.value = "smollm2-135m";
    defaultOpt.textContent = "SmolLM2 135M";
    selectEl.appendChild(defaultOpt);
    selectEl.value = "smollm2-135m";

    host = doc.createElement("span");
    doc.body.appendChild(selectEl);
    doc.body.appendChild(host);

    const { ModelPicker } = await import("../../src/page/components/ModelPicker.tsx");
    Reflect.apply(render, undefined, [h(ModelPicker, { selectEl: Object.assign(selectEl) }), host]);
    await flushFrame();
  });

  afterEach(async () => {
    Reflect.apply(render, undefined, [null, host]);
    await flushFrame();
    await flushFrame();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    resetFallbackStorage();
  });

  const dispatchWindowKey = (init: { key: string; ctrlKey?: boolean; metaKey?: boolean; target?: unknown }) => {
    const ev = new FakeKeyboardEvent("keydown", init);
    ev.target = init.target ?? doc.body;
    for (const fn of [...(windowListeners.get("keydown") ?? [])]) fn(ev);
  };

  it("opens on trigger click, closes on Escape / backdrop / close button, and toggles via Ctrl+K", async () => {
    const trigger = doc.getElementById("model-picker-trigger");
    expect(trigger).not.toBeNull();
    expect(trigger?.getAttribute("aria-expanded")).toBe("false");
    expect(doc.getElementById("picker-dialog")).toBeNull();

    // Open via trigger click
    trigger?.click();
    await flushFrame();
    expect(trigger?.getAttribute("aria-expanded")).toBe("true");
    expect(doc.getElementById("picker-dialog")).not.toBeNull();

    // Close via close button
    const closeBtn = doc.querySelector(".picker-close");
    closeBtn?.click();
    await flushFrame();
    expect(doc.getElementById("picker-dialog")).toBeNull();
    expect(trigger?.getAttribute("aria-expanded")).toBe("false");

    // Open via Ctrl+K
    dispatchWindowKey({ key: "k", ctrlKey: true });
    await flushFrame();
    expect(doc.getElementById("picker-dialog")).not.toBeNull();

    // Clicking backdrop closes only when target === currentTarget
    const backdrop = doc.querySelector(".picker-backdrop");
    const dialog = doc.getElementById("picker-dialog");
    const innerClick = new FakeEvent("click", { bubbles: true });
    innerClick.target = dialog;
    backdrop?.dispatchEvent(innerClick);
    await flushFrame();
    expect(doc.getElementById("picker-dialog")).not.toBeNull();

    backdrop?.click();
    await flushFrame();
    expect(doc.getElementById("picker-dialog")).toBeNull();

    // Escape clears non-empty search first, then closes on second Escape
    trigger?.click();
    await flushFrame();
    const search = doc.querySelector(".picker-search");
    if (search) {
      search.value = "Qwen";
      search.dispatchEvent(new FakeEvent("input", { bubbles: true }));
    }
    await flushFrame();
    expect(search?.value).toBe("Qwen");

    dispatchWindowKey({ key: "Escape", target: search });
    await flushFrame();
    expect(doc.getElementById("picker-dialog")).not.toBeNull();
    expect(doc.querySelector(".picker-search")?.value).toBe("");

    dispatchWindowKey({ key: "Escape" });
    await flushFrame();
    expect(doc.getElementById("picker-dialog")).toBeNull();
  });

  it("filters models by search query, capability tag, size band, worksOnly switch, and resets cleanly", async () => {
    doc.getElementById("model-picker-trigger")?.click();
    await flushFrame();

    const initialCount = doc.querySelectorAll(".picker-variant").length;
    expect(initialCount).toBeGreaterThan(5);

    // Search query narrows visible models
    const search = doc.querySelector(".picker-search");
    if (search) {
      search.value = "TinyStories";
      search.dispatchEvent(new FakeEvent("input", { bubbles: true }));
    }
    await flushFrame();
    const searchedVariants = doc.querySelectorAll(".picker-variant");
    expect(searchedVariants.length).toBeGreaterThan(0);
    expect(searchedVariants.length).toBeLessThan(initialCount);

    // Clear search button restores list
    doc.querySelector(".picker-search-clear")?.click();
    await flushFrame();
    expect(doc.querySelectorAll(".picker-variant").length).toBe(initialCount);

    // Capability tag filter ("Thinking") narrows models and toggles aria-pressed
    const chips = doc.querySelectorAll(".picker-chip");
    const thinkingChip = chips.find((c) => c.textContent.includes("Thinking"));
    expect(thinkingChip?.getAttribute("aria-pressed")).toBe("false");
    thinkingChip?.click();
    await flushFrame();
    expect(thinkingChip?.getAttribute("aria-pressed")).toBe("true");
    const statusText = doc.querySelector(".picker-footer")?.querySelector('[role="status"]')?.textContent ?? "";
    const match = /Showing (\d+) of (\d+)/.exec(statusText);
    expect(match).not.toBeNull();
    const shownCount = Number(match?.[1] ?? 0);
    const totalCount = Number(match?.[2] ?? 0);
    expect(shownCount).toBeGreaterThan(0);
    expect(shownCount).toBeLessThan(totalCount);

    // Clear filters button resets active tag filter
    const clearBtn = doc.querySelector(".picker-clear-btn");
    expect(clearBtn).not.toBeNull();
    clearBtn?.click();
    await flushFrame();
    expect(doc.querySelectorAll(".picker-variant").length).toBe(initialCount);
    expect(thinkingChip?.getAttribute("aria-pressed")).toBe("false");

    // Works on this device switch toggles aria-checked and expands list when turned off
    const worksSwitch = doc.querySelector(".picker-switch");
    expect(worksSwitch?.getAttribute("aria-checked")).toBe("true");
    worksSwitch?.click();
    await flushFrame();
    expect(worksSwitch?.getAttribute("aria-checked")).toBe("false");
    expect(doc.querySelectorAll(".picker-variant").length).toBeGreaterThanOrEqual(initialCount);
  });

  it("pins/unpins favorite models and selects a model to update selectEl, recents, and close", async () => {
    doc.getElementById("model-picker-trigger")?.click();
    await flushFrame();

    // Toggle favorite star on the previewed model
    const favBtn = doc.querySelector(".picker-favorite-toggle");
    expect(favBtn).not.toBeNull();
    expect(favBtn?.getAttribute("aria-pressed")).toBe("false");
    favBtn?.click();
    await flushFrame();
    expect(favBtn?.getAttribute("aria-pressed")).toBe("true");

    const storedPinned = JSON.parse(storageBacking.get("pyodide-llm:pinned-models") ?? "[]");
    expect(storedPinned.length).toBe(1);

    // Toggle off
    favBtn?.click();
    await flushFrame();
    expect(favBtn?.getAttribute("aria-pressed")).toBe("false");
    expect(JSON.parse(storageBacking.get("pyodide-llm:pinned-models") ?? "[]")).toEqual([]);

    // Choose a model from the variant list
    const targetVariant = doc.querySelectorAll(".picker-variant").find((el) => el.dataset.modelId && el.dataset.modelId !== "smollm2-135m");
    expect(targetVariant).toBeDefined();
    const targetId = targetVariant?.dataset.modelId ?? "";
    const opt = doc.createElement("option");
    opt.value = targetId;
    opt.textContent = targetId;
    selectEl.appendChild(opt);

    let changeCount = 0;
    selectEl.addEventListener("change", () => {
      changeCount += 1;
    });

    targetVariant?.click();
    await flushFrame();
    expect(targetVariant?.getAttribute("aria-selected")).toBe("true");
    targetVariant?.dispatchEvent(new FakeEvent("dblclick", { bubbles: true }));
    await flushFrame();

    expect(changeCount).toBe(1);
    expect(selectEl.value).toBe(targetId);
    expect(doc.getElementById("picker-dialog")).toBeNull();
    const recents = JSON.parse(storageBacking.get("pyodide-llm:recent-models") ?? "[]");
    expect(recents[0]).toBe(targetId);
  });
});
