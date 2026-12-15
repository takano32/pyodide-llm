// tests/unit/chat-streaming-t3020.test.ts (T3020): Behavioral unit tests for
// chat streaming, thought/answer separation, stop/abort handling, and error recovery in receiver.ts & draw.ts.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { FromWorker, ToWorker } from "../../src/runtime/contracts/messages.ts";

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

  append(...nodes: Array<FakeNode | string>): void {
    for (const n of nodes) {
      if (typeof n === "string") this.appendChild(new FakeText(n));
      else this.appendChild(n);
    }
  }

  prepend(...nodes: Array<FakeNode | string>): void {
    for (let i = nodes.length - 1; i >= 0; i -= 1) {
      const n = nodes[i];
      const child = typeof n === "string" ? new FakeText(n) : n;
      if (child) this.insertBefore(child, this.firstChild);
    }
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

  get length(): number {
    return this.data.length;
  }

  appendData(chunk: string): void {
    this.nodeValue = `${this.data}${chunk}`;
  }
}

class FakeEvent {
  type: string;
  bubbles: boolean;
  target: unknown = null;
  currentTarget: unknown = null;

  constructor(type: string, init?: { bubbles?: boolean }) {
    this.type = type;
    this.bubbles = Boolean(init?.bubbles);
  }
}

class FakeElement extends FakeNode {
  tagName: string;
  private readonly attrs = new Map<string, string>();
  private readonly listeners = new Map<string, Array<(e: FakeEvent) => void>>();
  readonly classList = new FakeClassList();
  readonly dataset: Record<string, string> = {};
  readonly style: Record<string, string> = {};
  id = "";
  disabled = false;
  hidden = false;
  value = "";
  type = "";
  scrollTop = 0;
  scrollHeight = 100;
  clientHeight = 100;
  onclick: ((e: FakeEvent) => void) | null = null;

  constructor(tagName: string) {
    super(1);
    this.tagName = tagName.toUpperCase();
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

  get lastElementChild(): FakeElement | null {
    return this.children[this.children.length - 1] ?? null;
  }

  setAttribute(name: string, value: string): void {
    const str = String(value);
    if (name === "id") this.id = str;
    else if (name === "class") this.className = str;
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

  removeAttribute(name: string): void {
    this.attrs.delete(name);
  }

  getAttributeNames(): string[] {
    return [...this.attrs.keys()];
  }

  addEventListener(type: string, fn: (e: FakeEvent) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, fn: (e: FakeEvent) => void): void {
    const list = this.listeners.get(type);
    if (!list) return;
    this.listeners.set(
      type,
      list.filter((item) => item !== fn),
    );
  }

  dispatchEvent(event: FakeEvent): boolean {
    if (event.target === null) event.target = this;
    event.currentTarget = this;
    if (event.type === "click" && this.onclick) this.onclick(event);
    for (const fn of [...(this.listeners.get(event.type) ?? [])]) fn(event);
    return !event.defaultPrevented;
  }

  click(): void {
    if (this.disabled) return;
    this.dispatchEvent(new FakeEvent("click", { bubbles: true }));
  }

  focus(): void {}

  matches(selector: string): boolean {
    const trimmed = selector.trim();
    const direct = trimmed.startsWith(":scope > ") ? trimmed.slice(9) : trimmed;
    const parts = direct.split(/\s*>\s*/);
    if (parts.length > 1) {
      return this.matchesSingle(parts[parts.length - 1] ?? "");
    }
    return this.matchesSingle(direct);
  }

  private matchesSingle(sel: string): boolean {
    if (sel.startsWith(".")) {
      const classes = sel.slice(1).split(".");
      return classes.every((c) => this.classList.contains(c));
    }
    if (sel.startsWith("#")) return this.id === sel.slice(1);
    const dotIdx = sel.indexOf(".");
    if (dotIdx > 0) {
      const tag = sel.slice(0, dotIdx).toUpperCase();
      const cls = sel.slice(dotIdx + 1);
      return this.tagName === tag && this.classList.contains(cls);
    }
    return this.tagName === sel.toUpperCase();
  }

  querySelectorAll(selector: string): FakeElement[] {
    const trimmed = selector.trim();
    if (trimmed.startsWith(":scope > ")) {
      const rest = trimmed.slice(9);
      const segments = rest.split(/\s*>\s*/);
      let current: FakeElement[] = [this];
      for (const seg of segments) {
        const next: FakeElement[] = [];
        for (const node of current) {
          for (const child of node.children) {
            if (child.matchesSingle(seg)) next.push(child);
          }
        }
        current = next;
      }
      return current;
    }
    const out: FakeElement[] = [];
    const walk = (node: FakeElement) => {
      for (const child of node.children) {
        if (child.matches(trimmed)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector: string): FakeElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

class FakeHTMLButtonElement extends FakeElement {}
class FakeHTMLInputElement extends FakeElement {}
class FakeHTMLTextAreaElement extends FakeElement {}
class FakeHTMLSelectElement extends FakeElement {}
class FakeHTMLProgressElement extends FakeElement {
  max = 1;
}
class FakeHTMLDetailsElement extends FakeElement {
  open = false;
}

class FakeDocument extends FakeNode {
  body: FakeElement;
  activeElement: FakeElement | null = null;
  visibilityState = "visible";

  constructor() {
    super(9);
    this.body = new FakeElement("body");
    this.body.parentNode = this;
  }

  createElement(tag: string): FakeElement {
    const lower = tag.toLowerCase();
    if (lower === "button") return new FakeHTMLButtonElement(tag);
    if (lower === "input") return new FakeHTMLInputElement(tag);
    if (lower === "textarea") return new FakeHTMLTextAreaElement(tag);
    if (lower === "select") return new FakeHTMLSelectElement(tag);
    if (lower === "progress") return new FakeHTMLProgressElement(tag);
    if (lower === "details") return new FakeHTMLDetailsElement(tag);
    return new FakeElement(tag);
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

  addEventListener(_type: string, _fn: () => void): void {}
  removeEventListener(_type: string, _fn: () => void): void {}
}

class FakeWorker {
  onmessage: ((ev: { data: FromWorker }) => void) | null = null;
  onerror: ((ev: { message: string }) => void) | null = null;
  readonly posted: ToWorker[] = [];

  postMessage(msg: ToWorker): void {
    this.posted.push(msg);
  }

  emitMessage(data: FromWorker): void {
    this.onmessage?.({ data });
  }

  emitError(message: string): void {
    void this.onerror?.({ message });
  }
}

describe("T3020: chat streaming (receiver.ts & draw.ts)", () => {
  let doc: FakeDocument;
  let workerInstance: FakeWorker;

  beforeEach(async () => {
    vi.resetModules();

    doc = new FakeDocument();
    for (const [id, tag] of [
      ["chat", "div"],
      ["model", "select"],
      ["prompt", "textarea"],
      ["run", "button"],
      ["status", "div"],
      ["status-text", "span"],
      ["progress", "progress"],
      ["files", "input"],
      ["cancel-load", "button"],
      ["kept-clear-all", "button"],
      ["kept-list", "div"],
      ["storage-banner", "div"],
      ["load", "div"],
      ["load-stats", "div"],
      ["settings", "div"],
    ] as const) {
      const el = doc.createElement(tag);
      el.id = id;
      doc.body.appendChild(el);
    }

    const runBtn = doc.getElementById("run");
    if (runBtn) {
      const svg = doc.createElement("svg");
      const path = doc.createElement("path");
      svg.appendChild(path);
      runBtn.appendChild(svg);
    }

    workerInstance = new FakeWorker();

    vi.stubGlobal("document", doc);
    vi.stubGlobal("HTMLElement", FakeElement);
    vi.stubGlobal("HTMLButtonElement", FakeHTMLButtonElement);
    vi.stubGlobal("HTMLInputElement", FakeHTMLInputElement);
    vi.stubGlobal("HTMLTextAreaElement", FakeHTMLTextAreaElement);
    vi.stubGlobal("HTMLSelectElement", FakeHTMLSelectElement);
    vi.stubGlobal("HTMLProgressElement", FakeHTMLProgressElement);
    vi.stubGlobal("HTMLDetailsElement", FakeHTMLDetailsElement);
    vi.stubGlobal("CharacterData", FakeText);
    vi.stubGlobal("Event", FakeEvent);
    vi.stubGlobal("location", {
      search: "",
      href: "https://example.test/",
      origin: "https://example.test",
      pathname: "/",
      assign: vi.fn(),
      reload: vi.fn(),
    });
    vi.stubGlobal("navigator", { language: "en-US", hardwareConcurrency: 4 });
    vi.stubGlobal("self", { crossOriginIsolated: true });
    vi.stubGlobal("window", {
      setTimeout,
      clearTimeout,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      getSelection: () => null,
    });
    vi.stubGlobal(
      "Worker",
      class {
        constructor() {
          return Object.assign(workerInstance);
        }
      },
    );

    vi.doMock("../../src/page/isolation.ts", () => ({
      isolating: vi.fn(async () => false),
      unregistered: vi.fn(async () => {}),
    }));
    vi.doMock("../../src/page/persistence.ts", async (importOriginal) => {
      const actual = await importOriginal<typeof import("../../src/page/persistence.ts")>();
      return {
        ...actual,
        requestStoragePersistence: vi.fn(async () => false),
      };
    });
    vi.doMock("../../src/page/list.ts", () => ({
      keepsHere: true,
      clearAllKept: vi.fn(async () => {}),
      showKept: vi.fn(async () => {}),
      updateStorageBanner: vi.fn(async () => {}),
    }));
    vi.doMock("../../src/page/settings.ts", () => ({
      showSettings: vi.fn(),
      fixSeed: vi.fn(),
    }));
    vi.doMock("../../src/page/history.ts", () => ({
      historyStore: { appendMessage: vi.fn(async () => {}) },
    }));
    vi.doMock("../../src/page/mobile-ui.ts", () => ({
      mountVisibilityRecoveryUI: vi.fn(),
      hasActiveTextSelection: () => false,
      isNearChatBottom: () => true,
      syncScrollToBottomButton: vi.fn(),
      computePromptHeight: () => ({ heightPx: 40, scrollable: false }),
    }));
    vi.doMock("../../src/runtime/updated.ts", () => ({
      unstarted: vi.fn(async (_ev: unknown, _url: string, msg: string) => new Error(msg)),
    }));
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("streams tokens and chunks, updates run/busy state, and finalizes on done", async () => {
    await import("../../src/page/receiver.ts");
    const answerMod = await import("../../src/page/answer.ts");
    const drawMod = await import("../../src/page/draw.ts");
    const domMod = await import("../../src/page/dom.ts");
    const modelMod = await import("../../src/page/model.ts");
    const storeMod = await import("../../src/page/store.ts");

    const bubbleHost = drawMod.message("model", "...");
    const bubble = bubbleHost.firstElementChild;
    expect(bubble).not.toBeNull();
    if (!bubble) return;

    answerMod.answerBegan(
      Object.assign(bubbleHost),
      { steps: 64, temperature: 0.7 },
      256,
      () => 42,
      { markdown: false, thinking: false },
    );
    drawMod.showRun();

    expect(answerMod.generating).toBe(true);
    expect(storeMod.isGenerating.value).toBe(true);
    expect(domMod.run.getAttribute("aria-label")).toBe("Stop");
    expect(domMod.run.dataset.state).toBe("stop");
    expect(domMod.chat.getAttribute("aria-busy")).toBe("true");

    // First token draws immediately
    workerInstance.emitMessage({ type: "token", text: "Hello ", load: modelMod.loads });
    expect(bubble.textContent).toBe("Hello ");
    expect(answerMod.written).toBe("Hello ");

    // Chunk progress updates statusText when count > 1
    workerInstance.emitMessage({ type: "chunk", index: 2, count: 3, load: modelMod.loads });
    expect(domMod.statusText.textContent).toContain("3 of 3");

    // Subsequent tokens buffer until 8-token / 32ms flush or done
    workerInstance.emitMessage({ type: "token", text: "world!", load: modelMod.loads });
    workerInstance.emitMessage({ type: "withdrawn", characters: 1, load: modelMod.loads });
    expect(answerMod.written).toBe("Hello world");
    expect(bubble.textContent).toBe("Hello world");

    workerInstance.emitMessage({ type: "cut", load: modelMod.loads });
    expect(answerMod.written).toContain("Hello world");

    // Done flushes, resets generating state, and appends meta + first-inference hint
    workerInstance.emitMessage({
      type: "done",
      load: modelMod.loads,
      tokens: 12,
      prompt_tokens: 4,
      tokens_per_second: 18.5,
      prompt_tokens_per_second: 33.3,
      first_token_seconds: 0.12,
      thought: null,
      thought_cut: false,
      threads: 4,
      gpu: "WebGPU",
      seconds: 0.65,
    });

    expect(answerMod.generating).toBe(false);
    expect(storeMod.isGenerating.value).toBe(false);
    expect(domMod.run.getAttribute("aria-label")).toBe("Run");
    expect(domMod.run.dataset.state).toBe("send");
    expect(domMod.chat.getAttribute("aria-busy")).toBe("false");
    expect(bubbleHost.querySelector("details.meta")).not.toBeNull();
    expect(bubbleHost.querySelector(".first-inference-hint")).not.toBeNull();
  });

  it("separates thinking fold from answer content and preserves user toggle", async () => {
    const drawMod = await import("../../src/page/draw.ts");
    const bubbleHost = drawMod.message("model", "...");
    const bubble = bubbleHost.firstElementChild;
    expect(bubble).not.toBeNull();
    if (!bubble) return;

    // While inside <think>, fold is open and answer div is empty
    drawMod.drawAnswer(bubble, "<think>Checking step 1", { markdown: true, thinking: false });
    const fold = bubble.querySelector(":scope > details.thought");
    const answerEl = bubble.querySelector(":scope > div.answer");
    expect(fold).not.toBeNull();
    expect(fold instanceof FakeHTMLDetailsElement && fold.open).toBe(true);
    expect(fold?.querySelector("summary")?.textContent).toBe("Thinking…");
    expect(answerEl?.textContent).toBe("");

    // Once </think> closes, fold auto-closes and answer renders
    drawMod.drawAnswer(bubble, "<think>Checking step 1</think>Final answer.", { markdown: true, thinking: false });
    expect(fold instanceof FakeHTMLDetailsElement && fold.open).toBe(false);
    expect(fold?.querySelector("summary")?.textContent).toBe("Thought");
    expect(answerEl?.textContent).toBe("Final answer.");

    // thoughtSaid updates summary with token stats
    drawMod.thoughtSaid(bubble, { thought: 9, thought_cut: false });
    expect(fold?.querySelector("summary")?.textContent).toBe("Thought for 9 tokens");

    // User-touched fold is not overridden on subsequent draws
    const bubbleHost2 = drawMod.message("model", "...");
    const bubble2 = bubbleHost2.firstElementChild;
    expect(bubble2).not.toBeNull();
    if (!bubble2) return;
    drawMod.drawAnswer(bubble2, "<think>Reasoning", { markdown: true, thinking: false });
    const fold2 = bubble2.querySelector(":scope > details.thought");
    fold2?.querySelector("summary")?.click();
    drawMod.drawAnswer(bubble2, "<think>Reasoning</think>Done", { markdown: true, thinking: false });
    expect(fold2 instanceof FakeHTMLDetailsElement && fold2.open).toBe(true);
  });

  it("handles cancelLoad stop/abort and ignores stale load messages", async () => {
    await import("../../src/page/receiver.ts");
    const domMod = await import("../../src/page/dom.ts");
    const modelMod = await import("../../src/page/model.ts");

    domMod.progress.hidden = false;
    domMod.cancelLoad.hidden = false;
    domMod.select.disabled = true;
    domMod.files.disabled = true;

    domMod.cancelLoad.click();

    expect(domMod.cancelLoad.hidden).toBe(true);
    expect(domMod.progress.hidden).toBe(true);
    expect(domMod.progress.getAttribute("aria-busy")).toBe("false");
    expect(domMod.select.disabled).toBe(false);
    expect(domMod.files.disabled).toBe(false);
    expect(workerInstance.posted).toContainEqual({ type: "cancel" });

    // Late progress for cancelled load is ignored
    workerInstance.emitMessage({
      type: "progress",
      load: modelMod.loads,
      received: 50,
      total: 100,
      perSecond: 10,
      text: "Downloading",
    });
    expect(domMod.progress.hidden).toBe(true);
  });

  it("recovers cleanly on worker error and worker crash, removing empty bubbles and showing recovery actions", async () => {
    await import("../../src/page/receiver.ts");
    const answerMod = await import("../../src/page/answer.ts");
    const drawMod = await import("../../src/page/draw.ts");
    const domMod = await import("../../src/page/dom.ts");
    const modelMod = await import("../../src/page/model.ts");

    vi.spyOn(console, "error").mockImplementation(() => undefined);

    // Case 1: Error before first token removes empty "..." placeholder bubble
    const emptyBubbleHost = drawMod.message("model", "...");
    const emptyBubble = emptyBubbleHost.firstElementChild;
    expect(emptyBubble).not.toBeNull();
    if (!emptyBubble) return;

    answerMod.answerBegan(
      Object.assign(emptyBubbleHost),
      { steps: 32 },
      128,
      () => 1,
      { markdown: false, thinking: false },
    );

    workerInstance.emitMessage({
      type: "error",
      load: modelMod.loads,
      message: "Out of memory allocating tensor",
      memory: true,
      heap: 1024,
      weights: 2048,
      stack: "Error: OOM",
      reloading: false,
      pyodide: false,
    });

    expect(answerMod.generating).toBe(false);
    expect(emptyBubbleHost.parentNode).toBeNull();
    expect(domMod.chat.querySelectorAll(".message.model.error").length).toBe(1);
    expect(domMod.chat.querySelectorAll(".recovery-btn").length).toBeGreaterThan(0);
    expect(domMod.run.dataset.state).toBe("send");

    // Case 2: worker.onerror unsticks UI and surfaces crash recovery actions
    domMod.progress.hidden = false;
    domMod.cancelLoad.hidden = false;
    domMod.select.disabled = true;
    workerInstance.emitError("Worker terminated unexpectedly");
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(domMod.progress.hidden).toBe(true);
    expect(domMod.cancelLoad.hidden).toBe(true);
    expect(domMod.select.disabled).toBe(false);
    expect(domMod.chat.querySelectorAll(".message.model.error").length).toBe(2);
  });
});
