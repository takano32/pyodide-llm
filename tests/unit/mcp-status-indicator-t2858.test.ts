// tests/unit/mcp-status-indicator-t2858.test.ts (T2858):
// Unit tests for MCP server connection status indicator (connected / disconnected / error)
// formatting, accessible attributes, and DOM updates in src/page/settings.ts.

import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

class FakeClassList {
  private readonly items = new Set<string>();

  setFromString(value: string): void {
    this.items.clear();
    for (const token of value.split(/\s+/)) {
      if (token) this.items.add(token);
    }
  }

  toString(): string {
    return [...this.items].join(" ");
  }

  toggle(token: string, force?: boolean): boolean {
    if (force === undefined) {
      if (this.items.has(token)) {
        this.items.delete(token);
        return false;
      }
      this.items.add(token);
      return true;
    }
    if (force) {
      this.items.add(token);
      return true;
    }
    this.items.delete(token);
    return false;
  }

  contains(token: string): boolean {
    return this.items.has(token);
  }
}

class FakeElement {
  readonly tagName: string;
  id = "";
  private _className = "";
  type = "";
  name = "";
  value = "";
  max = "";
  checked = false;
  disabled = false;
  textContent: string | null = "";
  dataset: Record<string, string | undefined> = {};
  style: Record<string, string> = {};
  readonly classList = new FakeClassList();
  readonly children: FakeElement[] = [];
  private readonly attrs = new Map<string, string>();
  onclick: (() => void) | null = null;
  oninput: (() => void) | null = null;
  onchange: (() => void) | null = null;
  onblur: (() => void) | null = null;

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  get className(): string {
    return this._className;
  }

  set className(value: string) {
    this._className = value;
    this.classList.setFromString(value);
  }

  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
  }

  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  appendChild(child: FakeElement): FakeElement {
    this.children.push(child);
    return child;
  }

  addEventListener(): void {}
  focus(): void {}
  blur(): void {}

  getBoundingClientRect(): { left: number; top: number } {
    return { left: 10, top: 200 };
  }

  querySelector(selector: string): FakeElement | null {
    if (selector.startsWith("#")) {
      const targetId = selector.slice(1);
      return this.find((el) => el.id === targetId);
    }
    if (selector.startsWith(".")) {
      const cls = selector.slice(1);
      return this.find((el) => el.classList.contains(cls));
    }
    return null;
  }

  private find(predicate: (el: FakeElement) => boolean): FakeElement | null {
    for (const child of this.children) {
      if (predicate(child)) return child;
      const nested = child.find(predicate);
      if (nested) return nested;
    }
    return null;
  }
}

class FakeInputElement extends FakeElement {}
class FakeSelectElement extends FakeElement {}
class FakeTextAreaElement extends FakeElement {}
class FakeButtonElement extends FakeElement {}
class FakeProgressElement extends FakeElement {}

function createElementByIdMap(): {
  root: FakeElement;
  settingsEl: FakeElement;
  byId: Map<string, FakeElement>;
} {
  const root = new FakeElement("body");
  const settingsEl = new FakeElement("div");
  settingsEl.id = "settings";
  root.appendChild(settingsEl);

  const byId = new Map<string, FakeElement>([["settings", settingsEl]]);

  const inputIds = [
    "steps",
    "temperature",
    "topp",
    "penalty",
    "frequency-penalty",
    "mirostat-tau",
    "seed",
    "files",
    "mirostat-mode",
    "stop-strings",
  ];
  for (const id of inputIds) {
    const el = new FakeInputElement("input");
    el.id = id;
    byId.set(id, el);
  }

  const outputIds = [
    "steps-value",
    "temperature-value",
    "topp-value",
    "penalty-value",
    "frequency-penalty-value",
    "mirostat-tau-value",
    "status",
    "status-text",
    "chat",
    "cancel-load",
    "active-model-id",
    "active-model-name",
    "settings-open",
    "settings-reset",
    "seed-clear",
  ];
  for (const id of outputIds) {
    const el = new FakeElement("span");
    el.id = id;
    byId.set(id, el);
  }

  for (const id of ["model", "reasoning-effort"]) {
    const el = new FakeSelectElement("select");
    el.id = id;
    byId.set(id, el);
  }

  const promptEl = new FakeTextAreaElement("textarea");
  promptEl.id = "prompt";
  byId.set("prompt", promptEl);

  const runEl = new FakeButtonElement("button");
  runEl.id = "run";
  byId.set("run", runEl);

  const progressEl = new FakeProgressElement("progress");
  progressEl.id = "progress";
  byId.set("progress", progressEl);

  return { root, settingsEl, byId };
}

type SettingsModule = typeof import("../../src/page/settings.ts");

let settingsMod: SettingsModule;
let rootEl: FakeElement;
let settingsEl: FakeElement;

const savedGlobals: {
  document: unknown;
  HTMLElement: unknown;
  HTMLInputElement: unknown;
  HTMLSelectElement: unknown;
  HTMLTextAreaElement: unknown;
  HTMLButtonElement: unknown;
  HTMLProgressElement: unknown;
  location: unknown;
  history: unknown;
  innerHeight: unknown;
} = {
  document: Reflect.get(globalThis, "document"),
  HTMLElement: Reflect.get(globalThis, "HTMLElement"),
  HTMLInputElement: Reflect.get(globalThis, "HTMLInputElement"),
  HTMLSelectElement: Reflect.get(globalThis, "HTMLSelectElement"),
  HTMLTextAreaElement: Reflect.get(globalThis, "HTMLTextAreaElement"),
  HTMLButtonElement: Reflect.get(globalThis, "HTMLButtonElement"),
  HTMLProgressElement: Reflect.get(globalThis, "HTMLProgressElement"),
  location: Reflect.get(globalThis, "location"),
  history: Reflect.get(globalThis, "history"),
  innerHeight: Reflect.get(globalThis, "innerHeight"),
};

beforeAll(async () => {
  const domState = createElementByIdMap();
  rootEl = domState.root;
  settingsEl = domState.settingsEl;
  const { byId } = domState;

  const fakeDoc = {
    activeElement: null,
    getElementById(id: string): FakeElement | null {
      return byId.get(id) ?? null;
    },
    querySelector(selector: string): FakeElement | null {
      if (selector === "#settings") return settingsEl;
      return rootEl.querySelector(selector);
    },
    querySelectorAll(): FakeElement[] {
      return [];
    },
    createElement(tag: string): FakeElement {
      return new FakeElement(tag);
    },
  };

  Object.assign(globalThis, {
    document: fakeDoc,
    HTMLElement: FakeElement,
    HTMLInputElement: FakeInputElement,
    HTMLSelectElement: FakeSelectElement,
    HTMLTextAreaElement: FakeTextAreaElement,
    HTMLButtonElement: FakeButtonElement,
    HTMLProgressElement: FakeProgressElement,
    location: { href: "https://example.test/", assign: vi.fn() },
    history: { replaceState: vi.fn() },
    innerHeight: 800,
  });

  vi.doMock("../../src/page/target.ts", () => ({ showTarget: vi.fn() }));
  vi.doMock("../../src/page/image.ts", () => ({ showVision: vi.fn() }));

  settingsMod = await import("../../src/page/settings.ts");
});

afterAll(() => {
  vi.doUnmock("../../src/page/target.ts");
  vi.doUnmock("../../src/page/image.ts");
  Object.assign(globalThis, savedGlobals);
});

beforeEach(() => {
  settingsEl.children.length = 0;
  settingsMod.setMcpStatus({ state: "disconnected" });
});

describe("T2858: MCP server connection status indicator in settings", () => {
  it("formats connected, disconnected, and error states with accessible labels and badges", () => {
    const connected = settingsMod.formatMcpStatus({
      state: "connected",
      serverName: "filesystem",
      toolCount: 4,
    });
    expect(connected.state).toBe("connected");
    expect(connected.badgeText).toBe("接続中");
    expect(connected.label).toBe("Connected");
    expect(connected.className).toBe("mcp-status-badge is-connected");
    expect(connected.detailText).toBe("filesystem · 4 tools");
    expect(connected.ariaLabel).toContain("接続中");
    expect(connected.ariaLabel).toContain("filesystem · 4 tools");

    const disconnected = settingsMod.formatMcpStatus({ state: "disconnected" });
    expect(disconnected.badgeText).toBe("切断");
    expect(disconnected.className).toBe("mcp-status-badge is-disconnected");
    expect(disconnected.detailText).toBe("No active MCP server");

    const errored = settingsMod.formatMcpStatus({
      state: "error",
      serverName: "github-mcp",
      detail: "CORS blocked",
    });
    expect(errored.badgeText).toBe("エラー");
    expect(errored.className).toBe("mcp-status-badge is-error");
    expect(errored.detailText).toBe("github-mcp · CORS blocked");
    expect(errored.ariaLabel).toContain("エラー");
    expect(errored.ariaLabel).toContain("CORS blocked");
  });

  it("creates and updates #mcp-status-indicator inside #settings with role=status", () => {
    const connected = settingsMod.setMcpStatus({
      state: "connected",
      serverName: "local-tools",
      toolCount: 2,
    });
    expect(connected.state).toBe("connected");
    expect(settingsMod.getMcpStatus()).toEqual({
      state: "connected",
      serverName: "local-tools",
      toolCount: 2,
    });

    const indicator = settingsEl.querySelector("#mcp-status-indicator");
    expect(indicator).not.toBeNull();
    expect(indicator?.dataset.mcpState).toBe("connected");
    expect(indicator?.getAttribute("role")).toBe("status");
    expect(indicator?.getAttribute("aria-live")).toBe("polite");
    expect(indicator?.getAttribute("aria-label")).toContain("local-tools");

    const badge = indicator?.querySelector(".mcp-status-badge");
    const detail = indicator?.querySelector(".mcp-status-detail");
    expect(badge?.textContent).toBe("接続中");
    expect(badge?.className).toBe("mcp-status-badge is-connected");
    expect(detail?.textContent).toBe("local-tools · 2 tools");

    // Transitions cleanly to error and disconnected without duplicating the row.
    settingsMod.setMcpStatus({
      state: "error",
      serverName: "local-tools",
      detail: "Timed out",
    });
    expect(settingsEl.children).toHaveLength(1);
    expect(indicator?.dataset.mcpState).toBe("error");
    expect(badge?.textContent).toBe("エラー");
    expect(badge?.className).toBe("mcp-status-badge is-error");
    expect(detail?.textContent).toBe("local-tools · Timed out");

    settingsMod.setMcpStatus({ state: "disconnected" });
    expect(indicator?.dataset.mcpState).toBe("disconnected");
    expect(badge?.textContent).toBe("切断");
    expect(detail?.textContent).toBe("No active MCP server");
  });

  it("refreshes the MCP status indicator when showSettings() runs", () => {
    settingsMod.setMcpStatus({ state: "error", detail: "Handshake failed" });
    settingsEl.children.length = 0;

    settingsMod.showSettings();
    const indicator = settingsEl.querySelector("#mcp-status-indicator");
    expect(indicator?.dataset.mcpState).toBe("error");
    expect(indicator?.querySelector(".mcp-status-badge")?.textContent).toBe("エラー");
    expect(indicator?.querySelector(".mcp-status-detail")?.textContent).toBe("Handshake failed");
  });
});
