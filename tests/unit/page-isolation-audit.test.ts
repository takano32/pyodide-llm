// T2035: Audit & behavioral unit tests for src/page/isolation.ts — COOP/COEP
// cross-origin isolation lifecycle, reload-loop prevention, offline precaching,
// zero-import lazy-load boundary, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { isolating, unregistered } from "../../src/page/isolation.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/page/isolation.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function makeMemoryStorage(initial: Record<string, string> = {}) {
  const store = new Map<string, string>(Object.entries(initial));
  return {
    getItem(key: string): string | null {
      return store.get(key) ?? null;
    },
    setItem(key: string, value: string): void {
      store.set(key, String(value));
    },
    removeItem(key: string): void {
      store.delete(key);
    },
    clear(): void {
      store.clear();
    },
    get size(): number {
      return store.size;
    },
  };
}

interface EnvStubOptions {
  hasServiceWorker?: boolean;
  crossOriginIsolated?: boolean;
  sessionData?: Record<string, string>;
  registerThrows?: boolean;
  controllerPostMessage?: (msg: unknown) => void;
  registrations?: Array<{ unregister: () => Promise<boolean> }>;
  navType?: string;
}

function stubIsolationEnv(opts: EnvStubOptions = {}) {
  const registeredCalls: Array<{ url: string; scope: string | undefined }> = [];
  const reload = vi.fn();
  const storage = makeMemoryStorage(opts.sessionData);
  const registrations = opts.registrations ?? [];

  vi.stubGlobal("__BUILD__", "testbuild");
  vi.stubGlobal("sessionStorage", storage);
  vi.stubGlobal("location", { pathname: "/app/", reload });
  vi.stubGlobal("self", { crossOriginIsolated: opts.crossOriginIsolated ?? false });
  vi.stubGlobal("document", {
    querySelectorAll: () => [],
  });
  class FakePerformanceNavigationTiming {
    type: string;
    constructor(type: string) {
      this.type = type;
    }
  }
  vi.stubGlobal("PerformanceNavigationTiming", FakePerformanceNavigationTiming);
  vi.stubGlobal("performance", {
    getEntriesByType: () => (opts.navType ? [new FakePerformanceNavigationTiming(opts.navType)] : []),
  });

  if (opts.hasServiceWorker === false) {
    vi.stubGlobal("navigator", {});
  } else {
    const sw = {
      controller: opts.controllerPostMessage ? { postMessage: opts.controllerPostMessage } : null,
      ready: Promise.resolve({}),
      async getRegistrations() {
        return registrations;
      },
      async register(url: string, regOpts?: { scope?: string }) {
        if (opts.registerThrows) throw new Error("SW registration blocked");
        registeredCalls.push({ url, scope: regOpts?.scope });
        return {};
      },
    };
    vi.stubGlobal("navigator", { serviceWorker: sw });
  }

  return { registeredCalls, reload, storage };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("src/page/isolation.ts static audit contracts (T2035)", () => {
  it("has zero imports (strict lazy-load boundary) and zero DOM/CSS/i18n UI leakage", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/^\s*import\s+/m);
    expect(clean).not.toContain("createElement");
    expect(clean).not.toContain("innerHTML");
    expect(clean).not.toContain("style.");
  });

  it("satisfies strict TypeScript cleanliness (zero any, @ts-ignore, as casts, or non-null assertions)", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
  });
});

describe("src/page/isolation.ts unregistered() and isolating() behavior (T2035)", () => {
  it("unregisters every active Service Worker registration sequentially", async () => {
    const order: number[] = [];
    stubIsolationEnv({
      registrations: [
        {
          async unregister() {
            order.push(1);
            return true;
          },
        },
        {
          async unregister() {
            order.push(2);
            return true;
          },
        },
      ],
    });
    await unregistered();
    expect(order).toEqual([1, 2]);
  });

  it("returns false cleanly when navigator.serviceWorker is unavailable or register() throws", async () => {
    stubIsolationEnv({ hasServiceWorker: false });
    expect(await isolating({ off: false, fallback: "unregisters", offline: () => true })).toBe(false);

    stubIsolationEnv({ registerThrows: true });
    expect(await isolating({ off: false, fallback: "unregisters", offline: () => true })).toBe(false);
  });

  it("handles ?coi=off and fallback modes ('unregisters' vs 'stays') without infinite reloads", async () => {
    const unregA = vi.fn(async () => true);
    const envA = stubIsolationEnv({
      crossOriginIsolated: false,
      registrations: [{ unregister: unregA }],
    });
    expect(await isolating({ off: true, fallback: "unregisters", offline: () => true })).toBe(false);
    expect(unregA).toHaveBeenCalledTimes(1);
    expect(envA.reload).not.toHaveBeenCalled();

    const unregB = vi.fn(async () => true);
    const envB = stubIsolationEnv({
      crossOriginIsolated: true,
      registrations: [{ unregister: unregB }],
    });
    expect(await isolating({ off: true, fallback: "unregisters", offline: () => true })).toBe(true);
    expect(unregB).toHaveBeenCalledTimes(1);
    expect(envB.reload).toHaveBeenCalledTimes(1);

    // On a reload navigation with ?coi=off while still isolated, do not loop-reload
    const envReload = stubIsolationEnv({
      crossOriginIsolated: true,
      navType: "reload",
      registrations: [{ unregister: vi.fn(async () => true) }],
    });
    expect(await isolating({ off: true, fallback: "unregisters", offline: () => true })).toBe(false);
    expect(envReload.reload).not.toHaveBeenCalled();

    const unregC = vi.fn(async () => true);
    const envC = stubIsolationEnv({
      sessionData: { "coi-fallback": "1" },
      registrations: [{ unregister: unregC }],
    });
    expect(await isolating({ off: false, fallback: "stays", offline: () => true })).toBe(false);
    expect(unregC).not.toHaveBeenCalled();
    expect(envC.registeredCalls).toHaveLength(0);
  });

  it("registers coi.js with offline flag, precaches shell when isolated, and reloads at most once per tab", async () => {
    const posted: unknown[] = [];
    const envIsolated = stubIsolationEnv({
      crossOriginIsolated: true,
      controllerPostMessage: (msg) => posted.push(msg),
    });
    expect(await isolating({ off: false, fallback: "unregisters", offline: () => true })).toBe(false);
    expect(envIsolated.registeredCalls).toHaveLength(1);
    expect(envIsolated.registeredCalls[0].url).toContain("coi.js?v=testbuild");
    expect(envIsolated.registeredCalls[0].url).not.toContain("&offline=0");
    expect(posted).toHaveLength(1);

    const postedNoOffline: unknown[] = [];
    const envNoOffline = stubIsolationEnv({
      crossOriginIsolated: true,
      controllerPostMessage: (msg) => postedNoOffline.push(msg),
    });
    expect(await isolating({ off: false, fallback: "unregisters", offline: () => false })).toBe(false);
    expect(envNoOffline.registeredCalls[0].url).toContain("&offline=0");
    expect(postedNoOffline).toHaveLength(0);

    // First unisolated visit reloads once and marks sessionStorage['coi-reloaded'] = '1'
    const envFirst = stubIsolationEnv({ crossOriginIsolated: false });
    expect(await isolating({ off: false, fallback: "unregisters", offline: () => true })).toBe(true);
    expect(envFirst.storage.getItem("coi-reloaded")).toBe("1");
    expect(envFirst.reload).toHaveBeenCalledTimes(1);

    // Second unisolated visit in same tab does NOT reload again
    const envSecond = stubIsolationEnv({
      crossOriginIsolated: false,
      sessionData: { "coi-reloaded": "1" },
    });
    expect(await isolating({ off: false, fallback: "unregisters", offline: () => true })).toBe(false);
    expect(envSecond.reload).not.toHaveBeenCalled();
  });
});
