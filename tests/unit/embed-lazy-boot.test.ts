import { afterEach, describe, expect, it, vi } from "vitest";
if (typeof globalThis.HTMLElement === "undefined") {
  Object.defineProperty(globalThis, "HTMLElement", { value: class {}, configurable: true });
}
const { isLazyBootEnabled, observeLazyBoot } = await import("../../src/page/embed-element.ts");

interface MockObserverRecord {
  callback: IntersectionObserverCallback;
  options: IntersectionObserverInit | undefined;
  observed: Element[];
  disconnectCalls: number;
  instance: IntersectionObserver;
}

function installMockIntersectionObserver(): MockObserverRecord[] {
  const records: MockObserverRecord[] = [];

  class MockIntersectionObserver implements IntersectionObserver {
    readonly root: Element | Document | null;
    readonly rootMargin: string;
    readonly scrollMargin: string;
    readonly thresholds: ReadonlyArray<number>;
    private readonly record: MockObserverRecord;

    constructor(callback: IntersectionObserverCallback, options?: IntersectionObserverInit) {
      this.root = options?.root ?? null;
      this.rootMargin = options?.rootMargin ?? "0px";
      this.scrollMargin = "0px";
      const rawThreshold = options?.threshold ?? 0;
      this.thresholds = Array.isArray(rawThreshold) ? rawThreshold : [rawThreshold];
      this.record = {
        callback,
        options,
        observed: [],
        disconnectCalls: 0,
        instance: this,
      };
      records.push(this.record);
    }

    observe(target: Element): void {
      this.record.observed.push(target);
    }

    unobserve(_target: Element): void {
      return;
    }

    disconnect(): void {
      this.record.disconnectCalls += 1;
    }

    takeRecords(): IntersectionObserverEntry[] {
      return [];
    }
  }

  vi.stubGlobal("IntersectionObserver", MockIntersectionObserver);
  return records;
}

function makeEntry(target: Element, isIntersecting: boolean): IntersectionObserverEntry {
  return {
    target,
    isIntersecting,
    intersectionRatio: isIntersecting ? 1 : 0,
    boundingClientRect: {} as DOMRectReadOnly,
    intersectionRect: {} as DOMRectReadOnly,
    rootBounds: null,
    time: 0,
  };
}

function makeFakeElement(attrs: Record<string, string> = {}): Pick<Element, "hasAttribute" | "getAttribute"> {
  return {
    hasAttribute: (name: string) => Object.prototype.hasOwnProperty.call(attrs, name),
    getAttribute: (name: string) => (Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null),
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("T1490: embed-element lazy-boot (IntersectionObserver)", () => {
  it("defers onVisible until intersection (isIntersecting: true), fires once, and disconnects the observer", () => {
    const records = installMockIntersectionObserver();
    const el = {} as Element;
    const onVisible = vi.fn();

    observeLazyBoot(el, onVisible, { rootMargin: "100px" });

    expect(records).toHaveLength(1);
    const rec = records[0];
    expect(rec.observed).toEqual([el]);
    expect(rec.options).toEqual({ rootMargin: "100px" });
    expect(onVisible).not.toHaveBeenCalled();
    expect(rec.disconnectCalls).toBe(0);

    rec.callback([makeEntry(el, true)], rec.instance);
    expect(onVisible).toHaveBeenCalledTimes(1);
    expect(rec.disconnectCalls).toBe(1);

    // Subsequent intersection notifications must not re-fire onVisible
    rec.callback([makeEntry(el, true)], rec.instance);
    expect(onVisible).toHaveBeenCalledTimes(1);
    expect(rec.disconnectCalls).toBe(1);
  });

  it("does not trigger boot for non-intersecting entries (isIntersecting: false)", () => {
    const records = installMockIntersectionObserver();
    const el = {} as Element;
    const onVisible = vi.fn();

    observeLazyBoot(el, onVisible);

    const rec = records[0];
    rec.callback([makeEntry(el, false)], rec.instance);

    expect(onVisible).not.toHaveBeenCalled();
    expect(rec.disconnectCalls).toBe(0);
  });

  it("cleanup disconnects the observer before intersection so onVisible never runs", () => {
    const records = installMockIntersectionObserver();
    const el = {} as Element;
    const onVisible = vi.fn();

    const cleanup = observeLazyBoot(el, onVisible);
    const rec = records[0];

    cleanup();
    expect(rec.disconnectCalls).toBe(1);

    // Idempotent cleanup
    cleanup();
    expect(rec.disconnectCalls).toBe(1);

    // Even if a stale callback fires after cleanup, onVisible must not run
    rec.callback([makeEntry(el, true)], rec.instance);
    expect(onVisible).not.toHaveBeenCalled();
  });

  it("falls back immediately when IntersectionObserver is unavailable", () => {
    vi.stubGlobal("IntersectionObserver", undefined);
    const el = {} as Element;
    const onVisible = vi.fn();

    const cleanup = observeLazyBoot(el, onVisible);

    expect(onVisible).toHaveBeenCalledTimes(1);
    expect(() => cleanup()).not.toThrow();
  });

  it('parses lazy and boot="visible" opt-in attributes accurately', () => {
    expect(isLazyBootEnabled(makeFakeElement({}))).toBe(false);
    expect(isLazyBootEnabled(makeFakeElement({ lazy: "" }))).toBe(true);
    expect(isLazyBootEnabled(makeFakeElement({ lazy: "true" }))).toBe(true);
    expect(isLazyBootEnabled(makeFakeElement({ lazy: "false" }))).toBe(false);
    expect(isLazyBootEnabled(makeFakeElement({ lazy: "0" }))).toBe(false);
    expect(isLazyBootEnabled(makeFakeElement({ boot: "visible" }))).toBe(true);
    expect(isLazyBootEnabled(makeFakeElement({ boot: "eager" }))).toBe(false);
  });
});
