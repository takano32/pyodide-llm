// T2384: Audit & regression tests for src/runtime/benchmark/memory.ts —
// measurement precision, boundary & error resilience, mobile low-memory execution,
// timeout/visibility cancellation integration, JSON schema integrity, and strict TS compliance.

import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { holdMemory, MEMORY_STEP, memoryLimit, readMark } from "../../src/benchmark/page-memory.ts";
import type { Answer, MemoryGrown, ToMemory } from "../../src/runtime/contracts/benchmark.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/runtime/benchmark/memory.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");
const PAGE = 65536;

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isAnswerMemoryGrown(value: unknown): value is Answer<MemoryGrown> {
  if (!isRecord(value)) return false;
  if ("error" in value) {
    return typeof value.error === "string" && value.error.length > 0;
  }
  if ("result" in value && isRecord(value.result)) {
    const res = value.result;
    const heldOk = typeof res.held === "number" && Number.isFinite(res.held) && res.held >= 0;
    const maxOk =
      res.maximum === null ||
      (typeof res.maximum === "number" && Number.isFinite(res.maximum) && res.maximum >= 0);
    const refusedOk = res.refused === undefined || typeof res.refused === "string";
    return heldOk && maxOk && refusedOk;
  }
  return false;
}

interface WorkerHarness {
  send: (data: unknown) => Answer<MemoryGrown>;
  messages: Answer<MemoryGrown>[];
}

async function loadMemoryWorker(): Promise<WorkerHarness> {
  vi.resetModules();
  const messages: Answer<MemoryGrown>[] = [];
  let handler: ((event: { data: unknown }) => void) | undefined;

  vi.stubGlobal("postMessage", (payload: unknown) => {
    if (!isAnswerMemoryGrown(payload)) {
      throw new Error(`Unexpected worker payload shape: ${JSON.stringify(payload)}`);
    }
    messages.push(payload);
  });

  // Intercept global onmessage assignment made by the worker script at module evaluation time.
  const prevDescriptor = Object.getOwnPropertyDescriptor(globalThis, "onmessage");
  Object.defineProperty(globalThis, "onmessage", {
    configurable: true,
    enumerable: true,
    get: () => handler,
    set: (fn: unknown) => {
      if (typeof fn === "function") {
        handler = (event: { data: unknown }) => {
          Reflect.apply(fn, globalThis, [event]);
        };
      }
    },
  });

  try {
    await import("../../src/runtime/benchmark/memory.ts");
  } finally {
    if (prevDescriptor) {
      Object.defineProperty(globalThis, "onmessage", prevDescriptor);
    } else {
      Reflect.deleteProperty(globalThis, "onmessage");
    }
  }

  return {
    messages,
    send: (data: unknown): Answer<MemoryGrown> => {
      if (!handler) {
        throw new Error("memory.ts did not register an onmessage handler");
      }
      const before = messages.length;
      handler({ data });
      const reply = messages[before];
      if (!reply) {
        throw new Error("memory.ts did not post a response message");
      }
      return reply;
    },
  };
}

function createMemoryStorage(): {
  getItem: (key: string) => string | null;
  setItem: (key: string, value: string) => void;
  removeItem: (key: string) => void;
  snapshot: () => Map<string, string>;
} {
  const store = new Map<string, string>();
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, value);
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
    snapshot: () => new Map(store),
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("src/runtime/benchmark/memory.ts strict TypeScript & static contracts (T2384)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, or as casts, and uses Answer<MemoryGrown>", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(SOURCE).toContain("satisfies Answer<MemoryGrown>");
    expect(SOURCE).toContain("const PAGE = 65536;");
  });

  it("fills only incremental pages with xorshift32 to defeat mobile memory compression in O(delta)", () => {
    expect(SOURCE).toContain("new Uint32Array(memory.buffer, filled, (to - filled) / 4)");
    expect(SOURCE).toContain("x ^= x << 13;");
    expect(SOURCE).toContain("x ^= x >>> 17;");
    expect(SOURCE).toContain("x ^= x << 5;");
    expect(SOURCE).toContain("filled = to;");
  });
});

describe("src/runtime/benchmark/memory.ts runtime precision & boundary conditions (T2384)", () => {
  it("grows WebAssembly.Memory incrementally with page-aligned maximum and idempotent zero-delta step", async () => {
    const worker = await loadMemoryWorker();

    // Limit is not a multiple of PAGE: maximum must round up via Math.ceil(limit / PAGE) * PAGE.
    const limit = 3 * PAGE + 1;
    const expectedMax = 4 * PAGE;

    const step1 = worker.send({ step: "grow", to: PAGE, limit } satisfies ToMemory);
    expect(step1).toEqual({ result: { held: PAGE, maximum: expectedMax } });

    const step2 = worker.send({ step: "grow", to: 3 * PAGE, limit } satisfies ToMemory);
    expect(step2).toEqual({ result: { held: 3 * PAGE, maximum: expectedMax } });

    // Idempotent zero-delta grow (to === filled) succeeds without corrupting held bytes.
    const stepSame = worker.send({ step: "grow", to: 3 * PAGE, limit } satisfies ToMemory);
    expect(stepSame).toEqual({ result: { held: 3 * PAGE, maximum: expectedMax } });
  });

  it("reports refused without losing previously held bytes when exceeding configured maximum", async () => {
    const worker = await loadMemoryWorker();
    const limit = 2 * PAGE;

    const ok = worker.send({ step: "grow", to: 2 * PAGE, limit } satisfies ToMemory);
    expect(ok).toEqual({ result: { held: 2 * PAGE, maximum: 2 * PAGE } });

    const refused = worker.send({ step: "grow", to: 3 * PAGE, limit } satisfies ToMemory);
    expect(refused.error).toBeUndefined();
    expect(refused.result?.held).toBe(2 * PAGE);
    expect(refused.result?.maximum).toBe(2 * PAGE);
    expect(refused.result?.refused).toMatch(/RangeError:/);

    // JSON round-trip integrity for refused response.
    const roundTripped: unknown = JSON.parse(JSON.stringify(refused));
    expect(isAnswerMemoryGrown(roundTripped)).toBe(true);
    expect(roundTripped).toEqual(refused);
  });

  it("falls back to unbounded WebAssembly.Memory with maximum: null when requested maximum is rejected", async () => {
    const worker = await loadMemoryWorker();

    // Exceeds WebAssembly 32-bit page maximum (65536 pages = 4 GiB), forcing fallback to { initial: 0 }.
    const impossibleLimit = 100_000 * PAGE;
    const reply = worker.send({ step: "grow", to: PAGE, limit: impossibleLimit } satisfies ToMemory);

    expect(reply).toEqual({ result: { held: PAGE, maximum: null } });

    const roundTripped: unknown = JSON.parse(JSON.stringify(reply));
    expect(isAnswerMemoryGrown(roundTripped)).toBe(true);
    expect(roundTripped).toEqual(reply);
  });

  it("handles unknown steps, negative-delta shrink attempts, and malformed messages cleanly", async () => {
    const worker = await loadMemoryWorker();

    const unknownStep = worker.send({ step: "bogus" });
    expect(unknownStep.result).toBeUndefined();
    expect(unknownStep.error).toBe("no step bogus here");

    const malformed = worker.send(null);
    expect(malformed.result).toBeUndefined();
    expect(malformed.error).toMatch(/TypeError:/);

    // Grow to 2 pages, then attempt shrinking to 1 page -> refused cleanly while preserving held.
    const grown = worker.send({ step: "grow", to: 2 * PAGE, limit: 4 * PAGE } satisfies ToMemory);
    expect(grown).toEqual({ result: { held: 2 * PAGE, maximum: 4 * PAGE } });

    const shrink = worker.send({ step: "grow", to: PAGE, limit: 4 * PAGE } satisfies ToMemory);
    expect(shrink.error).toBeUndefined();
    expect(shrink.result?.held).toBe(2 * PAGE);
    expect(shrink.result?.maximum).toBe(4 * PAGE);
    expect(shrink.result?.refused).toBeDefined();
  });
});

describe("mobile low-memory execution, cancellation, and JSON schema integration (T2384)", () => {
  it("clamps ?memoryMB= to safe step multiples and stops cleanly on hidden/visibility cancellation", async () => {
    expect(memoryLimit("1")).toBe(MEMORY_STEP);
    expect(memoryLimit("64")).toBe(MEMORY_STEP);
    expect(memoryLimit("100")).toBe(MEMORY_STEP);
    expect(memoryLimit("128")).toBe(2 * MEMORY_STEP);

    const storage = createMemoryStorage();
    let resolveHidden: (() => void) | undefined;
    const hidden = new Promise<void>((resolve) => {
      resolveHidden = resolve;
    });

    let calls = 0;
    const outcome = await holdMemory({
      storage,
      limit: 2 * MEMORY_STEP,
      pause: 10,
      sleep: async () => {
        // Trigger visibility cancellation during inter-step pause.
        resolveHidden?.();
        await new Promise((resolve) => setTimeout(resolve, 25));
      },
      ask: async (msg) => {
        calls += 1;
        return { result: { held: msg.to, maximum: msg.limit } };
      },
      hidden,
    });

    expect(calls).toBe(1);
    expect(outcome.stop).toBe("hidden");
    expect(outcome.held).toBe(MEMORY_STEP);
    expect(outcome.maximum).toBe(2 * MEMORY_STEP);
    // Mark must be removed in finally so a hidden/cancelled run is never misreported as jetsam crash.
    expect(readMark(storage)).toBeUndefined();
    expect(storage.snapshot().size).toBe(0);

    // MemoryData JSON round-trip integrity.
    const serialized: unknown = JSON.parse(JSON.stringify(outcome));
    expect(serialized).toEqual(outcome);
  });
});
