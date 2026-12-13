// tests/unit/page-heard-audit.test.ts (T2030): Audit & unit/contract tests for src/page/heard.ts
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  WORKER_MESSAGE_DOMAINS,
  type DomainDispatchers,
  type WorkerHearing,
  composeWorkerHandlers,
  dispatchWorkerMessage,
  endsWork,
  ofThisLoad,
} from "../../src/page/heard.ts";
import type { FromWorker } from "../../src/runtime/contracts/messages.ts";

const HEARD_PATH = resolve(process.cwd(), "src/page/heard.ts");
const SOURCE = readFileSync(HEARD_PATH, "utf8");

function makeSpyDispatchers(): {
  calls: Array<{ type: string; payload: unknown }>;
  domains: DomainDispatchers;
} {
  const calls: Array<{ type: string; payload: unknown }> = [];
  const record =
    (type: string, ret?: "away") =>
    (data: unknown): "away" | void => {
      calls.push({ type, payload: data });
      return ret;
    };

  const domains: DomainDispatchers = {
    lifecycle: {
      status: record("status"),
      progress: record("progress"),
      ready: record("ready"),
      updated: record("updated", "away"),
      error: record("error"),
    },
    hardware: {
      gpu: record("gpu"),
      "gpu-alone": record("gpu-alone"),
      threads: record("threads"),
      "threads-compared": record("threads-compared"),
    },
    generation: {
      token: record("token"),
      chunk: record("chunk"),
      withdrawn: record("withdrawn"),
      cut: record("cut"),
      done: record("done"),
    },
    benchmark: {
      bench: record("bench"),
      paths: record("paths"),
    },
  };
  return { calls, domains };
}

describe("heard.ts runtime behavior: ofThisLoad and endsWork", () => {
  it("accepts matching load numbers and worker-wide messages without load, and rejects stale loads", () => {
    const active: FromWorker = { type: "status", text: "loading", load: 3 };
    const stale: FromWorker = { type: "status", text: "old", load: 2 };
    const globalMsg: FromWorker = { type: "status", text: "global" };

    expect(ofThisLoad(active, 3)).toBe(true);
    expect(ofThisLoad(stale, 3)).toBe(false);
    expect(ofThisLoad(globalMsg, 3)).toBe(true);
    expect(ofThisLoad(globalMsg, 0)).toBe(true);
  });

  it("identifies terminal vs non-terminal worker message types via endsWork", () => {
    expect(Object.keys(WORKER_MESSAGE_DOMAINS)).toHaveLength(16);

    const terminalMsgs: readonly FromWorker[] = [
      { type: "error", load: 1, message: "boom" },
      { type: "bench", load: 1, rows: [] },
      { type: "paths", load: 1 },
    ];
    for (const msg of terminalMsgs) {
      expect(endsWork(msg)).toBe(true);
    }

    const nonTerminalMsgs: readonly FromWorker[] = [
      { type: "status", text: "ok" },
      { type: "token", text: "hi" },
      { type: "cut" },
      { type: "withdrawn", characters: 4 },
      { type: "updated" },
    ];
    for (const msg of nonTerminalMsgs) {
      expect(endsWork(msg)).toBe(false);
    }

    expect(SOURCE).toContain('const ENDS: readonly FromWorker["type"][] = ["ready", "bench", "paths", "done", "error"];');
  });
});

describe("heard.ts domain composition and prototype-safe dispatchWorkerMessage", () => {
  it("maps all 16 message types into 4 logical domains and dispatches with 'away' propagation", () => {
    const { calls, domains } = makeSpyDispatchers();
    const hearing: WorkerHearing = composeWorkerHandlers(domains);

    expect(Object.keys(hearing).sort()).toEqual(Object.keys(WORKER_MESSAGE_DOMAINS).sort());
    expect(WORKER_MESSAGE_DOMAINS.status).toBe("lifecycle");
    expect(WORKER_MESSAGE_DOMAINS.gpu).toBe("hardware");
    expect(WORKER_MESSAGE_DOMAINS.token).toBe("generation");
    expect(WORKER_MESSAGE_DOMAINS.bench).toBe("benchmark");

    const statusMsg: FromWorker = { type: "status", text: "ready soon" };
    expect(dispatchWorkerMessage(hearing, statusMsg)).toBeUndefined();
    expect(calls).toHaveLength(1);
    expect(calls[0]).toEqual({ type: "status", payload: statusMsg });

    const updatedMsg: FromWorker = { type: "updated" };
    expect(dispatchWorkerMessage(hearing, updatedMsg)).toBe("away");
    expect(calls).toHaveLength(2);
  });

  it("returns 'unhandled' and invokes onUnhandled for unknown or prototype-property message types", () => {
    const { domains } = makeSpyDispatchers();
    const hearing = composeWorkerHandlers(domains);
    const onUnhandled = vi.fn();

    // Use JSON.parse to construct malformed runtime messages without type assertions
    const unknownPayload: FromWorker = JSON.parse('{"type":"future-event"}');
    const protoPayload: FromWorker = JSON.parse('{"type":"toString"}');
    const missingTypePayload: FromWorker = JSON.parse("{}");

    expect(dispatchWorkerMessage(hearing, unknownPayload, onUnhandled)).toBe("unhandled");
    expect(dispatchWorkerMessage(hearing, protoPayload, onUnhandled)).toBe("unhandled");
    expect(dispatchWorkerMessage(hearing, missingTypePayload, onUnhandled)).toBe("unhandled");
    expect(onUnhandled).toHaveBeenCalledTimes(3);
    expect(onUnhandled).toHaveBeenNthCalledWith(1, "future-event", unknownPayload);
    expect(onUnhandled).toHaveBeenNthCalledWith(2, "toString", protoPayload);
    expect(onUnhandled).toHaveBeenNthCalledWith(3, "undefined", missingTypePayload);
  });
});

describe("heard.ts lazy-load boundary, purity, and strict TypeScript audit", () => {
  it("keeps zero runtime imports (import type only), zero DOM/inline-style/hardcoded-copy coupling, and strict TS cleanliness", () => {
    const importLines = SOURCE.split("\n").filter((line) => /^\s*import\b/.test(line));
    expect(importLines.length).toBe(1);
    expect(importLines[0]).toMatch(/^import type \{/);
    // Zero DOM or heavy runtime/worker/Pyodide coupling
    expect(SOURCE).not.toMatch(/\b(document|window|HTMLElement|style\s*=|pyodide|WebAssembly)\b/);
    // Strict TS hygiene
    expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
  });
});
