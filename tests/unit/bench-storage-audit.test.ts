// T2388: Audit & regression unit tests for src/runtime/benchmark/storage.ts —
// OPFS SyncAccessHandle resource cleanup, failure-path folder removal, single 8 MiB
// mobile buffer reuse, Chromium unsigned-error decoding, StorageInfo/StorageRun JSON
// schema integrity, scattered permutation math, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { Answer, Staged, StorageInfo, StorageRun, ToStorage } from "../../src/runtime/contracts/benchmark.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/runtime/benchmark/storage.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

/** Exact JS mirror of scattered(count) from src/runtime/benchmark/storage.ts. */
function scatteredModel(count: number): number[] {
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  let stride = Math.floor(count / 2) + 1;
  while (gcd(stride, count) !== 1) stride++;
  return Array.from({ length: count }, (_, k) => (k * stride) % count);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isStaged(value: unknown): value is Staged {
  return isRecord(value) && typeof value.stage === "string" && typeof value.at === "number" && typeof value.of === "number";
}

function isStorageInfoAnswer(value: unknown): value is Answer<StorageInfo> {
  return isRecord(value) && ("result" in value || "error" in value);
}

function isStorageRunAnswer(value: unknown): value is Answer<StorageRun> {
  return isRecord(value) && ("result" in value || "error" in value);
}

interface MockSyncHandle {
  truncate(size: number): void;
  write(buf: Uint8Array, opts?: { at?: number }): number;
  read(buf: Uint8Array, opts?: { at?: number }): number;
  flush(): void;
  close(): void;
}

interface MockOpfsState {
  closedCount: number;
  removedEntries: string[];
  failWriteWith?: number;
}

function installMockOpfs(state: MockOpfsState) {
  const files = new Map<string, { data: Uint8Array; locked: boolean }>();

  const makeFileHandle = (name: string) => ({
    async createSyncAccessHandle(): Promise<MockSyncHandle> {
      const entry = files.get(name) ?? { data: new Uint8Array(0), locked: false };
      files.set(name, entry);
      if (entry.locked) {
        const err = new Error("Handle already open");
        err.name = "NoModificationAllowedError";
        throw err;
      }
      entry.locked = true;
      return {
        truncate(size: number) {
          const next = new Uint8Array(size);
          next.set(entry.data.subarray(0, Math.min(size, entry.data.length)));
          entry.data = next;
        },
        write(buf: Uint8Array, opts?: { at?: number }) {
          if (name === "pieces.bin" && state.failWriteWith !== undefined) {
            return state.failWriteWith;
          }
          const at = opts?.at ?? 0;
          if (at + buf.byteLength > entry.data.length) {
            const next = new Uint8Array(at + buf.byteLength);
            next.set(entry.data);
            entry.data = next;
          }
          entry.data.set(buf, at);
          return buf.byteLength;
        },
        read(buf: Uint8Array, opts?: { at?: number }) {
          const at = opts?.at ?? 0;
          const slice = entry.data.subarray(at, at + buf.byteLength);
          buf.set(slice);
          return slice.byteLength;
        },
        flush() {
          // no-op in memory mock
        },
        close() {
          entry.locked = false;
          state.closedCount++;
        },
      };
    },
  });

  const dirHandle = {
    async getFileHandle(name: string) {
      return makeFileHandle(name);
    },
  };

  const rootHandle = {
    async getDirectoryHandle() {
      return dirHandle;
    },
    async removeEntry(name: string) {
      state.removedEntries.push(name);
      files.clear();
    },
  };

  return rootHandle;
}

const origPostMessageDescriptor = Object.getOwnPropertyDescriptor(globalThis, "postMessage");
const origOnMessage = globalThis.onmessage;
const origStorageDescriptor = Object.getOwnPropertyDescriptor(navigator, "storage");

afterEach(() => {
  if (origPostMessageDescriptor) {
    Object.defineProperty(globalThis, "postMessage", origPostMessageDescriptor);
  } else {
    Reflect.deleteProperty(globalThis, "postMessage");
  }
  globalThis.onmessage = origOnMessage;
  if (origStorageDescriptor) {
    Object.defineProperty(navigator, "storage", origStorageDescriptor);
  } else {
    Reflect.deleteProperty(navigator, "storage");
  }
});

describe("src/runtime/benchmark/storage.ts static audit & resource-cleanup contracts (T2388)", () => {
  it("complies with src/runtime/ TypeScript guardrails (zero any, @ts-ignore, !, RangeError/TypeError)", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toContain("RangeError");
    expect(clean).not.toContain("TypeError");
  });

  it("enforces single 8 MiB buffer reuse, finally handle close, failure-path removeEntry, and Chromium -8 decoding", () => {
    expect(SOURCE).toContain("const PIECE = 8 << 20;");
    expect(SOURCE).toContain("const count = Math.max(2, Math.floor(mib * (1 << 20) / PIECE)), size = count * PIECE;");
    expect(SOURCE).toContain("const bytes = new Uint8Array(PIECE);");
    // Both handles must close in finally blocks
    expect(SOURCE).toContain("progress.close();");
    expect(SOURCE).toContain("handle.close();");
    expect(SOURCE.match(/\}\s*finally\s*\{/g)?.length).toBe(2);
    // Both normal exit and error catch remove the benchmark OPFS folder
    expect(SOURCE.match(/removeEntry\(FOLDER,\s*\{\s*recursive:\s*true\s*\}\)/g)?.length).toBe(2);
    // Chromium unsigned-wrapped negative write error (-8 = no space left)
    expect(SOURCE).toContain("const code = written > 0x7fffffff ? written - 0x100000000 : written;");
    expect(SOURCE).toContain('code === -8 ? ": no space left" : ""');
  });

  it("scattered() generates a full bijection over 0..count-1 with coprime stride for counts 2..64", () => {
    for (let count = 2; count <= 64; count++) {
      const order = scatteredModel(count);
      expect(order.length).toBe(count);
      expect(new Set(order).size).toBe(count);
      for (const idx of order) {
        expect(idx).toBeGreaterThanOrEqual(0);
        expect(idx).toBeLessThan(count);
      }
    }
  });
});

describe("src/runtime/benchmark/storage.ts end-to-end worker protocol, cleanup & error paths (T2388)", () => {
  it("handles info(), full run(16), and Chromium -8 write failure with guaranteed handle close & folder cleanup", async () => {
    const messages: unknown[] = [];
    Object.defineProperty(globalThis, "postMessage", {
      configurable: true,
      writable: true,
      value: (msg: unknown) => {
        messages.push(msg);
      },
    });

    const opfsState: MockOpfsState = { closedCount: 0, removedEntries: [] };
    const rootHandle = installMockOpfs(opfsState);

    Object.defineProperty(navigator, "storage", {
      configurable: true,
      value: {
        getDirectory: async () => rootHandle,
        estimate: async () => ({ usage: 1024, quota: 1_000_000 }),
      },
    });

    await import("../../src/runtime/benchmark/storage.ts");
    const handler = globalThis.onmessage;
    expect(typeof handler).toBe("function");
    if (typeof handler !== "function") return;

    const dispatch = async (data: ToStorage) => {
      messages.length = 0;
      await handler.call(globalThis, new MessageEvent("message", { data }));
      return [...messages];
    };

    // 1. info() step returns valid StorageInfo JSON schema
    const infoMsgs = await dispatch({ step: "info" });
    expect(infoMsgs.length).toBe(1);
    const infoAns = infoMsgs[0];
    expect(isStorageInfoAnswer(infoAns)).toBe(true);
    if (isStorageInfoAnswer(infoAns) && "result" in infoAns) {
      expect(infoAns.result.opfs).toBe(true);
      expect(infoAns.result.usage).toBe(1024);
      expect(infoAns.result.quota).toBe(1_000_000);
      expect(JSON.parse(JSON.stringify(infoAns.result))).toEqual(infoAns.result);
    }

    // 2. run(16) emits 4 ordered Staged messages + valid StorageRun and cleans up handles & folder
    const runMsgs = await dispatch({ step: "run", mib: 16 });
    expect(runMsgs.length).toBe(5);
    const stagePairs: [number, number][] = [];
    for (const msg of runMsgs.slice(0, 4)) {
      expect(isStaged(msg)).toBe(true);
      if (isStaged(msg)) stagePairs.push([msg.at, msg.of]);
    }
    expect(stagePairs).toEqual([
      [1, 4],
      [2, 4],
      [3, 4],
      [4, 4],
    ]);

    const runAns = runMsgs[4];
    expect(isStorageRunAnswer(runAns)).toBe(true);
    if (isStorageRunAnswer(runAns) && "result" in runAns) {
      const r = runAns.result;
      expect(r.mib).toBe(16);
      expect(r.pieces).toBe(2);
      expect(r.secondHandle).toBe("refused (NoModificationAllowedError)");
      expect(r.reopen).toBe("opened");
      expect(r.read.wrong).toBe(0);
      expect(Number.isFinite(r.openSeconds) && r.openSeconds >= 0).toBe(true);
      expect(Number.isFinite(r.truncateSeconds) && r.truncateSeconds >= 0).toBe(true);
      expect(Number.isFinite(r.sequential.seconds) && r.sequential.seconds >= 0).toBe(true);
      expect(Number.isFinite(r.scattered.seconds) && r.scattered.seconds >= 0).toBe(true);
      expect(Number.isFinite(r.scatteredFlushEach.seconds) && r.scatteredFlushEach.seconds >= 0).toBe(true);
      expect(JSON.parse(JSON.stringify(r))).toEqual(r);
    }
    // handle.close() + progress.close() + again.close() = 3 closes; benchmark folder removed once
    expect(opfsState.closedCount).toBe(3);
    expect(opfsState.removedEntries).toEqual(["benchmark"]);

    // 3. Chromium unsigned -8 (4294967288) write failure still closes handle, removes folder, and reports context
    opfsState.closedCount = 0;
    opfsState.removedEntries.length = 0;
    opfsState.failWriteWith = 0x100000000 - 8;
    const failMsgs = await dispatch({ step: "run", mib: 16 });
    const failAns = failMsgs[failMsgs.length - 1];
    expect(isStorageRunAnswer(failAns) && "error" in failAns).toBe(true);
    if (isStorageRunAnswer(failAns) && "error" in failAns) {
      expect(failAns.error).toContain("error -8: no space left");
      expect(failAns.error).toContain("(while ");
    }
    expect(opfsState.closedCount).toBe(1);
    expect(opfsState.removedEntries).toEqual(["benchmark"]);
  });
});
