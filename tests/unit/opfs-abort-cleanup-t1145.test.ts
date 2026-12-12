/**
 * tests/unit/opfs-abort-cleanup-t1145.test.ts (T1145)
 * Verifies transactional OPFS temp-file cleanup (truncate -> close -> removeEntry, idempotency,
 * error resilience) and AbortSignal rollback in worker/convert.ts.
 */

import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

describe("T1145 OPFS transactional abort cleanup", () => {
  it("truncates, closes, and removes OPFS partial folder on drop() idempotently even if close/truncate throws", async () => {
    const events: string[] = [];
    const files = new Set<string>(["model.bin", "progress.json"]);
    let failOnClose = false;

    const fakeHandle = {
      write(_bytes: Uint8Array, _opts?: { at?: number }) {
        events.push("write");
        return _bytes.length;
      },
      flush() {
        events.push("flush");
      },
      getSize() {
        return 1024;
      },
      truncate(size: number) {
        events.push(`truncate:${size}`);
        if (failOnClose) throw new Error("truncate busy");
      },
      close() {
        events.push("close");
        if (failOnClose) throw new Error("close failed");
      },
    };

    const fakeModelDir = {
      async getFileHandle(_name: string) {
        return {
          async createSyncAccessHandle() {
            return fakeHandle;
          },
        };
      },
      async removeEntry(entry: string) {
        files.delete(entry);
      },
    };

    const fakeKeptDir = {
      async getDirectoryHandle(name: string) {
        events.push(`mkdir:${name}`);
        return fakeModelDir;
      },
      async removeEntry(name: string, opts?: { recursive?: boolean }) {
        events.push(`rm:${name}:${Boolean(opts?.recursive)}`);
        files.clear();
      },
    };

    const fakeRoot = {
      async getDirectoryHandle(_name: string) {
        return fakeKeptDir;
      },
    };

    const origNav = globalThis.navigator;
    const origFsfh = (globalThis as Record<string, unknown>).FileSystemFileHandle;
    function FakeFileSystemFileHandle() {}
    FakeFileSystemFileHandle.prototype.createSyncAccessHandle = async () => fakeHandle;
    Object.defineProperty(globalThis, "navigator", {
      value: { storage: { getDirectory: async () => fakeRoot } },
      configurable: true,
    });
    Object.defineProperty(globalThis, "FileSystemFileHandle", {
      value: FakeFileSystemFileHandle,
      configurable: true,
    });

    try {
      const { keeper } = await import("../../src/runtime/kept/opfs.ts");
      const k = await keeper("demo-model-int8", "int8", 14, false);
      expect(k).toBeDefined();
      k!.write(0, new Uint8Array([1, 2, 3, 4]));
      await k!.drop();
      // Second drop() must be a no-op (idempotent)
      await k!.drop();

      expect(events).toContain("truncate:0");
      expect(events).toContain("close");
      expect(events.filter((e) => e === "rm:demo-model-int8:true").length).toBe(2); // initial clean + single drop
      expect(files.size).toBe(0);

      // Even if truncate() and close() throw, removeEntry() must still run
      events.length = 0;
      failOnClose = true;
      const k2 = await keeper("demo-model-2-int8", "int8", 14, true);
      expect(k2).toBeDefined();
      await k2!.drop();
      expect(events).toContain("truncate:0");
      expect(events).toContain("close");
      expect(events).toContain("rm:demo-model-2-int8:true");
    } finally {
      Object.defineProperty(globalThis, "navigator", { value: origNav, configurable: true });
      if (origFsfh === undefined) {
        delete (globalThis as Record<string, unknown>).FileSystemFileHandle;
      } else {
        Object.defineProperty(globalThis, "FileSystemFileHandle", { value: origFsfh, configurable: true });
      }
    }
  });

  it("worker/convert.ts skips partial pause on AbortSignal so finally drops temp OPFS files", () => {
    const src = readFileSync("src/runtime/worker/convert.ts", "utf8");
    expect(src).toContain('const aborted = signal.aborted || (error instanceof Error && error.name === "AbortError");');
    expect(src).toContain("if (!aborted && keep && latestState && latestState.done > 0 && latestState.done < latestState.total)");
  });
});
