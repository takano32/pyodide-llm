import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  FallbackLockCoordinator,
  opfsWriteLockName,
  withExclusiveLock,
} from "../../src/page/multitab-locks.ts";
import { parseTabEvent } from "../../src/page/multitab-sync.ts";
import { isBrowserOffline, offlineUncachedMessage } from "../../src/page/offline.ts";

describe("T2934: Python/TS boundary audit for multitab-locks.ts / multitab-sync.ts / offline.ts", () => {
  it("serializes exclusive locks via fallback coordinator when navigator.locks is absent", async () => {
    expect(opfsWriteLockName("qwen3")).toBe("pyodide-llm:opfs-write:qwen3");
    const coord = new FallbackLockCoordinator();
    const order: string[] = [];
    await Promise.all([
      withExclusiveLock(
        "test-lock",
        async () => {
          order.push("start-1");
          await new Promise((r) => setTimeout(r, 10));
          order.push("end-1");
        },
        { locks: null, fallback: coord },
      ),
      withExclusiveLock(
        "test-lock",
        async () => {
          order.push("start-2");
          order.push("end-2");
        },
        { locks: null, fallback: coord },
      ),
    ]);
    expect(order).toEqual(["start-1", "end-1", "start-2", "end-2"]);
  });

  it("validates BroadcastChannel tab events and offline helper messages", () => {
    expect(parseTabEvent(null)).toBeNull();
    expect(parseTabEvent({ type: "unknown", tabId: "t1", ts: 1 })).toBeNull();
    const valid = parseTabEvent({ type: "inference-active", tabId: "tab-1", ts: 12345, modelId: "m1" });
    expect(valid?.type).toBe("inference-active");

    expect(isBrowserOffline({ onLine: false })).toBe(true);
    expect(isBrowserOffline({ onLine: true })).toBe(false);
    expect(offlineUncachedMessage("Qwen3", 2)).toContain("Qwen3");
  });

  it("verifies multitab-locks.ts / multitab-sync.ts / offline.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of [
      "src/page/multitab-locks.ts",
      "src/page/multitab-sync.ts",
      "src/page/offline.ts",
    ]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
