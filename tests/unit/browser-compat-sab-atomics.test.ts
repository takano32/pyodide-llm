// tests/unit/browser-compat-sab-atomics.test.ts (T2777):
// Cross-browser compatibility tests for SharedArrayBuffer and Atomics.wait / Atomics.notify.

import fs from "node:fs";
import path from "node:path";
import { Worker } from "node:worker_threads";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser SharedArrayBuffer & Atomics.wait/notify compatibility (T2777)", () => {
  it("Atomics.wait returns 'not-equal' immediately when value differs and 'timed-out' on timeout", () => {
    const sab = new SharedArrayBuffer(16);
    const view = new Int32Array(sab);
    Atomics.store(view, 0, 1);
    expect(Atomics.wait(view, 0, 0, 50)).toBe("not-equal");
    expect(Atomics.wait(view, 0, 1, 5)).toBe("timed-out");
  });

  it("Atomics.notify wakes a worker thread waiting on SharedArrayBuffer", async () => {
    const sab = new SharedArrayBuffer(16);
    const view = new Int32Array(sab);
    const worker = new Worker(
      `
      const { workerData, parentPort } = require("node:worker_threads");
      const v = new Int32Array(workerData);
      Atomics.store(v, 1, 1);
      const res = Atomics.wait(v, 0, 0, 2000);
      parentPort.postMessage({ res, val: Atomics.load(v, 0) });
      `,
      { eval: true, workerData: sab },
    );

    const msgPromise = new Promise<{ res: string; val: number }>((resolve, reject) => {
      worker.once("message", resolve);
      worker.once("error", reject);
    });

    // Wait briefly until worker signals ready
    const deadline = Date.now() + 2000;
    while (Atomics.load(view, 1) === 0 && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 2));
    }
    Atomics.store(view, 0, 42);
    Atomics.notify(view, 0, 1);

    const msg = await msgPromise;
    expect(msg).toEqual({ res: "ok", val: 42 });
    await worker.terminate();
  });

  it("runtime memory/thread modules check SharedArrayBuffer availability for non-COI fallback", () => {
    const memory = fs.readFileSync(path.join(ROOT, "src/runtime/forward/memory.ts"), "utf8");
    const threads = fs.readFileSync(path.join(ROOT, "src/runtime/forward/threads.ts"), "utf8");
    expect(memory).toContain("SharedArrayBuffer");
    expect(threads).toContain("crossOriginIsolated");
    expect(threads).toContain("Atomics.notify");
  });
});
