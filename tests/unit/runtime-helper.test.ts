// tests/unit/runtime-helper.test.ts (T1770):
// Unit & lifecycle tests for src/runtime/helper.ts running in real worker threads.
import { readFileSync } from "node:fs";
import type { Worker } from "node:worker_threads";
import { beforeAll, describe, expect, it } from "vitest";
import { ACTIVE, BATCH, CONTROL_BYTES, COUNTER, FINISHED, GEN, JOBS, QUIT, TOTAL, WAKE } from "../../src/runtime/jobs.ts";
import { softwareThread } from "../lib/helper-node.ts";

let sharedWasm: WebAssembly.Module;

beforeAll(async () => {
  const bytes = readFileSync("src/runtime/built/simdkernel_shared.wasm");
  sharedWasm = await WebAssembly.compile(bytes);
});

function waitForMessage(worker: Worker, timeoutMs = 5000): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timed out waiting for helper message")), timeoutMs);
    worker.once("message", (msg) => {
      clearTimeout(timer);
      resolve(msg);
    });
    worker.once("error", (err) => {
      clearTimeout(timer);
      reject(err);
    });
  });
}

function waitForExit(worker: Worker, timeoutMs = 5000): Promise<number> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timed out waiting for helper exit")), timeoutMs);
    worker.once("exit", (code) => {
      clearTimeout(timer);
      resolve(code);
    });
  });
}

function waitForError(worker: Worker, timeoutMs = 5000): Promise<Error> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timed out waiting for helper error")), timeoutMs);
    worker.once("error", (err) => {
      clearTimeout(timer);
      resolve(err);
    });
    worker.once("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`helper exited cleanly with code ${code} instead of raising an error`));
    });
  });
}

describe("src/runtime/helper.ts", () => {
  it("starts up, signals ready, handles odd/empty generations, and exits cleanly on QUIT", async () => {
    const memory = new WebAssembly.Memory({ initial: 2, maximum: 2, shared: true });
    const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
    const share = 0;

    const worker = softwareThread();
    try {
      worker.postMessage({ memory, plain: sharedWasm, relaxed: null, share, wide: false });
      expect(await waitForMessage(worker)).toBe("ready");

      // Odd generation (coordinator rewriting jobs): helper wakes and skips steal()
      Atomics.store(ctl, GEN, 1);
      Atomics.store(ctl, WAKE + share, 1);
      Atomics.notify(ctl, WAKE + share, 1);

      // Even generation with empty jobs (JOBS=0, TOTAL=0): helper safely no-ops and leaves ACTIVE=0
      Atomics.store(ctl, TOTAL, 0);
      Atomics.store(ctl, JOBS, 0);
      Atomics.store(ctl, COUNTER, 0);
      Atomics.store(ctl, FINISHED, 0);
      Atomics.store(ctl, GEN, 2);
      Atomics.store(ctl, WAKE + share, 2);
      Atomics.notify(ctl, WAKE + share, 1);

      // Even generation with out-of-range job count (JOBS > BATCH): safely ignored
      Atomics.store(ctl, TOTAL, 1);
      Atomics.store(ctl, JOBS, BATCH + 1);
      Atomics.store(ctl, GEN, 4);
      Atomics.store(ctl, WAKE + share, 4);
      Atomics.notify(ctl, WAKE + share, 1);

      // Signal QUIT and verify clean exit with ACTIVE === 0
      Atomics.store(ctl, QUIT, 1);
      Atomics.store(ctl, WAKE + share, 6);
      Atomics.notify(ctl, WAKE + share, 1);

      const exitCode = await waitForExit(worker);
      expect(exitCode).toBe(0);
      expect(Atomics.load(ctl, ACTIVE)).toBe(0);
    } finally {
      await worker.terminate();
    }
  });

  it("exits immediately if QUIT is already set before entering the wait loop", async () => {
    const memory = new WebAssembly.Memory({ initial: 2, maximum: 2, shared: true });
    const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
    Atomics.store(ctl, QUIT, 1);

    const worker = softwareThread();
    try {
      worker.postMessage({ memory, plain: sharedWasm, relaxed: null, share: 1 });
      expect(await waitForMessage(worker)).toBe("ready");
      expect(await waitForExit(worker)).toBe(0);
    } finally {
      await worker.terminate();
    }
  });

  it("rejects malformed startup payloads (null, missing memory/plain, invalid share)", async () => {
    const memory = new WebAssembly.Memory({ initial: 2, maximum: 2, shared: true });
    const maxShare = JOBS - WAKE;

    const badPayloads: Array<{ label: string; payload: unknown; expected: string }> = [
      { label: "null payload", payload: null, expected: "startup message must be an object" },
      { label: "missing memory", payload: { plain: sharedWasm, share: 0 }, expected: "WebAssembly.Memory" },
      { label: "missing plain module", payload: { memory, share: 0 }, expected: "plain WebAssembly.Module" },
      { label: "negative share", payload: { memory, plain: sharedWasm, share: -1 }, expected: "invalid share index" },
      { label: "share at upper bound", payload: { memory, plain: sharedWasm, share: maxShare }, expected: "invalid share index" },
      { label: "NaN share", payload: { memory, plain: sharedWasm, share: Number.NaN }, expected: "invalid share index" },
      { label: "invalid blocks.plain", payload: { memory, plain: sharedWasm, share: 0, blocks: { plain: "bad", relaxed: null } }, expected: "blocks.plain" },
    ];

    for (const { payload, expected } of badPayloads) {
      const worker = softwareThread();
      try {
        const errPromise = waitForError(worker);
        worker.postMessage(payload);
        const err = await errPromise;
        expect(err.message).toContain(expected);
      } finally {
        await worker.terminate();
      }
    }
  });
});
