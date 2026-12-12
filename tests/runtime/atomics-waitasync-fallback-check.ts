// tests/runtime/atomics-waitasync-fallback-check.ts (T1960):
// Verifies safe synchronization fallback when Atomics.waitAsync is unavailable (e.g. older
// Firefox/Safari or restricted worker environments):
// 1) Static guard audit: every Atomics.waitAsync call in src/runtime/ is feature-guarded
// 2) aloneplan.ts gpuOnlyWeights flow-control (room(), drained(), gone()) with Atomics.waitAsync removed
// 3) control.ts controlArea().waitUntil() real worker_threads wake, heartbeat progress, and stall timeout
//    with Atomics.waitAsync removed (no hang on dead/stalled helper worker)
// 4) benchmark/gpu.ts bridge() fail-closed { waitAsync: false } contract
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { gpuOnlyWeights } from "../../src/runtime/forward/aloneplan.ts";
import { controlArea } from "../../src/runtime/forward/control.ts";
import { CONTROL_BYTES } from "../../src/runtime/jobs.ts";
import type { ToGpu } from "../../src/runtime/contracts/gpu/protocol.ts";

const THIS_FILE = fileURLToPath(import.meta.url);
const root = resolve(dirname(THIS_FILE), "..", "..");

function walkTs(dir: string): string[] {
  const out: string[] = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, e.name);
    if (e.isDirectory()) out.push(...walkTs(full));
    else if (e.isFile() && e.name.endsWith(".ts")) out.push(full);
  }
  return out.sort();
}

if (!isMainThread) {
  assert.ok(parentPort !== null);
  const data: unknown = workerData;
  assert.ok(data && typeof data === "object");
  const mode = Reflect.get(data, "mode");
  const mem = Reflect.get(data, "mem");
  assert.ok(mem instanceof WebAssembly.Memory);

  const ctl = new Int32Array(mem.buffer, 0, CONTROL_BYTES / 4);
  if (mode === "complete") {
    parentPort.postMessage({ ready: true });
    setTimeout(() => {
      Atomics.store(ctl, 2, 1);
      Atomics.notify(ctl, 2);
      parentPort?.postMessage({ done: true });
    }, 25);
  } else if (mode === "heartbeat-then-complete") {
    parentPort.postMessage({ ready: true });
    let beats = 0;
    const iv = setInterval(() => {
      beats++;
      Atomics.add(ctl, 3, 1); // alive heartbeat
      if (beats >= 4) {
        clearInterval(iv);
        Atomics.store(ctl, 2, 1);
        Atomics.notify(ctl, 2);
        parentPort?.postMessage({ done: true, beats });
      }
    }, 25);
  } else if (mode === "stall") {
    // Deliberately never updates ctl[2] or ctl[3] — caller must time out cleanly
    parentPort.postMessage({ started: true });
  }
} else {
  // 1) Static audit: every Atomics.waitAsync(...) call in src/runtime/ must be feature-guarded
  const runtimeFiles = walkTs(resolve(root, "src/runtime"));
  let waitAsyncCallSites = 0;
  for (const file of runtimeFiles) {
    const src = readFileSync(file, "utf8");
    const lines = src.split("\n");
    for (let i = 0; i < lines.length; i++) {
      const code = lines[i].split("//")[0];
      if (!code.includes("Atomics.waitAsync(")) continue;
      waitAsyncCallSites++;
      const windowText = lines.slice(Math.max(0, i - 10), i + 1).join("\n");
      const guarded =
        windowText.includes("typeof Atomics.waitAsync") ||
        windowText.includes("if (Atomics.waitAsync)");
      assert.ok(
        guarded,
        `Unguarded Atomics.waitAsync call in ${relative(root, file)}:${i + 1}`,
      );
    }
  }
  assert.ok(waitAsyncCallSites >= 2, `expected >= 2 Atomics.waitAsync sites, found ${waitAsyncCallSites}`);

  // Verify benchmark GPU bridge fail-closed guard when waitAsync is absent
  const benchGpuSrc = readFileSync(resolve(root, "src/runtime/benchmark/gpu.ts"), "utf8");
  assert.ok(benchGpuSrc.includes("if (!hasWaitAsync) return { waitAsync: false }"));
  const benchPageGpuSrc = readFileSync(resolve(root, "src/benchmark/gpu.ts"), "utf8");
  assert.ok(benchPageGpuSrc.includes("if (!answer.result?.waitAsync)"));

  // Temporarily remove Atomics.waitAsync to simulate unsupported browser environment
  const origDesc = Object.getOwnPropertyDescriptor(Atomics, "waitAsync");
  Object.defineProperty(Atomics, "waitAsync", {
    value: undefined,
    writable: true,
    configurable: true,
  });

  try {
    assert.equal(Atomics.waitAsync, undefined, "Atomics.waitAsync must be disabled for fallback test");

    // 2) Test aloneplan.ts gpuOnlyWeights fallback polling when Atomics.waitAsync is undefined
    {
      const mem = new WebAssembly.Memory({ initial: 4, maximum: 4 });
      const tensors = {
        wq: { offset: 0, scales: 256, group: 32, kind: "int8", shape: [8, 32] },
      };
      const received: number[] = [];
      let takenView: BigInt64Array | null = null;
      const mockWorker = {
        postMessage(msg: ToGpu, _transfer: Transferable[]) {
          if (msg.type === "weights") {
            const len = msg.bytes.byteLength;
            received.push(len);
            setTimeout(() => {
              if (takenView) {
                Atomics.add(takenView, 0, BigInt(len));
                Atomics.notify(takenView, 0);
              }
            }, 15);
          }
        },
      };

      const weights = gpuOnlyWeights({
        memory: mem,
        base: 64,
        size: 512,
        tensors,
        worker: mockWorker,
      });
      takenView = new BigInt64Array(weights.flow);

      const chunk = new Uint8Array(512);
      for (let i = 0; i < chunk.length; i++) chunk[i] = i & 0xff;
      weights.write(0, chunk);

      const t0 = performance.now();
      await weights.room();
      await weights.drained();
      const elapsed = performance.now() - t0;
      assert.ok(received.length > 0, "expected weight chunks posted to mock GPU worker");
      assert.equal(Atomics.load(takenView, 0), BigInt(received.reduce((a, b) => a + b, 0)));
      assert.ok(elapsed < 2000, `fallback drained() took too long: ${elapsed}ms`);

      // Test abort via gone() while drained() is waiting with Atomics.waitAsync === undefined
      const stalledWorker = {
        postMessage(_msg: ToGpu, _transfer: Transferable[]) {
          // Intentionally never advances flow counter
        },
      };
      const w2 = gpuOnlyWeights({
        memory: mem,
        base: 64,
        size: 512,
        tensors,
        worker: stalledWorker,
      });
      w2.write(0, chunk);
      setTimeout(() => w2.gone("simulated worker crash"), 30);
      const tAbort0 = performance.now();
      await assert.rejects(() => w2.drained(), /simulated worker crash/);
      const abortMs = performance.now() - tAbort0;
      assert.ok(abortMs < 500, `gone() abort took too long without waitAsync: ${abortMs}ms`);
    }

    // 3) Test controlArea().waitUntil() with real worker_threads when Atomics.waitAsync is undefined
    {
      const waitMsg = (w: Worker, key: string): Promise<void> =>
        new Promise<void>((res, rej) => {
          const onMsg = (msg: unknown) => {
            if (msg && typeof msg === "object" && Reflect.get(msg, key)) {
              w.off("message", onMsg);
              res();
            }
          };
          w.on("message", onMsg);
          w.on("error", rej);
        });

      // 3a) Normal completion wake via Atomics.notify
      const mem1 = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
      const area1 = controlArea({ memory: mem1, sharedMemory: true, stalledMs: 500 });
      const w1 = new Worker(THIS_FILE, { workerData: { mode: "complete", mem: mem1 } });
      await waitMsg(w1, "ready");
      const done1 = waitMsg(w1, "done");
      const ok1 = area1.waitUntil(2, (seen) => seen === 1);
      await done1;
      await w1.terminate();
      assert.equal(ok1, true, "waitUntil must succeed on normal Atomics.notify wake");

      // 3b) Heartbeat progress extends wait past stalledMs without false timeout
      const mem2 = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
      const area2 = controlArea({ memory: mem2, sharedMemory: true, stalledMs: 65 });
      const w2 = new Worker(THIS_FILE, { workerData: { mode: "heartbeat-then-complete", mem: mem2 } });
      await waitMsg(w2, "ready");
      const done2 = waitMsg(w2, "done");
      const ok2 = area2.waitUntil(2, (seen) => seen === 1, 3);
      await done2;
      await w2.terminate();
      assert.equal(ok2, true, "waitUntil must respect alive heartbeat counter");

      // 3c) Stalled worker (no progress) must return false cleanly instead of hanging
      const mem3 = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
      const area3 = controlArea({ memory: mem3, sharedMemory: true, stalledMs: 60 });
      const w3 = new Worker(THIS_FILE, { workerData: { mode: "stall", mem: mem3 } });
      await new Promise<void>((res, rej) => {
        w3.on("message", () => res());
        w3.on("error", rej);
      });
      const tStall0 = performance.now();
      const ok3 = area3.waitUntil(2, (seen) => seen === 1, 3);
      const stallElapsed = performance.now() - tStall0;
      await w3.terminate();
      assert.equal(ok3, false, "waitUntil must return false on stalled worker");
      assert.ok(stallElapsed >= 50 && stallElapsed < 1000, `unexpected stall timeout duration: ${stallElapsed}ms`);
    }
  } finally {
    if (origDesc) {
      Object.defineProperty(Atomics, "waitAsync", origDesc);
    }
  }

  console.log(
    `atomics-waitasync-fallback-check: ok (${waitAsyncCallSites} guarded waitAsync sites, aloneplan room/drained/gone fallback, controlArea worker_threads wake+heartbeat+stall timeout verified with Atomics.waitAsync=undefined)`,
  );
}
