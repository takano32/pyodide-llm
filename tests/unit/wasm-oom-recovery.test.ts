import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { Failure, failureOf, kindOf } from "../../src/runtime/failure.ts";
import { controlArea } from "../../src/runtime/forward/control.ts";
import { growMemory, weightsMemory } from "../../src/runtime/forward/memory.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const SIMD_PLAIN_WASM = path.join(ROOT, "src/runtime/built/simdkernel_plain.wasm");
const SIMD_SHARED_WASM = path.join(ROOT, "src/runtime/built/simdkernel_shared.wasm");

async function loadWorkerPool() {
  if (typeof globalThis.self === "undefined") {
    Object.defineProperty(globalThis, "self", {
      value: globalThis,
      configurable: true,
      writable: true,
    });
  }
  return await import("../../src/runtime/worker/pool.ts");
}

describe("WASM WebAssembly.Memory OOM cleanup and smaller-model retryability (T1997)", () => {
  it("classifies JS RangeError, InternalError, Python MemoryError, and JsException OOMs as kind 'memory'", () => {
    const wasmGrowOom = new RangeError("WebAssembly.Memory.grow(): Unable to grow instance memory.");
    const f1 = failureOf(wasmGrowOom);
    expect(f1).toBeInstanceOf(Failure);
    expect(f1.kind).toBe("memory");
    expect(kindOf(f1)).toBe("memory");

    const firefoxOom = new Error("out of memory");
    firefoxOom.name = "InternalError";
    expect(failureOf(firefoxOom).kind).toBe("memory");

    const pyMemoryError = { type: "MemoryError", message: "Traceback...\nMemoryError: unable to allocate 2.00 GiB" };
    const fPy = failureOf(pyMemoryError);
    expect(fPy.kind).toBe("memory");
    expect(fPy.message).toBe("MemoryError: unable to allocate 2.00 GiB");

    const pyJsExceptionOom = {
      type: "JsException",
      message: "Traceback...\npyodide.ffi.JsException: RangeError: WebAssembly.Memory(): could not allocate memory",
    };
    expect(failureOf(pyJsExceptionOom).kind).toBe("memory");

    // Stack overflow RangeError must NOT be misclassified as memory OOM.
    const stackOverflow = new RangeError("Maximum call stack size exceeded");
    expect(failureOf(stackOverflow).kind).toBe("refused");
  });

  it("reports structured RangeError via growMemory on OOM without corrupting existing memory contents", () => {
    const mem = new WebAssembly.Memory({ initial: 1, maximum: 2 });
    const view = new Int32Array(mem.buffer);
    view[0] = 0x12345678;
    view[1] = 0x0badc0de;

    let oomEvent: { currentPages: number; requestedPages: number; wide: boolean; cause: unknown } | undefined;
    let caught: unknown;
    try {
      growMemory(mem, 8, false, (info) => {
        oomEvent = info;
      });
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(Error);
    expect(caught instanceof Error ? caught.name : "").toBe("RangeError");
    expect(failureOf(caught).kind).toBe("memory");
    expect(oomEvent?.currentPages).toBe(1);
    expect(oomEvent?.requestedPages).toBe(8);
    expect(oomEvent?.wide).toBe(false);

    // Existing memory pages and data survive intact after failed grow.
    expect(mem.buffer.byteLength).toBe(65536);
    const afterView = new Int32Array(mem.buffer);
    expect(afterView[0]).toBe(0x12345678);
    expect(afterView[1]).toBe(0x0badc0de);

    // A smaller growth within the maximum succeeds immediately afterward.
    growMemory(mem, 1, false);
    expect(mem.buffer.byteLength).toBe(2 * 65536);
    expect(new Int32Array(mem.buffer)[0]).toBe(0x12345678);
  });

  it("recovers cleanly from an oversized weightsMemory OOM and instantiates a smaller model's WASM module", async () => {
    const pool = await loadWorkerPool();

    // Request > 4 GiB in wasm32 mode (guaranteed RangeError from WebAssembly.Memory constructor).
    const oversizedBytes = 5 * 1024 * 1024 * 1024;
    let oomErr: unknown;
    try {
      weightsMemory(oversizedBytes, { shared: false, wide: false });
    } catch (err) {
      oomErr = err;
    }

    expect(oomErr).toBeDefined();
    expect(failureOf(oomErr).kind).toBe("memory");

    // Reset pool state cleanly (idempotent) before retrying with a smaller model.
    pool.resetWeightsPool();
    pool.resetWeightsPool();
    expect(pool.weightsBytes()).toBe(0);
    expect(pool.memoryShared()).toBe(false);

    // Retry with a small model footprint (256 KiB) and verify real WASM kernel instantiation succeeds.
    const small = weightsMemory(256 * 1024, { shared: false, wide: false });
    pool.pooled(small.memory);
    expect(pool.weightsBytes()).toBeGreaterThanOrEqual(256 * 1024);

    const wasmBytes = fs.readFileSync(SIMD_PLAIN_WASM);
    const mod = new WebAssembly.Module(wasmBytes);
    const inst = new WebAssembly.Instance(mod, { env: { memory: small.memory } });
    expect(typeof inst.exports.mul_mat_vec_f32).toBe("function");

    // Clean teardown back to zero tracked weights.
    pool.weightsInPython();
    expect(pool.weightsBytes()).toBe(0);
    pool.resetWeightsPool();
    expect(pool.weightsBytes()).toBe(0);
  });

  it("resets shared control-area state after an aborted/OOM load so a smaller shared reload starts clean", () => {
    // Allocate a small shared memory and instantiate simdkernel_shared.wasm.
    const { memory } = weightsMemory(128 * 1024, {
      shared: true,
      wide: false,
      after: 256 * 1024,
      spare: 64 * 1024,
    });
    expect(memory.buffer).toBeInstanceOf(SharedArrayBuffer);

    const wasmBytes = fs.readFileSync(SIMD_SHARED_WASM);
    const mod = new WebAssembly.Module(wasmBytes);
    const inst = new WebAssembly.Instance(mod, { env: { memory } });
    expect(typeof inst.exports.mul_mat_vec_f32).toBe("function");

    // Simulate stale dirty control words left behind by an OOM-interrupted previous model load.
    const dirty = new Int32Array(memory.buffer, 0, 16);
    dirty[0] = 99; // GEN
    dirty[1] = 1; // QUIT
    dirty[4] = 3; // ACTIVE

    // Creating a fresh controlArea for the retry model wipes all stale control words to 0.
    const area = controlArea({ memory, sharedMemory: true, stalledMs: 500 });
    expect(area.ctl).not.toBeNull();
    expect(area.ctl?.[0]).toBe(0);
    expect(area.ctl?.[1]).toBe(0);
    expect(area.ctl?.[4]).toBe(0);

    // Explicit reset() also clears any subsequent dirty state cleanly.
    if (area.ctl) area.ctl[0] = 7;
    area.reset();
    expect(area.ctl?.[0]).toBe(0);
  });
});
