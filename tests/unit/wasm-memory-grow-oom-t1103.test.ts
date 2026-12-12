import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";
import { failureOf } from "../../src/runtime/failure.ts";
import { growMemory, planMemoryGrowFallback } from "../../src/runtime/forward/memory.ts";

const ROOT = resolve(import.meta.dirname, "..", "..");

describe("T1103: WASM memory.grow OOM capture, safe thread reduction, and Failure classification", () => {
  it("captures WebAssembly.Memory.grow OOM as RangeError classified as kind=memory and invokes onOom", () => {
    const mem = new WebAssembly.Memory({ initial: 1, maximum: 2 });
    // Growing by 1 page (to maximum 2) succeeds
    growMemory(mem, 1, false);
    assert.equal(mem.buffer.byteLength, 2 * 65536);

    let oomEvent: { currentPages: number; requestedPages: number; wide: boolean } | null = null;
    let caught: unknown = null;
    try {
      growMemory(mem, 4, false, (info) => {
        oomEvent = { currentPages: info.currentPages, requestedPages: info.requestedPages, wide: info.wide };
      });
    } catch (err) {
      caught = err;
    }

    assert.ok(caught instanceof Error && caught.name === "RangeError", "OOM grow failure must throw RangeError");
    assert.match(caught.message, /WebAssembly\.Memory\.grow \(wasm32\) failed/);
    assert.deepEqual(oomEvent, { currentPages: 2, requestedPages: 4, wide: false });

    const failure = failureOf(caught);
    assert.equal(failure.kind, "memory");
    assert.match(failure.message, /WebAssembly\.Memory\.grow/);
  });

  it("plans progressive thread reduction and emits actionable diagnostics on OOM", () => {
    const step8 = planMemoryGrowFallback({
      currentThreads: 8,
      currentPages: 16384,
      requestedPages: 4096,
      maxPages: 18000,
      wide: false,
    });
    assert.equal(step8.nextThreads, 4);
    assert.equal(step8.canReduceThreads, true);
    assert.equal(step8.exceedsMaximum, true);
    assert.match(step8.notice, /8 -> 4/);

    const step1 = planMemoryGrowFallback({
      currentThreads: 1,
      currentPages: 32768,
      requestedPages: 8192,
      wide: true,
    });
    assert.equal(step1.nextThreads, 1);
    assert.equal(step1.canReduceThreads, false);
    assert.equal(step1.exceedsMaximum, false);
    assert.match(step1.notice, /wasm64/);
    assert.match(step1.notice, /single-threaded/);
  });

  it("does not advance engine.ts allocator top pointer when growMemory throws", () => {
    const src = readFileSync(resolve(ROOT, "src", "runtime", "forward", "engine.ts"), "utf8");
    const growIdx = src.indexOf("growMemory(memory, Math.ceil((next - memory.buffer.byteLength) / PAGE), wide);");
    const assignIdx = src.indexOf("top = next;", growIdx);
    assert.ok(growIdx > 0, "expected growMemory call with next bound");
    assert.ok(assignIdx > growIdx, "top must only advance after growMemory succeeds");
  });
});
