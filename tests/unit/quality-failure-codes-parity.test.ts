import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  Failure,
  type Kind,
  errorMessage,
  errorName,
  failureOf,
  kindOf,
  lastLine,
  told,
} from "../../src/runtime/failure.ts";

const ROOT = process.cwd();
const ALL_KINDS: readonly Kind[] = ["refused", "memory", "runtime", "updated", "late", "cut-short"];

describe("T2196: failure.ts <-> src/python/ error code & reporting 1-to-1 parity", () => {
  it("verifies every Failure kind in failure.ts has a concrete producer and validates constructor bounds", () => {
    const failureSrc = readFileSync(join(ROOT, "src/runtime/failure.ts"), "utf8");
    const kindMatch = /const KINDS = \[([^\]]+)\] as const;/.exec(failureSrc);
    expect(kindMatch).not.toBeNull();
    const declaredKinds = [...(kindMatch?.[1].matchAll(/"([^"]+)"/g) ?? [])].map((m) => m[1]);
    expect(declaredKinds).toEqual([...ALL_KINDS]);

    // Every declared kind has a verified producer in src/runtime/
    const kindProducers: Record<Kind, string> = {
      refused: "src/runtime/worker/sources.ts",
      memory: "src/runtime/failure.ts",
      runtime: "src/runtime/worker/pyodide.ts",
      updated: "src/runtime/updated.ts",
      late: "src/runtime/gpu/device.ts",
      "cut-short": "src/runtime/benchmark/sections-ceilings.ts",
    };

    for (const kind of ALL_KINDS) {
      const producerSrc = readFileSync(join(ROOT, kindProducers[kind]), "utf8");
      expect(producerSrc, `Expected producer for kind "${kind}" in ${kindProducers[kind]}`).toContain(`"${kind}"`);

      const err = new Failure(kind, `sample ${kind} failure`, { again: false, status: 503 });
      expect(err).toBeInstanceOf(Error);
      expect(err.name).toBe("Error");
      expect(err.kind).toBe(kind);
      expect(err.again).toBe(false);
      expect(err.status).toBe(503);
      expect(kindOf(err)).toBe(kind);
    }

    expect(() => new Failure("refused", "bad status", { status: -1 })).toThrow("Invalid Failure status");
    expect(() => new Failure("refused", "float status", { status: 1.5 })).toThrow("Invalid Failure status");
    expect(kindOf(new Error("plain error"))).toBeUndefined();
    expect(kindOf(null)).toBeUndefined();
  });

  it("maps Python ValueError (refuse() & sampler NOT_FINITE) 1-to-1 to Failure('refused') without traceback noise", () => {
    const familyPy = readFileSync(join(ROOT, "src/python/convert/families/family.py"), "utf8");
    expect(familyPy).toContain("def refuse(reason: str) -> NoReturn:");
    expect(familyPy).toContain('raise ValueError(f"This model cannot be converted: {message}.")');

    const samplerPy = readFileSync(join(ROOT, "src/python/engine/sampler.py"), "utf8");
    expect(samplerPy).toContain("raise ValueError(NOT_FINITE)");

    const pyValueError = Object.assign(
      new Error(
        [
          "Traceback (most recent call last):",
          '  File "/lib/convert/families/family.py", line 24, in refuse',
          "ValueError: This model cannot be converted: unsupported RoPE kind.",
        ].join("\n"),
      ),
      { type: "ValueError" },
    );

    const f = failureOf(pyValueError);
    expect(f.kind).toBe("refused");
    expect(f.message).toBe("This model cannot be converted: unsupported RoPE kind.");
    expect(f.cause).toBe(pyValueError);
  });

  it("maps Python MemoryError and JS OOM errors to Failure('memory') while keeping stack overflow as 'refused'", () => {
    const pyMemErr = Object.assign(
      new Error("Traceback (most recent call last):\n  File \"engine.py\", line 10\nMemoryError: malloc failed"),
      { type: "MemoryError" },
    );
    const memFailure = failureOf(pyMemErr);
    expect(memFailure.kind).toBe("memory");
    expect(memFailure.message).toBe("MemoryError: malloc failed");

    const jsExOom = Object.assign(
      new Error(
        "Traceback (most recent call last):\npyodide.ffi.JsException: RangeError: WebAssembly.Memory.grow(): Unable to grow",
      ),
      { type: "JsException" },
    );
    const jsExOomFailure = failureOf(jsExOom);
    expect(jsExOomFailure.kind).toBe("memory");
    expect(jsExOomFailure.message).toBe("WebAssembly.Memory.grow(): Unable to grow");

    const jsExInternalOom = Object.assign(
      new Error("Traceback:\npyodide.ffi.JsException: InternalError: out of memory"),
      { type: "JsException" },
    );
    expect(failureOf(jsExInternalOom).kind).toBe("memory");

    // Stack overflow RangeError must NOT be misclassified as out-of-memory
    const jsExStack = Object.assign(
      new Error("Traceback:\npyodide.ffi.JsException: RangeError: Maximum call stack size exceeded"),
      { type: "JsException" },
    );
    expect(failureOf(jsExStack).kind).toBe("refused");
    expect(failureOf(new RangeError("Maximum call stack size exceeded")).kind).toBe("refused");
    expect(failureOf(new RangeError("Array buffer allocation failed")).kind).toBe("memory");
  });

  it("unwraps Python JsException around site Error and formats Emscripten/plain thrown objects without [object Object]", () => {
    const jsExSiteError = Object.assign(
      new Error("Traceback:\npyodide.ffi.JsException: Error: Checkpoint exceeds 4 GB limit"),
      { type: "JsException" },
    );
    const unwrapped = failureOf(jsExSiteError);
    expect(unwrapped.kind).toBe("refused");
    expect(unwrapped.message).toBe("Checkpoint exceeds 4 GB limit");

    const exitStatus = { name: "ExitStatus", message: "Program terminated with exit(1)" };
    expect(told(exitStatus)).toBe("ExitStatus: Program terminated with exit(1)");
    expect(failureOf(exitStatus).message).toBe("ExitStatus: Program terminated with exit(1)");

    const nullProto = Object.create(null);
    expect(() => told(nullProto)).not.toThrow();
    expect(() => errorMessage(nullProto)).not.toThrow();
    expect(errorName(nullProto, "Fallback")).toBe("Fallback");

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(told(circular)).toContain("was thrown");
  });

  it("preserves existing/cross-bundle Failures in failureOf and extracts lastLine across CRLF/LF", () => {
    const original = new Failure("late", "GPU step timed out");
    expect(failureOf(original)).toBe(original);

    const crossBundle = Object.assign(new Error("Stale build asset"), { kind: "updated" });
    expect(kindOf(crossBundle)).toBe("updated");
    expect(failureOf(crossBundle)).toBe(crossBundle);

    expect(lastLine("line 1\r\nline 2\r\nValueError: final reason\r\n")).toBe("ValueError: final reason");
    expect(lastLine("")).toBe("");
  });
});
