import { describe, expect, it } from "vitest";
import {
  Failure,
  errorMessage,
  errorName,
  failureOf,
  isError,
  kindOf,
  lastLine,
  told,
} from "../../src/runtime/failure.ts";

class CustomPayload {
  readonly code: number;
  constructor(code: number) {
    this.code = code;
  }
}

describe("runtime/failure (T1766)", () => {
  it("constructs Failure with metadata and rejects invalid status bounds", () => {
    const cause = new Error("root cause");
    const f = new Failure("refused", "server returned 503", {
      again: true,
      status: 503,
      cause,
      stack: "custom-stack",
    });

    expect(f).toBeInstanceOf(Error);
    expect(isError(f)).toBe(true);
    expect(f.name).toBe("Error");
    expect(f.kind).toBe("refused");
    expect(f.again).toBe(true);
    expect(f.status).toBe(503);
    expect(f.cause).toBe(cause);
    expect(f.stack).toBe("custom-stack");
    expect(kindOf(f)).toBe("refused");

    // Status 0 is valid (e.g. opaque network response).
    expect(new Failure("refused", "opaque", { status: 0 }).status).toBe(0);

    for (const badStatus of [-1, 404.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => new Failure("refused", "bad", { status: badStatus })).toThrow("Invalid Failure status");
    }
  });

  it("kindOf recognizes valid Failures and ignores non-Failures", () => {
    expect(kindOf(new Failure("memory", "oom"))).toBe("memory");
    expect(kindOf(new Failure("runtime", "pyodide"))).toBe("runtime");
    expect(kindOf(new Failure("updated", "reload"))).toBe("updated");
    expect(kindOf(new Failure("late", "timeout"))).toBe("late");
    expect(kindOf(new Failure("cut-short", "bench"))).toBe("cut-short");

    expect(kindOf(new Error("plain"))).toBeUndefined();
    expect(kindOf({ kind: "memory" })).toBeUndefined();
    expect(kindOf(Object.assign(new Error("x"), { kind: "not-a-kind" }))).toBeUndefined();
    expect(kindOf(null)).toBeUndefined();
    expect(kindOf(undefined)).toBeUndefined();
    expect(kindOf("memory")).toBeUndefined();
  });

  it("errorMessage, errorName, and isError handle standard errors, primitives, and null-prototype objects", () => {
    const err = new Error("boom");
    expect(isError(err)).toBe(true);
    expect(isError({ message: "not error" })).toBe(false);
    expect(isError(Object.create(null))).toBe(false);
    expect(isError(null)).toBe(false);

    expect(errorMessage(err)).toBe("boom");
    expect(errorMessage({ message: "plain msg" })).toBe("plain msg");
    expect(errorMessage("raw text")).toBe("raw text");
    expect(errorMessage(null)).toBe("null");
    expect(errorMessage(undefined)).toBe("undefined");

    // Null-prototype objects must not throw TypeError on String() coercion.
    const nullProto: unknown = Object.create(null);
    expect(errorMessage(nullProto)).toBe("[object Object]");
    expect(errorMessage({ message: nullProto })).toBe("[object Object]");
    expect(errorName(nullProto)).toBe("Error");
    expect(errorName(nullProto, "UnknownError")).toBe("UnknownError");
    expect(errorName({ name: "AbortError" })).toBe("AbortError");
    expect(errorName({ name: nullProto })).toBe("[object Object]");
  });

  it("told formats Errors, custom objects, circular references, long JSON, and null-prototype objects safely", () => {
    expect(told(new Error("bad input"))).toBe("Error: bad input");
    expect(told("plain")).toBe("plain");
    expect(told(null)).toBe("null");
    expect(told(undefined)).toBe("undefined");
    expect(told(Symbol("tok"))).toBe("Symbol(tok)");

    expect(told({ name: "ExitStatus", message: "exit(1)" })).toBe("ExitStatus: exit(1)");
    expect(told({ message: "only message" })).toBe("only message");
    expect(told(new CustomPayload(42))).toBe('CustomPayload was thrown: {"code":42}');
    expect(told({})).toBe("something that is not an error was thrown");

    // Long JSON payload is capped at 300 characters.
    const huge = { payload: "x".repeat(500) };
    const formattedHuge = told(huge);
    expect(formattedHuge.startsWith("something that is not an error was thrown: ")).toBe(true);
    expect(formattedHuge.length).toBeLessThanOrEqual("something that is not an error was thrown: ".length + 300);

    // Circular object falls back cleanly without throwing.
    const circular: Record<string, unknown> = { name: "Cycle" };
    circular.self = circular;
    expect(told(circular)).toBe("Cycle was thrown");

    // Null-prototype object handled cleanly.
    const nullProto: unknown = Object.create(null);
    expect(told(nullProto)).toBe("something that is not an error was thrown");
  });

  it("lastLine handles LF, CRLF, trailing whitespace, empty strings, and null-prototype objects", () => {
    expect(lastLine("line 1\nline 2\nValueError: bad\n")).toBe("ValueError: bad");
    expect(lastLine("line 1\r\nline 2\r\nMemoryError\r\n")).toBe("MemoryError");
    expect(lastLine("   ")).toBe("");
    expect(lastLine("")).toBe("");
    expect(lastLine(Object.create(null))).toBe("[object Object]");
  });

  it("failureOf classifies MemoryError, RangeError OOM vs stack overflow, ValueError, JsException, and non-errors", () => {
    // Existing Failure is returned as-is.
    const existing = new Failure("late", "gpu step timed out");
    expect(failureOf(existing)).toBe(existing);

    // Plain Error -> refused with sentence.
    const fErr = failureOf(new Error("bad checkpoint"));
    expect(fErr.kind).toBe("refused");
    expect(fErr.message).toBe("bad checkpoint");

    // Python ValueError strips traceback and "ValueError: " prefix.
    const pyVal = Object.assign(new Error("Traceback:\n  File x\nValueError: prompt too long\n"), {
      name: "PythonError",
      type: "ValueError",
    });
    const fVal = failureOf(pyVal);
    expect(fVal.kind).toBe("refused");
    expect(fVal.message).toBe("prompt too long");

    // Python ValueError with undefined message does not emit "undefined".
    const pyValEmpty = Object.assign(new Error(""), { name: "PythonError", type: "ValueError" });
    expect(failureOf(pyValEmpty).message).toBe("");

    // OOM detection: MemoryError, RangeError (OOM), InternalError, and JsException wrapping OOM.
    const pyMem = Object.assign(new Error("Traceback:\nMemoryError\n"), { name: "PythonError", type: "MemoryError" });
    expect(failureOf(pyMem).kind).toBe("memory");
    expect(failureOf(new RangeError("WebAssembly.Memory.grow(): out of memory")).kind).toBe("memory");
    expect(failureOf(Object.assign(new Error("out of memory"), { name: "InternalError" })).kind).toBe("memory");

    const jsOom = Object.assign(
      new Error("Traceback:\npyodide.ffi.JsException: RangeError: Array buffer allocation failed\n"),
      { name: "PythonError", type: "JsException" },
    );
    const fJsOom = failureOf(jsOom);
    expect(fJsOom.kind).toBe("memory");
    expect(fJsOom.message).toBe("Array buffer allocation failed");

    // V8 stack overflow is NOT classified as memory.
    const stackOverflow = failureOf(new RangeError("Maximum call stack size exceeded"));
    expect(stackOverflow.kind).toBe("refused");
    expect(stackOverflow.message).toBe("RangeError: Maximum call stack size exceeded");

    // JsException wrapping plain Error returns the unwrapped sentence.
    const jsPlain = Object.assign(new Error("Traceback:\npyodide.ffi.JsException: Error: model too large\n"), {
      name: "PythonError",
      type: "JsException",
    });
    const fJsPlain = failureOf(jsPlain);
    expect(fJsPlain.kind).toBe("refused");
    expect(fJsPlain.message).toBe("model too large");

    // Null-prototype thrown object converts cleanly without crashing.
    const nullProto: unknown = Object.create(null);
    const fNullProto = failureOf(nullProto);
    expect(fNullProto.kind).toBe("refused");
    expect(fNullProto.cause).toBe(nullProto);
    expect(fNullProto.message).toBe("something that is not an error was thrown");
  });
});
