import { describe, expect, it, vi } from "vitest";
import { diagnoseExtensionInterference, inspectRuntimeHooks } from "../../src/runtime/worker/extensions.ts";

function makeNativeStub(name: string): () => void {
  const fn = (): void => undefined;
  Object.defineProperty(fn, "toString", {
    value: () => `function ${name}() { [native code] }`,
  });
  return fn;
}

describe("runtime/worker/extensions browser extension interference diagnostics (T1796)", () => {
  it("inspectRuntimeHooks distinguishes native APIs from monkey-patched fetch and WebAssembly hooks", () => {
    // Browser native fetch (simulated) + native WebAssembly should not appear patched.
    const nativeStatus = inspectRuntimeHooks({
      fetch: makeNativeStub("fetch"),
      WebAssembly: globalThis.WebAssembly,
    });
    expect(nativeStatus).toEqual({
      fetchPatched: false,
      wasmPatched: false,
      patchedHooks: [],
    });

    // Monkey-patched fetch + WebAssembly.instantiate / compileStreaming.
    const patchedFetch = (): Promise<Response> => Promise.reject(new Error("blocked"));
    const patchedInstantiate = (): Promise<WebAssembly.WebAssemblyInstantiatedSource> =>
      Promise.reject(new Error("hooked"));
    const patchedCompileStreaming = (): Promise<WebAssembly.Module> => Promise.reject(new Error("hooked"));

    const patchedStatus = inspectRuntimeHooks({
      fetch: patchedFetch,
      WebAssembly: {
        instantiate: patchedInstantiate,
        compile: globalThis.WebAssembly.compile,
        instantiateStreaming: globalThis.WebAssembly.instantiateStreaming,
        compileStreaming: patchedCompileStreaming,
      },
    });
    expect(patchedStatus.fetchPatched).toBe(true);
    expect(patchedStatus.wasmPatched).toBe(true);
    expect(patchedStatus.patchedHooks).toEqual([
      "fetch",
      "WebAssembly.instantiate",
      "WebAssembly.compileStreaming",
    ]);

    // Missing or null runtime target fails safe.
    expect(inspectRuntimeHooks(null)).toEqual({ fetchPatched: false, wasmPatched: false, patchedHooks: [] });
    expect(inspectRuntimeHooks({ WebAssembly: null })).toEqual({
      fetchPatched: false,
      wasmPatched: false,
      patchedHooks: [],
    });
  });

  it("inspectRuntimeHooks treats a hook with throwing toString() as patched without crashing", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const hostileFn = (): void => undefined;
    Object.defineProperty(hostileFn, "toString", {
      value: () => {
        throw new Error("toString trapped");
      },
    });

    const status = inspectRuntimeHooks({ fetch: hostileFn, WebAssembly: null });
    expect(status.fetchPatched).toBe(true);
    expect(status.patchedHooks).toEqual(["fetch"]);
    expect(warnSpy).toHaveBeenCalledTimes(1);
    warnSpy.mockRestore();
  });

  it("returns null for ordinary non-extension errors when hooks are clean", () => {
    expect(diagnoseExtensionInterference(new Error("HTTP 404 Not Found"))).toBeNull();
    expect(diagnoseExtensionInterference(new Error("WebAssembly.Memory.grow() failed"))).toBeNull();
    expect(diagnoseExtensionInterference("plain network timeout")).toBeNull();
    expect(
      diagnoseExtensionInterference(new Error("Failed to fetch"), {
        fetchPatched: false,
        wasmPatched: false,
        patchedHooks: [],
      }),
    ).toBeNull();
  });

  it("detects all four browser extension URI schemes and classifies fetch vs WebAssembly interference", () => {
    const chromeFetchErr = new Error("Failed to fetch");
    chromeFetchErr.stack =
      "TypeError: Failed to fetch\n    at window.fetch (chrome-extension://abcdefghijklmnop/inject.js:42:13)";
    const d1 = diagnoseExtensionInterference(chromeFetchErr);
    expect(d1).not.toBeNull();
    expect(d1?.kind).toBe("fetch");
    expect(d1?.schemes).toEqual(["chrome-extension"]);
    expect(d1?.message).toContain("fetch");
    expect(d1?.message).toContain("chrome-extension");

    const mozWasmErr = new Error("CompileError: WebAssembly.instantiate failed");
    mozWasmErr.stack = "CompileError\n    at moz-extension://1234-5678/wasm-hook.js:10:5";
    const d2 = diagnoseExtensionInterference(mozWasmErr);
    expect(d2?.kind).toBe("webassembly");
    expect(d2?.schemes).toEqual(["moz-extension"]);
    expect(d2?.message).toContain("WebAssembly");

    const safariErr = new Error(
      "Unexpected error at safari-extension://secret-id/content.js and SAFARI-WEB-EXTENSION://other-id/bg.js",
    );
    const d3 = diagnoseExtensionInterference(safariErr);
    expect(d3?.kind).toBe("extension");
    expect(d3?.schemes).toEqual(["safari-extension", "safari-web-extension"]);

    // ERR_BLOCKED_BY_CLIENT without explicit extension scheme still classifies as fetch interference.
    const blocked = diagnoseExtensionInterference(new Error("net::ERR_BLOCKED_BY_CLIENT"));
    expect(blocked?.kind).toBe("fetch");
    expect(blocked?.schemes).toEqual([]);
  });

  it("detects interference via hookStatus and nested Error.cause chains", () => {
    const inner = new Error("WebAssembly.compile blocked at chrome-extension://ext-id/hook.js:1:1");
    const outer = new Error("Model load failed", { cause: inner });
    const combined = diagnoseExtensionInterference(outer, {
      fetchPatched: true,
      wasmPatched: true,
      patchedHooks: ["fetch", "WebAssembly.compile", "<script>ignored</script>"],
    });

    expect(combined).not.toBeNull();
    expect(combined?.kind).toBe("fetch-and-webassembly");
    expect(combined?.schemes).toEqual(["chrome-extension"]);
    expect(combined?.patchedHooks).toEqual(["fetch", "WebAssembly.compile"]);
    expect(combined?.message).toContain("both fetch and WebAssembly");
    expect(combined?.message).not.toContain("<script>");
  });

  it("never leaks sensitive extension IDs, URLs, query parameters, or tokens in diagnostic output", () => {
    const sensitive = new Error(
      "Failed to fetch https://huggingface.co/model.bin?token=hf_SUPER_SECRET_123 via chrome-extension://secretExtId999/injected.js?auth=Bearer_XYZ",
    );
    sensitive.stack =
      "Error: Failed to fetch\n    at chrome-extension://secretExtId999/private/path.js?key=TOPSECRET:99:1";

    const diag = diagnoseExtensionInterference(sensitive);
    expect(diag).not.toBeNull();
    expect(diag?.message).not.toContain("hf_SUPER_SECRET_123");
    expect(diag?.message).not.toContain("secretExtId999");
    expect(diag?.message).not.toContain("Bearer_XYZ");
    expect(diag?.message).not.toContain("TOPSECRET");
    expect(diag?.message).not.toContain("huggingface.co");
    expect(diag?.message).not.toContain("private/path.js");
    expect(diag?.guidance).toContain("Private/Incognito");
  });

  it("handles malformed, circular, null-prototype, and oversized inputs without throwing", () => {
    const nullProto: unknown = Object.create(null);
    const circular: Record<string, unknown> = { message: "normal" };
    circular.cause = circular;

    for (const input of [null, undefined, 0, Number.NaN, true, Symbol("s"), nullProto, circular, {}]) {
      expect(diagnoseExtensionInterference(input)).toBeNull();
    }

    // Oversized string still completes safely without throwing.
    const huge = `${"a".repeat(20_000)}chrome-extension://tail-id/x.js`;
    expect(() => diagnoseExtensionInterference(huge)).not.toThrow();
  });
});
