// tests/unit/runtime-built.test.ts (T1758): Unit & resilience tests for src/runtime/built.ts.
import { afterEach, describe, expect, it, vi } from "vitest";
import { BUILT, type Built, built, isBuiltName } from "../../src/runtime/built.ts";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("BUILT registry & isBuiltName", () => {
  it("freezes the asset registry and maps every key to its literal built URL", () => {
    expect(Object.isFrozen(BUILT)).toBe(true);
    const keys = Object.keys(BUILT);
    expect(keys.length).toBeGreaterThanOrEqual(20);
    expect(keys).toContain("engine.zip");
    expect(keys).toContain("converter.zip");
    expect(keys).toContain("simdkernel_plain.wasm");
    expect(keys).toContain("blockkernel_shared64.wasm");
    expect(keys).toContain("ceilings_plain.wasm");

    for (const key of keys) {
      expect(isBuiltName(key)).toBe(true);
      if (isBuiltName(key)) {
        const url = BUILT[key];
        expect(url).toBeInstanceOf(URL);
        expect(url.pathname.endsWith(`/built/${key}`)).toBe(true);
      }
    }
  });

  it("rejects unknown asset names and Object.prototype keys", () => {
    expect(isBuiltName("")).toBe(false);
    expect(isBuiltName("unknown.wasm")).toBe(false);
    expect(isBuiltName("toString")).toBe(false);
    expect(isBuiltName("constructor")).toBe(false);
    expect(isBuiltName("__proto__")).toBe(false);
  });
});

describe("built() fetch, abort, error handling, and stream cleanup", () => {
  it("fetches the registered URL, forwards AbortSignal, and returns ok Response", async () => {
    const controller = new AbortController();
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("wasm-bytes", { status: 200 }));

    const res = await built("simdkernel_plain.wasm", controller.signal);
    expect(res.ok).toBe(true);
    expect(await res.text()).toBe("wasm-bytes");
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy).toHaveBeenCalledWith(BUILT["simdkernel_plain.wasm"], {
      signal: controller.signal,
    });
  });

  it("rejects immediately without calling fetch when AbortSignal is already aborted", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    const withErrorReason = new AbortController();
    const customAbort = new Error("user cancelled");
    withErrorReason.abort(customAbort);
    await expect(built("engine.zip", withErrorReason.signal)).rejects.toBe(customAbort);

    const withStringReason = new AbortController();
    withStringReason.abort("cancelled-string");
    await expect(built("converter.zip", withStringReason.signal)).rejects.toThrow(
      "Aborted fetch of converter.zip",
    );

    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("cancels response body stream on non-ok HTTP status before throwing", async () => {
    let canceled = false;
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array([1, 2, 3]));
      },
      cancel() {
        canceled = true;
      },
    });
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(stream, { status: 503 }));

    await expect(built("engine.zip")).rejects.toThrow("Could not fetch engine.zip: 503");
    expect(canceled).toBe(true);
  });

  it("still throws HTTP status error even if response body cancel rejects", async () => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array([9]));
      },
      cancel() {
        return Promise.reject(new Error("cancel failed"));
      },
    });
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(stream, { status: 500 }));

    await expect(built("converter.zip")).rejects.toThrow("Could not fetch converter.zip: 500");
  });

  it("propagates network fetch failures unchanged", async () => {
    const networkErr = new Error("offline network drop");
    vi.spyOn(globalThis, "fetch").mockRejectedValue(networkErr);

    await expect(built("ceilings_plain.wasm")).rejects.toBe(networkErr);
  });

  it("rejects invalid asset names at runtime without invoking fetch", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const callBuilt = (arg: string): Promise<Response> =>
      Reflect.apply(built, undefined, [arg]);

    await expect(callBuilt("toString")).rejects.toThrow("Unknown built asset: toString");
    await expect(callBuilt("not-a-built-file.wasm")).rejects.toThrow(
      "Unknown built asset: not-a-built-file.wasm",
    );
    expect(fetchSpy).not.toHaveBeenCalled();

    // Compile-time check that Built union accepts valid names
    const validName: Built = "engine.zip";
    expect(isBuiltName(validName)).toBe(true);
  });
});
