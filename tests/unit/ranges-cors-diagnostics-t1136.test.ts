/**
 * T1136: HTTP Range non-support & CORS diagnostic messages and fallback guidance in worker/ranges.ts.
 */
import { beforeAll, describe, expect, it } from "vitest";

let rangesMod: typeof import("../../src/runtime/worker/ranges.ts");

beforeAll(async () => {
  if (typeof globalThis.self === "undefined") {
    Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true });
  }
  rangesMod = await import("../../src/runtime/worker/ranges.ts");
});

describe("T1136: worker/ranges.ts HTTP Range & CORS diagnostics", () => {
  const URL_CUSTOM = "https://mirror.example.com/models/model.safetensors";

  it("produces clear Range non-support diagnostics on HTTP 416 / 405 / 501", () => {
    for (const status of [416, 405, 501]) {
      const f = rangesMod.refused(URL_CUSTOM, new Response("", { status }));
      expect(f.kind).toBe("refused");
      expect(f.message).toMatch(/rejected HTTP Range requests/);
      expect(f.message).toMatch(/local/i);

      const diag = rangesMod.diagnoseRangeError(URL_CUSTOM, f);
      expect(diag.kind).toBe("range_unsupported");
      expect(diag.message).toContain(String(status));
      expect(diag.suggestion).toMatch(/local folder|206 Partial Content/i);
    }
  });

  it("classifies browser CORS TypeErrors with actionable fallback suggestions", () => {
    for (const msg of ["Failed to fetch", "NetworkError when attempting to fetch resource.", "Load failed"]) {
      const diag = rangesMod.diagnoseRangeError(URL_CUSTOM, new TypeError(msg));
      expect(diag.kind).toBe("cors");
      expect(diag.message).toContain("CORS");
      expect(diag.suggestion).toMatch(/local folder|mirror/i);
    }
  });

  it("diagnoses missing CORS-exposed Content-Length in fileSize()", async () => {
    const origFetch = globalThis.fetch;
    try {
      globalThis.fetch = (async () => new Response(null, { status: 200 })) as typeof fetch;
      let caught: unknown;
      try {
        await rangesMod.fileSize(URL_CUSTOM, new AbortController().signal);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(Error);
      const errMsg = caught instanceof Error ? caught.message : String(caught);
      expect(errMsg).toMatch(/Content-Length.*CORS|Access-Control-Expose-Headers/i);
      const diag = rangesMod.diagnoseRangeError(URL_CUSTOM, caught);
      expect(diag.kind).toBe("cors");
      expect(diag.suggestion).toMatch(/Access-Control-Expose-Headers/i);
    } finally {
      globalThis.fetch = origFetch;
    }
  });
});
