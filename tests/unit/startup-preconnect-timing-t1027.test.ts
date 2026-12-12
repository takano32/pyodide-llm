import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  captureStartupTimings,
  formatStartupTimingLine,
  readTtfbMs,
  readWasmResourceMs,
  type PerformanceLike,
} from "../../src/page/startup-timing.ts";

describe("T1027 startup preconnect hints & phase timing", () => {
  it("index.html includes preconnect and dns-prefetch hints for Pyodide CDN and Hugging Face matching CSP", () => {
    const html = readFileSync(path.resolve("index.html"), "utf8");
    const cspMatch = html.match(/http-equiv="Content-Security-Policy"\s+content="([^"]+)"/);
    expect(cspMatch).not.toBeNull();
    const csp = cspMatch?.[1] ?? "";
    const connectSrc = csp.match(/connect-src\s+([^;]+)/)?.[1] ?? "";

    for (const origin of ["https://cdn.jsdelivr.net", "https://huggingface.co"]) {
      expect(html).toContain(`<link rel="preconnect" href="${origin}" crossorigin />`);
      expect(html).toContain(`<link rel="dns-prefetch" href="${origin}" />`);
      expect(connectSrc).toContain(origin);
    }
  });

  it("captures TTFB, WASM, Pyodide, Model, and total Ready timings from Performance APIs", () => {
    const marks: string[] = [];
    const perf: PerformanceLike = {
      now: () => 3420,
      mark: (name) => marks.push(name),
      getEntriesByType: (type) => {
        if (type === "navigation") {
          return [{ requestStart: 12, responseStart: 54 }];
        }
        if (type === "resource") {
          return [
            { name: "https://cdn.jsdelivr.net/pyodide/v0.27.0/full/pyodide.asm.wasm", duration: 185 },
            { name: "https://example.com/_astro/kernels.wasm", duration: 42 },
            { name: "https://example.com/_astro/main.js", duration: 30 },
          ];
        }
        return [];
      },
    };

    expect(readTtfbMs(perf)).toBe(42);
    expect(readWasmResourceMs(perf)).toBe(227);

    const snapshot = captureStartupTimings({ pyodide: 1.25, download: 1.8, construct: 0.35 }, perf);
    expect(snapshot).toEqual({
      ttfbMs: 42,
      wasmMs: 227,
      pyodideMs: 1250,
      modelMs: 2150,
      totalToReadyMs: 3420,
    });
    expect(marks).toContain("pyodide-llm:ready");
    expect(formatStartupTimingLine(snapshot)).toBe(
      "Startup phases · TTFB 42 ms · WASM 227 ms · Pyodide 1.25 s · Model 2.15 s · Ready 3.42 s",
    );
  });

  it("handles missing Navigation/Resource timing gracefully", () => {
    const snapshot = captureStartupTimings({ pyodide: 0, download: 0.45, construct: 0.12 }, null);
    expect(snapshot.ttfbMs).toBeNull();
    expect(snapshot.wasmMs).toBeNull();
    expect(snapshot.totalToReadyMs).toBeNull();
    expect(formatStartupTimingLine(snapshot)).toBe("Startup phases · Pyodide 0 ms · Model 570 ms");
  });
});
