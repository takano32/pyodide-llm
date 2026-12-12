// T2387: unit & regression tests for src/runtime/benchmark/sections.ts and sections-line.ts
import { afterEach, describe, expect, it, vi } from "vitest";
import { benchmarkJsonOf, lineResult } from "../../src/bench.ts";
import { normalizeThreadCounts, safeMsPerToken } from "../../src/runtime/benchmark/sections.ts";
import { line, measure } from "../../src/runtime/benchmark/sections-line.ts";

describe("benchmark/sections guards (T2387)", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("sanitizes thread count lists with invalid, duplicate, or fractional values", () => {
    expect(normalizeThreadCounts(undefined)).toEqual([1, 2, 4]);
    expect(normalizeThreadCounts([])).toEqual([1, 2, 4]);
    expect(normalizeThreadCounts([0, -2, Number.NaN, Number.POSITIVE_INFINITY])).toEqual([1]);
    expect(normalizeThreadCounts([1, 2.9, 2, 4.1, 1])).toEqual([1, 2, 4]);
  });

  it("floors coarse/zero timings so GB/s never becomes Infinity or NaN", () => {
    expect(safeMsPerToken([0, 0, 0])).toBeGreaterThan(0);
    expect(Number.isFinite(100 / (safeMsPerToken([0, 0]) / 1000))).toBe(true);
    expect(safeMsPerToken([Number.NaN, -5])).toBe(1e-3);
    expect(safeMsPerToken([12, 4, 8])).toBe(8);
  });

  it("rejects non-positive byte counts before issuing Range requests", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    await expect(measure("https://example.invalid/model.bin", { bytes: 0 })).rejects.toThrow("invalid byte count");
    await expect(measure("https://example.invalid/model.bin", { bytes: -10 })).rejects.toThrow("invalid byte count");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("aborts stalled downloads cleanly on timeout", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((_url: string, init?: RequestInit) => {
        return new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(new Error("aborted")));
        });
      }),
    );
    await expect(
      measure("https://example.invalid/hang.bin", { bytes: 1024, stallMs: 25 }),
    ).rejects.toThrow(/no bytes came for/);
  });

  it("filters invalid pacing rates and produces valid schema v1 JSON output", async () => {
    const chunk = new Uint8Array(64 * 1024).fill(1);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        let sent = false;
        const stream = new ReadableStream<Uint8Array>({
          pull(controller) {
            if (!sent) {
              sent = true;
              controller.enqueue(chunk);
            } else {
              controller.close();
            }
          },
        });
        return new Response(stream, { status: 200 });
      }),
    );
    const stages: string[] = [];
    const found = await line(
      {
        step: "line",
        site: { url: "https://example.invalid/site.bin", bytes: 65536, range: false },
        hf: { url: "https://example.invalid/hf.bin", bytes: 65536 },
        rates: [0, -1, Number.NaN, 1],
        seconds: Number.NaN,
      },
      (name) => stages.push(name),
    );
    expect(found.site && !("error" in found.site)).toBe(true);
    expect(found.hf && !("error" in found.hf)).toBe(true);
    expect(found.paced.length).toBe(1);
    expect(stages.length).toBe(3);

    const section = lineResult({ result: found });
    expect(section.status).toBe("ok");
    const exported = benchmarkJsonOf({
      results: { line: section },
      environment: { userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_4 like Mac OS X)", threads: 6, memory: null },
      exportedAt: "2026-12-12T00:00:00.000Z",
    });
    expect(exported.schemaVersion).toBe(1);
  });
});
