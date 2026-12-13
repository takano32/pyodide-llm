// T2395: Unit & contract tests for benchmark Markdown table formatting,
// one-click clipboard copy behavior, fallback handling, and a11y attributes.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  type BenchmarkExport,
  type BenchmarkMarkdownRow,
  copyBenchmarkMarkdownTable,
  escapeMarkdownCell,
  formatBenchmarkMarkdownTable,
  formatMetricValue,
  rowsFromBenchmarkExport,
} from "../../src/bench.ts";

const ROOT = process.cwd();
const BENCH_HTML = fs.readFileSync(path.resolve(ROOT, "benchmark/index.html"), "utf8");
const RUN_TS = fs.readFileSync(path.resolve(ROOT, "src/benchmark/run.ts"), "utf8");
const REPORT_TS = fs.readFileSync(path.resolve(ROOT, "src/benchmark/report.ts"), "utf8");
const MD_TABLE_TS = fs.readFileSync(path.resolve(ROOT, "src/benchmark/tables/markdown-table.ts"), "utf8");

describe("T2395: formatBenchmarkMarkdownTable & escaping", () => {
  it("renders valid GFM headers, alignment, metadata, and formatted numeric/string rows", () => {
    const rows: BenchmarkMarkdownRow[] = [
      { section: "GPU", metric: "Llama 3.2 1B", value: 42.3456, unit: "tok/s", notes: "112.4 GB/s" },
      { section: "CPU", metric: "Peak bandwidth", value: 16, unit: "GB/s", notes: "4 threads" },
      { section: "Storage", metric: "OPFS read", value: "verified" },
    ];

    const md = formatBenchmarkMarkdownTable(rows, {
      title: "Benchmark Summary",
      device: "macos-chrome-apple-m2-8c-16gb",
      exportedAt: "2026-12-13T10:00:00.000Z",
    });

    const lines = md.split("\n");
    expect(lines[0]).toBe("### Benchmark Summary");
    expect(lines[1]).toBe("Device: `macos-chrome-apple-m2-8c-16gb` · Exported: 2026-12-13T10:00:00.000Z");
    expect(lines[2]).toBe("");
    expect(lines[3]).toBe("| Section | Metric | Value | Notes |");
    expect(lines[4]).toBe("| --- | --- | ---: | --- |");
    expect(lines[5]).toBe("| GPU | Llama 3.2 1B | 42.35 tok/s | 112.4 GB/s |");
    expect(lines[6]).toBe("| CPU | Peak bandwidth | 16 GB/s | 4 threads |");
    expect(lines[7]).toBe("| Storage | OPFS read | verified | — |");
  });

  it("escapes pipes and newlines in cells so Markdown tables stay well-formed", () => {
    expect(escapeMarkdownCell("Apple | M2\nPro\r\nMax")).toBe("Apple \\| M2 Pro Max");

    const md = formatBenchmarkMarkdownTable([
      { section: "GPU | WebGPU", metric: "Adapter\nName", value: "Metal | Apple\r\nGPU", notes: "line1\nline2 | ok" },
    ]);
    const dataLine = md.split("\n")[2];
    expect(dataLine).toBe("| GPU \\| WebGPU | Adapter Name | Metal \\| Apple GPU | line1 line2 \\| ok |");
    // Every data line should contain no raw newline inside cells.
    expect(md.split("\n").length).toBe(3);
  });

  it("handles empty rows and NaN / Infinity / null / undefined / blank values safely", () => {
    const emptyMd = formatBenchmarkMarkdownTable([]);
    expect(emptyMd.split("\n")).toEqual([
      "| Section | Metric | Value | Notes |",
      "| --- | --- | ---: | --- |",
      "| — | — | No benchmark results | — |",
    ]);

    expect(formatMetricValue(Number.NaN, { unit: "tok/s" })).toBe("—");
    expect(formatMetricValue(Number.POSITIVE_INFINITY, { unit: "GB/s" })).toBe("—");
    expect(formatMetricValue(Number.NEGATIVE_INFINITY, { unit: "ms" })).toBe("—");
    expect(formatMetricValue(null)).toBe("—");
    expect(formatMetricValue(undefined)).toBe("—");
    expect(formatMetricValue("   ")).toBe("—");
    expect(formatMetricValue(undefined, { missingValue: "N/A" })).toBe("N/A");

    const md = formatBenchmarkMarkdownTable(
      [
        { section: "GPU", metric: "Broken bandwidth", value: Number.NaN, unit: "GB/s" },
        { section: "CPU", metric: "Unbounded rate", value: Number.POSITIVE_INFINITY, unit: "tok/s" },
        { section: "Line", metric: "Missing", value: null, notes: "" },
      ],
      { missingValue: "N/A" },
    );
    expect(md).not.toContain("NaN");
    expect(md).not.toContain("Infinity");
    expect(md).toContain("| GPU | Broken bandwidth | N/A | N/A |");
    expect(md).toContain("| CPU | Unbounded rate | N/A | N/A |");
    expect(md).toContain("| Line | Missing | N/A | N/A |");
  });

  it("extracts summary rows from a structured BenchmarkExport payload", () => {
    const sampleExport: BenchmarkExport = {
      schemaVersion: 1,
      exportedAt: "2026-12-13T10:00:00.000Z",
      deviceKey: "linux-chrome-gpu-8c-16gb",
      environment: { userAgent: "Chrome", threads: 8, memory: 16 },
      adapter: { adapter: "Vulkan | Mesa", fallback: false },
      measured: {
        name: "Shisa 350M",
        pyodide: "0.27",
        rows: [
          { round: 1, tokens: 32, ms: 1000, speed: 32, first: 100 },
          { round: 2, tokens: 32, ms: 1000, speed: 36, first: 90 },
        ],
      },
      pipelineCompile: { pipelineCount: 18, compileMs: 245.5 },
      thermalDrift: { ratio: 0.94, firstSpeed: 36, lastSpeed: 33.84, severity: "ok" },
      nextgen: null,
      results: {
        cpu: {
          status: "ok",
          markdown: "",
          data: {
            backend: "wasm",
            shared: true,
            megabytes: 128,
            tokenMegabytes: 64,
            layerWeights: 7,
            ceilings: {},
            rows: [
              { asked: 1, threads: 1, msPerToken: 80, GBps: 12.5, promptMsPerToken: 40, finite: true },
              { asked: 4, threads: 4, msPerToken: 25, GBps: 38.4, promptMsPerToken: 15, finite: true },
            ],
          },
        },
        storage: {
          status: "ok",
          markdown: "",
          data: {
            mib: 64,
            pieces: 8,
            openSeconds: 0.01,
            secondHandle: "ok",
            truncateSeconds: 0.01,
            sequential: { seconds: 0.2, flushSeconds: 0.05 },
            scattered: { seconds: 0.3, flushSeconds: 0.05 },
            scatteredFlushEach: { seconds: 0.4, flushSeconds: 0.1 },
            read: { seconds: 0.5, wrong: 0 },
            reopen: "ok",
          },
        },
      },
    };

    const rows = rowsFromBenchmarkExport(sampleExport);
    expect(rows.map((r) => `${r.section}:${r.metric}`)).toEqual([
      "GPU:Adapter",
      "Model:Shisa 350M",
      "CPU:Peak bandwidth",
      "GPU:Pipeline compile",
      "Thermal:Speed retention",
      "Storage:OPFS read",
    ]);

    const md = formatBenchmarkMarkdownTable(rows, { device: sampleExport.deviceKey });
    expect(md).toContain("Vulkan \\| Mesa");
    expect(md).toContain("34 tok/s");
    expect(md).toContain("38.40 GB/s");
    expect(md).toContain("128 MiB/s");
  });
});

describe("T2395: copyBenchmarkMarkdownTable clipboard & fallback behavior", () => {
  it("writes Markdown table to clipboard on success without calling fallback", async () => {
    const writeText = vi.fn(async (_text: string) => {});
    const onFallback = vi.fn();
    const md = formatBenchmarkMarkdownTable([{ section: "GPU", metric: "Bandwidth", value: 120, unit: "GB/s" }]);

    const res = await copyBenchmarkMarkdownTable(md, { clipboard: { writeText }, onFallback });
    expect(res).toEqual({ ok: true, method: "clipboard" });
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText).toHaveBeenCalledWith(md);
    expect(onFallback).not.toHaveBeenCalled();
  });

  it("triggers fallback cleanly when Clipboard API is unavailable or rejects", async () => {
    const onFallbackUnavailable = vi.fn();
    const resUnavailable = await copyBenchmarkMarkdownTable("| a |", {
      clipboard: undefined,
      onFallback: onFallbackUnavailable,
    });
    expect(resUnavailable.ok).toBe(false);
    expect(resUnavailable.method).toBe("fallback");
    expect(onFallbackUnavailable).toHaveBeenCalledTimes(1);

    const onFallbackRejected = vi.fn();
    const resRejected = await copyBenchmarkMarkdownTable("| a |", {
      clipboard: {
        writeText: async () => {
          throw new Error("Permission denied");
        },
      },
      onFallback: onFallbackRejected,
    });
    expect(resRejected).toEqual({ ok: false, method: "fallback", error: "Permission denied" });
    expect(onFallbackRejected).toHaveBeenCalledTimes(1);
  });
});

describe("T2395: benchmark UI wiring, a11y attributes, and strict TypeScript hygiene", () => {
  it("exposes an accessible one-click copy button and polite status regions in benchmark/index.html", () => {
    expect(BENCH_HTML).toContain('id="copy-markdown-table"');
    expect(BENCH_HTML).toMatch(/<button[^>]*id="copy-markdown-table"[^>]*type="button"[^>]*aria-label=/);
    expect(BENCH_HTML).toMatch(/<p[^>]*id="copy-status"[^>]*role="status"[^>]*aria-live="polite"/);
    expect(BENCH_HTML).toMatch(/<p[^>]*id="clipboard"[^>]*role="status"[^>]*aria-live="polite"/);
    expect(RUN_TS).toContain('getElementById("copy-markdown-table")');
    expect(RUN_TS).toContain("copyBenchmarkMarkdownTable(");
    expect(REPORT_TS).toContain("formatBenchmarkMarkdownTable(");
    expect(REPORT_TS).toContain("rowsFromBenchmarkExport(");
  });

  it("keeps markdown-table.ts free of any, @ts-ignore, non-const as casts, and non-null assertions", () => {
    const clean = MD_TABLE_TS.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
    expect(clean).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(MD_TABLE_TS).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(clean).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toMatch(/catch\s*\{\s*\}/);
  });
});
