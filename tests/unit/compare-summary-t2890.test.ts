// T2890: Unit tests for 2-model comparison parallel summary metrics
// (elapsed time, tok/s, token count, deltas, and Markdown table rendering).

import { describe, expect, it } from "vitest";
import {
  buildCompareSummary,
  type CompareSnapshot,
  formatComparisonMarkdown,
  formatElapsedMs,
  formatParallelSummaryText,
  formatSpeedBadge,
  resolveElapsedMs,
  runSequentialComparison,
} from "../../src/page/compare.ts";

describe("T2890: compare parallel summary metrics", () => {
  it("resolves explicit elapsedMs and derives fallback elapsedMs from ttftMs + tokens / tokPerSec", () => {
    expect(resolveElapsedMs({ ttftMs: 120, tokPerSec: 25, memoryMb: 512, tokens: 50, elapsedMs: 2450 })).toBe(2450);
    // Fallback: 120 ms TTFT + (50 / 25) * 1000 ms = 2120 ms
    expect(resolveElapsedMs({ ttftMs: 120, tokPerSec: 25, memoryMb: 512, tokens: 50 })).toBe(2120);
    expect(resolveElapsedMs({ ttftMs: null, tokPerSec: null, memoryMb: null, tokens: 0 })).toBeNull();

    expect(formatElapsedMs(null)).toBe("—");
    expect(formatElapsedMs(450)).toBe("450 ms");
    expect(formatElapsedMs(2120)).toBe("2.12 s");
  });

  it("builds parallel side-by-side summary with elapsed time, tok/s, token count, and deltas", () => {
    const snap: CompareSnapshot = {
      prompt: "Explain WebGPU.",
      a: {
        label: "Qwen3 0.6B",
        status: "ok",
        output: "WebGPU is a modern graphics API.",
        metrics: { ttftMs: 150, tokPerSec: 20.0, memoryMb: 700, tokens: 40, elapsedMs: 2150 },
      },
      b: {
        label: "LFM2 350M",
        status: "ok",
        output: "WebGPU exposes GPU compute.",
        metrics: { ttftMs: 90, tokPerSec: 32.0, memoryMb: 420, tokens: 48, elapsedMs: 1590 },
      },
      badge: "",
    };
    snap.badge = formatSpeedBadge(snap.a, snap.b);

    const summary = buildCompareSummary(snap);
    expect(summary.a.elapsedText).toBe("2.15 s");
    expect(summary.a.tokPerSecText).toBe("20.0 tok/s");
    expect(summary.a.tokens).toBe(40);
    expect(summary.b.elapsedText).toBe("1.59 s");
    expect(summary.b.tokPerSecText).toBe("32.0 tok/s");
    expect(summary.b.tokens).toBe(48);
    expect(summary.speedRatioBvsA).toBeCloseTo(1.6, 5);
    expect(summary.fasterLabel).toBe("LFM2 350M");
    expect(summary.elapsedDeltaMs).toBe(-560);
    expect(summary.tokenDelta).toBe(8);

    const text = formatParallelSummaryText(snap);
    expect(text).toContain("Qwen3 0.6B: 2.15 s · 20.0 tok/s · 40 tok");
    expect(text).toContain("LFM2 350M: 1.59 s · 32.0 tok/s · 48 tok");
    expect(text).toContain("LFM2 350M 1.60× tok/s");
    expect(text).toContain("Δtime -560 ms");
  });

  it("renders parallel elapsed time, tok/s, and token count in Markdown comparison table", () => {
    const snap: CompareSnapshot = {
      prompt: "Write a haiku.",
      a: {
        label: "Model A",
        status: "ok",
        output: "Silent winter pond",
        metrics: { ttftMs: 100, tokPerSec: 15.5, memoryMb: 500, tokens: 31, elapsedMs: 2100 },
      },
      b: {
        label: "Model B",
        status: "error",
        output: "",
        metrics: { ttftMs: null, tokPerSec: null, memoryMb: null, tokens: 0 },
        error: "OOM",
      },
      badge: "Partial result (error)",
    };

    const md = formatComparisonMarkdown(snap);
    expect(md).toContain("**Parallel Metrics:** Model A: 2.10 s · 15.5 tok/s · 31 tok | Model B: — · — · 0 tok");
    expect(md).toContain("| Model | Status | TTFT | Speed | Memory | Tokens |");
    expect(md).toContain("| Model A | `ok` | 100 ms | 15.5 tok/s | 500 MB | 31 |");
    expect(md).toContain("| Model B | `error` | — | — | — | 0 |");
  });

  it("records wall-clock elapsedMs in runSequentialComparison when runModel omits it", async () => {
    const released: string[] = [];
    const snap = await runSequentialComparison({
      prompt: "Hello",
      modelA: "m-a",
      modelB: "m-b",
      runModel: async (id) => ({
        output: `out:${id}`,
        metrics: { ttftMs: 50, tokPerSec: id === "m-a" ? 10 : 20, memoryMb: 300, tokens: 20 },
      }),
      releaseModel: async (id) => {
        released.push(id);
      },
    });

    expect(released).toEqual(["m-a", "m-b"]);
    expect(snap.a.status).toBe("ok");
    expect(snap.b.status).toBe("ok");
    expect(typeof snap.a.metrics.elapsedMs).toBe("number");
    expect(typeof snap.b.metrics.elapsedMs).toBe("number");
    expect((snap.a.metrics.elapsedMs ?? -1) >= 0).toBe(true);
    expect((snap.b.metrics.elapsedMs ?? -1) >= 0).toBe(true);
  });
});
