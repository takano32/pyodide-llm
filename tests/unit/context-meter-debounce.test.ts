// tests/unit/context-meter-debounce.test.ts (T1373)
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  computeAdaptiveDebounceMs,
  createDebouncedTokenEstimator,
  estimateDraftTokensFast,
} from "../../src/page/context-meter.ts";

describe("T1373 context-meter adaptive debounce and fast token estimator", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("scales debounce delay monotonically with draft length", () => {
    expect(computeAdaptiveDebounceMs(0)).toBe(80);
    expect(computeAdaptiveDebounceMs(500)).toBe(80);
    expect(computeAdaptiveDebounceMs(2_000)).toBe(180);
    expect(computeAdaptiveDebounceMs(16_000)).toBe(320);
    expect(computeAdaptiveDebounceMs(64_000)).toBe(480);
  });

  it("coalesces rapid keystrokes and skips redundant unchanged updates", () => {
    vi.useFakeTimers();
    const calls: Array<{ tokens: number; text: string }> = [];
    const estimator = createDebouncedTokenEstimator((tokens, text) => {
      calls.push({ tokens, text });
    });

    expect(estimator.schedule("hello")).toBe(80);
    expect(estimator.pending()).toBe(true);
    vi.advanceTimersByTime(40);
    expect(estimator.schedule("hello world")).toBe(80);
    vi.advanceTimersByTime(79);
    expect(calls).toHaveLength(0);
    vi.advanceTimersByTime(1);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.text).toBe("hello world");
    expect(estimator.pending()).toBe(false);

    // Same text again should not reschedule
    expect(estimator.schedule("hello world")).toBe(0);
    expect(estimator.pending()).toBe(false);
    vi.advanceTimersByTime(500);
    expect(calls).toHaveLength(1);
  });

  it("supports cancel() and flush() deterministically", () => {
    vi.useFakeTimers();
    const calls: string[] = [];
    const estimator = createDebouncedTokenEstimator((_tokens, text) => calls.push(text));

    estimator.schedule("draft-1");
    estimator.cancel();
    expect(estimator.pending()).toBe(false);
    vi.advanceTimersByTime(500);
    expect(calls).toEqual([]);

    estimator.schedule("draft-2");
    estimator.flush();
    expect(estimator.pending()).toBe(false);
    expect(calls).toEqual(["draft-2"]);
  });

  it("estimates 120k-char Japanese/English drafts quickly via bounded sampling", () => {
    const hugeDraft = "WebGPUローカル推論テスト。Hello world! ".repeat(4_000);
    expect(hugeDraft.length).toBeGreaterThan(100_000);
    const start = performance.now();
    const tokens = estimateDraftTokensFast(hugeDraft);
    const elapsedMs = performance.now() - start;
    expect(tokens).toBeGreaterThan(20_000);
    expect(elapsedMs).toBeLessThan(50);
    expect(estimateDraftTokensFast("")).toBe(0);
  });
});
