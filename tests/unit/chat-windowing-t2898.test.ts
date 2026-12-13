// T2898: Unit tests for conversation windowing / older-turn folding and DOM-node budget metrics
// in `src/page/chat-windowing.ts`.

import { describe, expect, it } from "vitest";
import {
  computeChatWindow,
  DEFAULT_WINDOW_CONFIG,
  estimateChatDomNodes,
  expandChatWindow,
  measureWindowingBudget,
  resolveWindowConfig,
} from "../../src/page/chat-windowing.ts";

describe("T2898: chat windowing and DOM node reduction for long conversations", () => {
  it("does not fold short chats at or below foldThreshold", () => {
    for (const total of [0, 1, 15, DEFAULT_WINDOW_CONFIG.foldThreshold]) {
      const slice = computeChatWindow(total, 0);
      expect(slice.shouldFold).toBe(false);
      expect(slice.collapsedCount).toBe(0);
      expect(slice.visibleStart).toBe(0);
      expect(slice.visibleEnd).toBe(total);
      expect(slice.visibleCount).toBe(total);
      expect(slice.estimatedDomSavingsRatio).toBe(0);
    }
  });

  it("folds 100-turn and 500-turn chats with >= 60% DOM node reduction", () => {
    const budget100 = measureWindowingBudget(100);
    expect(budget100.shouldFold).toBe(true);
    expect(budget100.visibleCount).toBe(DEFAULT_WINDOW_CONFIG.keepRecent);
    expect(budget100.collapsedCount).toBe(100 - DEFAULT_WINDOW_CONFIG.keepRecent);
    expect(budget100.unwindowedDomNodes).toBe(100 * DEFAULT_WINDOW_CONFIG.avgNodesPerTurn);
    expect(budget100.windowedDomNodes).toBe(
      DEFAULT_WINDOW_CONFIG.keepRecent * DEFAULT_WINDOW_CONFIG.avgNodesPerTurn +
        DEFAULT_WINDOW_CONFIG.placeholderNodes,
    );
    expect(budget100.savedDomNodes).toBe(
      budget100.unwindowedDomNodes - budget100.windowedDomNodes,
    );
    expect(budget100.savingsRatio).toBeGreaterThanOrEqual(0.6);

    const budget500 = measureWindowingBudget(500);
    expect(budget500.shouldFold).toBe(true);
    expect(budget500.visibleCount).toBe(DEFAULT_WINDOW_CONFIG.keepRecent);
    expect(budget500.collapsedCount).toBe(500 - DEFAULT_WINDOW_CONFIG.keepRecent);
    expect(budget500.savingsRatio).toBeGreaterThanOrEqual(0.9);
    expect(budget500.windowedDomNodes).toBe(budget100.windowedDomNodes);
  });

  it("progressively expands older turns without mounting the full history at once", () => {
    const total = 100;
    let expanded = 0;

    // Initial window keeps only the most recent 24 turns
    const initial = computeChatWindow(total, expanded);
    expect(initial.visibleStart).toBe(76);
    expect(initial.visibleEnd).toBe(100);
    expect(initial.collapsedCount).toBe(76);

    // Step 1: +20 turns -> 44 visible, 56 collapsed
    expanded = expandChatWindow(expanded, total);
    expect(expanded).toBe(20);
    const step1 = computeChatWindow(total, expanded);
    expect(step1.visibleCount).toBe(44);
    expect(step1.collapsedCount).toBe(56);
    expect(step1.shouldFold).toBe(true);

    // Step 2: +20 turns -> 64 visible, 36 collapsed
    expanded = expandChatWindow(expanded, total);
    expect(expanded).toBe(40);
    expect(computeChatWindow(total, expanded).collapsedCount).toBe(36);

    // Step 3: +20 turns -> 84 visible, 16 collapsed
    expanded = expandChatWindow(expanded, total);
    expect(expanded).toBe(60);
    expect(computeChatWindow(total, expanded).collapsedCount).toBe(16);

    // Step 4: clamped to max expandable (76) -> all 100 visible, folding disabled
    expanded = expandChatWindow(expanded, total);
    expect(expanded).toBe(76);
    const fullyExpanded = computeChatWindow(total, expanded);
    expect(fullyExpanded.shouldFold).toBe(false);
    expect(fullyExpanded.collapsedCount).toBe(0);
    expect(fullyExpanded.visibleStart).toBe(0);
    expect(fullyExpanded.visibleEnd).toBe(100);
    expect(fullyExpanded.estimatedDomSavingsRatio).toBe(0);

    // Further expansion stays clamped at 76
    expect(expandChatWindow(expanded, total)).toBe(76);
  });

  it("clamps invalid, negative, fractional, and non-finite inputs safely", () => {
    expect(estimateChatDomNodes(-10)).toBe(0);
    expect(estimateChatDomNodes(Number.NaN)).toBe(0);
    expect(estimateChatDomNodes(Number.POSITIVE_INFINITY)).toBe(0);
    expect(estimateChatDomNodes(10.9, 12.7)).toBe(120);

    const negSlice = computeChatWindow(-5, -3);
    expect(negSlice).toEqual({
      totalTurns: 0,
      collapsedCount: 0,
      visibleStart: 0,
      visibleEnd: 0,
      visibleCount: 0,
      shouldFold: false,
      estimatedDomSavingsRatio: 0,
    });

    const badConfig = resolveWindowConfig({
      foldThreshold: -10,
      keepRecent: 0,
      expandStep: Number.NaN,
      avgNodesPerTurn: -5,
      placeholderNodes: -1,
    });
    expect(badConfig).toEqual({
      foldThreshold: 1,
      keepRecent: 1,
      expandStep: DEFAULT_WINDOW_CONFIG.expandStep,
      avgNodesPerTurn: 1,
      placeholderNodes: 0,
    });

    // Short chats return 0 from expandChatWindow
    expect(expandChatWindow(10, 20)).toBe(0);
  });

  it("is deterministic across repeated calls with identical inputs and custom configs", () => {
    const custom = { foldThreshold: 50, keepRecent: 15, expandStep: 10, avgNodesPerTurn: 20 };
    const first = computeChatWindow(120, 10, custom);
    const second = computeChatWindow(120, 10, custom);
    expect(first).toEqual(second);
    expect(first.visibleCount).toBe(25);
    expect(first.collapsedCount).toBe(95);
    expect(first.visibleStart).toBe(95);
    expect(first.visibleEnd).toBe(120);

    const b1 = measureWindowingBudget(120, custom, 10);
    const b2 = measureWindowingBudget(120, custom, 10);
    expect(b1).toEqual(b2);
    expect(b1.savingsRatio).toBeCloseTo(first.estimatedDomSavingsRatio, 12);
  });
});
