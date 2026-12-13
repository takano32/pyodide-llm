// src/page/chat-windowing.ts (T2898): pure, zero-dependency conversation windowing and
// older-turn folding helpers to keep DOM node counts bounded in long chats (100+ turns).

export interface ChatWindowConfig {
  readonly foldThreshold: number;
  readonly keepRecent: number;
  readonly expandStep: number;
  readonly avgNodesPerTurn: number;
  readonly placeholderNodes: number;
}

export const DEFAULT_WINDOW_CONFIG: ChatWindowConfig = {
  foldThreshold: 40,
  keepRecent: 24,
  expandStep: 20,
  avgNodesPerTurn: 18,
  placeholderNodes: 4,
};

export interface ChatWindowSlice {
  readonly totalTurns: number;
  readonly collapsedCount: number;
  readonly visibleStart: number;
  readonly visibleEnd: number;
  readonly visibleCount: number;
  readonly shouldFold: boolean;
  readonly estimatedDomSavingsRatio: number;
}

export interface WindowingBudgetReport {
  readonly totalTurns: number;
  readonly unwindowedDomNodes: number;
  readonly windowedDomNodes: number;
  readonly savedDomNodes: number;
  readonly savingsRatio: number;
  readonly collapsedCount: number;
  readonly visibleCount: number;
  readonly shouldFold: boolean;
}

function clampInt(value: number | undefined, fallback: number, min: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.max(min, Math.floor(value));
}

export function resolveWindowConfig(config?: Partial<ChatWindowConfig>): ChatWindowConfig {
  return {
    foldThreshold: clampInt(config?.foldThreshold, DEFAULT_WINDOW_CONFIG.foldThreshold, 1),
    keepRecent: clampInt(config?.keepRecent, DEFAULT_WINDOW_CONFIG.keepRecent, 1),
    expandStep: clampInt(config?.expandStep, DEFAULT_WINDOW_CONFIG.expandStep, 1),
    avgNodesPerTurn: clampInt(config?.avgNodesPerTurn, DEFAULT_WINDOW_CONFIG.avgNodesPerTurn, 1),
    placeholderNodes: clampInt(config?.placeholderNodes, DEFAULT_WINDOW_CONFIG.placeholderNodes, 0),
  };
}

export function estimateChatDomNodes(
  turnCount: number,
  avgNodesPerTurn = DEFAULT_WINDOW_CONFIG.avgNodesPerTurn,
): number {
  const turns = clampInt(turnCount, 0, 0);
  const nodesPerTurn = clampInt(avgNodesPerTurn, DEFAULT_WINDOW_CONFIG.avgNodesPerTurn, 1);
  return turns * nodesPerTurn;
}

export function computeChatWindow(
  totalTurns: number,
  expandedCount = 0,
  config?: Partial<ChatWindowConfig>,
): ChatWindowSlice {
  const resolved = resolveWindowConfig(config);
  const turns = clampInt(totalTurns, 0, 0);
  const expanded = clampInt(expandedCount, 0, 0);

  if (turns === 0 || turns <= resolved.foldThreshold) {
    return {
      totalTurns: turns,
      collapsedCount: 0,
      visibleStart: 0,
      visibleEnd: turns,
      visibleCount: turns,
      shouldFold: false,
      estimatedDomSavingsRatio: 0,
    };
  }

  const targetVisible = Math.min(turns, resolved.keepRecent + expanded);
  const collapsedCount = Math.max(0, turns - targetVisible);
  const shouldFold = collapsedCount > 0;
  const visibleStart = collapsedCount;
  const visibleEnd = turns;
  const visibleCount = visibleEnd - visibleStart;

  const unwindowedNodes = estimateChatDomNodes(turns, resolved.avgNodesPerTurn);
  const windowedNodes =
    estimateChatDomNodes(visibleCount, resolved.avgNodesPerTurn) +
    (shouldFold ? resolved.placeholderNodes : 0);
  const estimatedDomSavingsRatio =
    unwindowedNodes > 0 && shouldFold
      ? Math.max(0, (unwindowedNodes - windowedNodes) / unwindowedNodes)
      : 0;

  return {
    totalTurns: turns,
    collapsedCount,
    visibleStart,
    visibleEnd,
    visibleCount,
    shouldFold,
    estimatedDomSavingsRatio,
  };
}

export function measureWindowingBudget(
  totalTurns: number,
  config?: Partial<ChatWindowConfig>,
  expandedCount = 0,
): WindowingBudgetReport {
  const resolved = resolveWindowConfig(config);
  const slice = computeChatWindow(totalTurns, expandedCount, resolved);
  const unwindowedDomNodes = estimateChatDomNodes(slice.totalTurns, resolved.avgNodesPerTurn);
  const windowedDomNodes =
    estimateChatDomNodes(slice.visibleCount, resolved.avgNodesPerTurn) +
    (slice.shouldFold ? resolved.placeholderNodes : 0);
  const savedDomNodes = Math.max(0, unwindowedDomNodes - windowedDomNodes);
  const savingsRatio = unwindowedDomNodes > 0 ? savedDomNodes / unwindowedDomNodes : 0;

  return {
    totalTurns: slice.totalTurns,
    unwindowedDomNodes,
    windowedDomNodes,
    savedDomNodes,
    savingsRatio,
    collapsedCount: slice.collapsedCount,
    visibleCount: slice.visibleCount,
    shouldFold: slice.shouldFold,
  };
}

export function expandChatWindow(
  currentExpanded: number,
  totalTurns: number,
  config?: Partial<ChatWindowConfig>,
): number {
  const resolved = resolveWindowConfig(config);
  const turns = clampInt(totalTurns, 0, 0);
  const current = clampInt(currentExpanded, 0, 0);

  if (turns <= resolved.foldThreshold) {
    return 0;
  }
  const maxExpandable = Math.max(0, turns - resolved.keepRecent);
  return Math.min(maxExpandable, current + resolved.expandStep);
}
