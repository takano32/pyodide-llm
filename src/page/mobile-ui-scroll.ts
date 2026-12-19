// src/page/mobile-ui-scroll.ts (T993, T998, T3163.2.1):
// Chat auto-scroll pinning, floating scroll jump button, and orientation scroll-anchor ratio helpers.
import { onLocaleChange, t } from "./i18n.ts";
import { getDomElement } from "./dom-registry.ts";

export interface ChatScrollState {
  readonly scrollTop: number;
  readonly scrollHeight: number;
  readonly clientHeight: number;
}

export const AUTO_SCROLL_BOTTOM_THRESHOLD_PX = 40;
export const SCROLL_TO_BOTTOM_SHOW_THRESHOLD_PX = 120;

/**
 * T993: Return true when the user is pinned near the bottom of `#chat` so streaming auto-scroll
 * should follow new output, and false when the user has scrolled up to read earlier messages.
 */
export function isNearChatBottom(
  state: ChatScrollState,
  thresholdPx: number = AUTO_SCROLL_BOTTOM_THRESHOLD_PX,
): boolean {
  return state.scrollHeight - state.scrollTop - state.clientHeight <= thresholdPx;
}

export type ChatScrollJumpMode = "hidden" | "bottom" | "top";

/**
 * Determine the floating chat scroll button mode:
 * - `"hidden"` when `#chat` does not overflow beyond `thresholdPx`
 * - `"bottom"` when overflowing and scrolled away from the bottom (shows `↓`, jumps to latest)
 * - `"top"` when overflowing and at/near the bottom (shows `↑`, jumps to top)
 */
export function chatScrollJumpMode(
  state: ChatScrollState,
  thresholdPx: number = SCROLL_TO_BOTTOM_SHOW_THRESHOLD_PX,
): ChatScrollJumpMode {
  if (state.scrollHeight <= state.clientHeight + thresholdPx) return "hidden";
  return isNearChatBottom(state, thresholdPx) ? "top" : "bottom";
}

/**
 * T993: Show the floating jump-to-bottom button only when `#chat` overflows and the user has
 * scrolled away from the latest message.
 */
export function shouldShowScrollToBottomButton(
  state: ChatScrollState,
  thresholdPx: number = SCROLL_TO_BOTTOM_SHOW_THRESHOLD_PX,
): boolean {
  return chatScrollJumpMode(state, thresholdPx) === "bottom";
}

/**
 * T993: Sync `#scroll-to-bottom` button visibility and direction (`↓` bottom / `↑` top)
 * during streaming and manual scrolling.
 */
export function syncScrollToBottomButton(): void {
  if (typeof document === "undefined") return;
  const chatEl = getDomElement("chat");
  const btn = getDomElement("scroll-to-bottom");
  if (!chatEl || !(btn instanceof HTMLButtonElement)) return;
  const mode = chatScrollJumpMode({
    scrollTop: chatEl.scrollTop,
    scrollHeight: chatEl.scrollHeight,
    clientHeight: chatEl.clientHeight,
  });
  btn.dataset.mode = mode;
  if (mode === "hidden") {
    btn.hidden = true;
    return;
  }
  btn.hidden = false;
  btn.textContent = mode === "top" ? "↑" : "↓";
  const label = t(mode === "top" ? "chat.scrollToTop" : "chat.scrollToBottom");
  btn.setAttribute("aria-label", label);
  btn.title = label;
}

/**
 * T993: Mount the floating jump-to-bottom / jump-to-top button above `<footer>` and wire passive scroll tracking.
 */
export function mountChatScrollFollowUI(): void {
  if (typeof document === "undefined") return;
  const chatEl = getDomElement("chat");
  const footer = document.querySelector("footer");
  if (!chatEl || !footer) return;

  const existing = getDomElement("scroll-to-bottom");
  let btn: HTMLButtonElement;
  if (existing instanceof HTMLButtonElement) {
    btn = existing;
  } else {
    btn = document.createElement("button");
    btn.id = "scroll-to-bottom";
    btn.type = "button";
    btn.className = "scroll-to-bottom-btn";
    btn.hidden = true;
    btn.textContent = "↓";
    footer.prepend(btn);
  }
  onLocaleChange(syncScrollToBottomButton);

  btn.addEventListener("click", () => {
    const reduced = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const mode = btn.dataset.mode === "top" ? "top" : "bottom";
    const targetTop = mode === "top" ? 0 : chatEl.scrollHeight;
    if (typeof chatEl.scrollTo === "function") {
      chatEl.scrollTo({ top: targetTop, behavior: reduced ? "auto" : "smooth" });
    } else {
      chatEl.scrollTop = targetTop;
    }
    syncScrollToBottomButton();
  });

  chatEl.addEventListener("scroll", syncScrollToBottomButton, { passive: true });
  // T3164.2.1: Defer initial layout measurement past first paint to avoid forced synchronous reflow during boot.
  if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
    window.requestAnimationFrame(() => syncScrollToBottomButton());
  } else {
    syncScrollToBottomButton();
  }
}

/**
 * T998: Compute normalized [0, 1] scroll ratio for `#chat` before viewport rotation/resize.
 */
export function computeScrollAnchorRatio(state: ChatScrollState): number {
  const maxScroll = state.scrollHeight - state.clientHeight;
  if (maxScroll <= 0) return 1;
  if (isNearChatBottom(state)) return 1;
  return Math.max(0, Math.min(1, state.scrollTop / maxScroll));
}

/**
 * T998: Restore `#chat.scrollTop` from a saved [0, 1] scroll ratio after rotation settles.
 */
export function restoreScrollTopFromRatio(
  ratio: number,
  scrollHeight: number,
  clientHeight: number,
): number {
  const maxScroll = Math.max(0, scrollHeight - clientHeight);
  const clamped = Math.max(0, Math.min(1, ratio));
  return Math.round(clamped * maxScroll);
}
