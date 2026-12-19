// src/page/mobile-ui-geometry.ts (T978, T981, T984, T986, T988, T989, T994, T1000, T2092, T2093, T3163.2.1):
// Pure mobile layout geometry, keyboard/viewport classification, gesture/focus guards, and attach-sheet control builders.
import { type MessageKey, t } from "./i18n.ts";
import { getDomElement } from "./dom-registry.ts";

export interface AttachSheetRect {
  readonly left: number;
  readonly right: number;
  readonly top: number;
  readonly bottom: number;
}

export interface AttachSheetViewport {
  readonly width: number;
  readonly height: number;
  readonly offsetLeft?: number;
  readonly offsetTop?: number;
}

export interface AttachSheetPosition {
  readonly left: number;
  readonly bottom: number;
  readonly maxHeight: number;
}

export const SHEET_EDGE_MARGIN = 16;
export const SHEET_DEFAULT_WIDTH = 320;
const SHEET_TRIGGER_GAP = 10;
const SHEET_MIN_HEIGHT = 160;

/**
 * Compute clamped `#attach-sheet` coordinates within the active visual viewport.
 * Prevents right-edge clipping on narrow screens, RTL layouts, and landscape mode,
 * and keeps the sheet anchored above the trigger during Android Chrome soft-keyboard transitions.
 */
export function computeAttachSheetPosition(
  triggerRect: AttachSheetRect,
  viewport: AttachSheetViewport,
  sheetWidth: number = SHEET_DEFAULT_WIDTH,
  dir: string = "ltr",
): AttachSheetPosition {
  const vw = Math.max(240, viewport.width);
  const vh = Math.max(200, viewport.height);
  const offsetLeft = viewport.offsetLeft ?? 0;
  const offsetTop = viewport.offsetTop ?? 0;

  const effectiveWidth = Math.min(
    sheetWidth > 0 ? sheetWidth : SHEET_DEFAULT_WIDTH,
    Math.max(200, vw - SHEET_EDGE_MARGIN * 2),
  );
  const minLeft = offsetLeft + SHEET_EDGE_MARGIN;
  const maxLeft = Math.max(minLeft, offsetLeft + vw - effectiveWidth - SHEET_EDGE_MARGIN);
  const preferredLeft = dir === "rtl" ? triggerRect.right - effectiveWidth : triggerRect.left;
  const left = Math.round(Math.min(maxLeft, Math.max(minLeft, preferredLeft)));

  const visibleBottom = offsetTop + vh;
  const rawBottom = visibleBottom - triggerRect.top + SHEET_TRIGGER_GAP;
  const maxBottom = Math.max(SHEET_EDGE_MARGIN, vh - SHEET_MIN_HEIGHT - SHEET_EDGE_MARGIN);
  const bottom = Math.round(Math.min(maxBottom, Math.max(SHEET_EDGE_MARGIN, rawBottom)));

  const availableAbove = triggerRect.top - offsetTop - SHEET_EDGE_MARGIN - SHEET_TRIGGER_GAP;
  const maxAllowedHeight = Math.max(SHEET_MIN_HEIGHT, vh - SHEET_EDGE_MARGIN * 2);
  const maxHeight = Math.round(Math.min(maxAllowedHeight, Math.max(SHEET_MIN_HEIGHT, availableAbove)));

  return { left, bottom, maxHeight };
}

export interface AttachFocusRestoreContext {
  readonly filePickerLaunched: boolean;
  readonly activeElementIsPrompt?: boolean;
}

/**
 * T988: Decide whether closing `#attach-sheet` should restore focus to `#attach-open`.
 */
export function shouldRestoreAttachTriggerFocus(ctx: AttachFocusRestoreContext): boolean {
  if (ctx.filePickerLaunched) return false;
  if (ctx.activeElementIsPrompt) return false;
  return true;
}

export function buildAttachActionButton(
  id: string,
  labelKey: MessageKey,
  hintKey: MessageKey,
  onClick: () => void,
): HTMLButtonElement {
  const btn = document.createElement("button");
  btn.id = id;
  btn.type = "button";
  btn.className = "attach-action-btn";
  const titleSpan = document.createElement("span");
  titleSpan.className = "attach-action-label";
  titleSpan.dataset.i18n = labelKey;
  titleSpan.textContent = t(labelKey);
  const hintSpan = document.createElement("span");
  hintSpan.className = "attach-action-hint";
  hintSpan.dataset.i18n = hintKey;
  hintSpan.textContent = t(hintKey);
  btn.append(titleSpan, hintSpan);
  btn.addEventListener("click", onClick);
  return btn;
}

export function buildRagModeMirrorRow(): HTMLLabelElement {
  const ragModeWrap = document.createElement("label");
  ragModeWrap.className = "attach-mode-row";
  const ragModeText = document.createElement("span");
  ragModeText.dataset.i18n = "attach.ragMode";
  ragModeText.textContent = t("attach.ragMode");
  ragModeWrap.appendChild(ragModeText);
  const ragModeMirror = document.createElement("select");
  ragModeMirror.id = "attach-rag-mode";
  ragModeMirror.dataset.i18nAria = "attach.ragMode";
  ragModeMirror.setAttribute("aria-label", t("attach.ragMode"));
  const srcMode = getDomElement("rag-search-mode");
  if (srcMode instanceof HTMLSelectElement) {
    for (const opt of Array.from(srcMode.options)) {
      const cloned = document.createElement("option");
      cloned.value = opt.value;
      cloned.textContent = opt.textContent;
      cloned.selected = opt.selected;
      ragModeMirror.appendChild(cloned);
    }
    ragModeMirror.addEventListener("change", () => {
      srcMode.value = ragModeMirror.value;
      srcMode.dispatchEvent(new Event("change", { bubbles: true }));
    });
    srcMode.addEventListener("change", () => {
      ragModeMirror.value = srcMode.value;
    });
  }
  ragModeWrap.appendChild(ragModeMirror);
  return ragModeWrap;
}

const KEYBOARD_COMPACT_MAX_HEIGHT = 440;
const MOBILE_MAX_WIDTH = 640;
const PINCH_ZOOM_THRESHOLD = 1.05;

export interface ViewportMetrics {
  readonly innerWidth: number;
  readonly innerHeight: number;
  readonly visualWidth?: number;
  readonly visualHeight?: number;
  readonly visualScale?: number;
  readonly promptFocused: boolean;
}

export interface ViewportKeyboardState {
  readonly appHeightPx: number;
  readonly keyboardOpen: boolean;
  readonly landscapeCompact: boolean;
  readonly isPinchZoomed: boolean;
}

/**
 * Reconcile Android Chrome (`interactive-widget=resizes-content`) and iOS Safari (`visualViewport`)
 * height signals without double-shrinking, false keyboard triggers during pinch-zoom, or
 * false `keyboard-open` classification on idle landscape mobile screens.
 */
export function computeViewportKeyboardState(metrics: ViewportMetrics): ViewportKeyboardState {
  const scale = metrics.visualScale ?? 1;
  const isPinchZoomed = scale > PINCH_ZOOM_THRESHOLD;
  const vw = isPinchZoomed ? metrics.innerWidth : (metrics.visualWidth ?? metrics.innerWidth);
  const rawVisualHeight = metrics.visualHeight ?? metrics.innerHeight;
  const vh = isPinchZoomed
    ? metrics.innerHeight
    : (metrics.innerHeight > 0 && rawVisualHeight > 0
      ? Math.min(metrics.innerHeight, rawVisualHeight)
      : Math.max(metrics.innerHeight, rawVisualHeight));
  const appHeightPx = vh > 0 ? Math.round(vh) : 0;
  const isLandscape = vw > appHeightPx && appHeightPx > 0;
  const narrow = vw <= MOBILE_MAX_WIDTH;
  const shortViewport = appHeightPx > 0 && appHeightPx < KEYBOARD_COMPACT_MAX_HEIGHT;
  const landscapeCompact = !isPinchZoomed && isLandscape && appHeightPx > 0 && appHeightPx <= KEYBOARD_COMPACT_MAX_HEIGHT;
  const keyboardOpen = !isPinchZoomed && (
    isLandscape
      ? (appHeightPx > 0 && appHeightPx <= 480 && metrics.promptFocused)
      : (narrow && (shortViewport || metrics.promptFocused))
  );
  return { appHeightPx, keyboardOpen, landscapeCompact, isPinchZoomed };
}

export interface PromptKeyEventLike {
  readonly key: string;
  readonly ctrlKey: boolean;
  readonly metaKey: boolean;
  readonly isComposing?: boolean;
  readonly keyCode?: number;
}

/**
 * T984: Guard against accidental submit during Japanese/CJK IME composition.
 */
export function shouldSubmitOnPromptKeydown(
  event: PromptKeyEventLike,
  compositionActive: boolean = false,
): boolean {
  if (compositionActive) return false;
  if (event.isComposing) return false;
  if (event.keyCode === 229 || event.key === "Process") return false;
  return event.key === "Enter" && (event.ctrlKey || event.metaKey);
}

/**
 * T986: Determine whether a touch gesture is a clear swipe-to-dismiss gesture.
 */
export function shouldSwipeDismiss(
  deltaX: number,
  deltaY: number,
  direction: "right" | "down",
  thresholdPx: number = 72,
): boolean {
  if (direction === "right") {
    return deltaX >= thresholdPx && Math.abs(deltaX) > Math.abs(deltaY) * 1.4;
  }
  return deltaY >= thresholdPx && Math.abs(deltaY) > Math.abs(deltaX) * 1.4;
}

/** T2092: Cap textarea height to computed CSS max-height and enable internal scroll on 10+ line paste. */
export function computePromptHeight(
  scrollHeight: number,
  maxHeightPx: number,
): { heightPx: number; scrollable: boolean } {
  const safeScroll = Math.max(0, Math.ceil(scrollHeight));
  if (Number.isFinite(maxHeightPx) && maxHeightPx > 0 && safeScroll > maxHeightPx) {
    return { heightPx: Math.floor(maxHeightPx), scrollable: true };
  }
  return { heightPx: safeScroll, scrollable: false };
}

/** T2093: Decide whether to dismiss the mobile virtual keyboard or keep focus after composer submit. */
export function postSubmitKeyboardAction(opts: {
  coarsePointer: boolean;
  viewportHeight: number;
  submittedViaKeyboard: boolean;
}): "blur" | "keep-focus" {
  if (!opts.coarsePointer || opts.submittedViaKeyboard) return "keep-focus";
  return opts.viewportHeight <= 500 ? "blur" : "keep-focus";
}

/** T2093: Reset textarea inline height/scroll after submit and apply mobile keyboard blur/keep-focus policy. */
export function resetPromptAfterSubmit(
  el: { style: { height: string; overflowY: string }; scrollTop: number; blur?: () => void },
  action: "blur" | "keep-focus",
  fitFn: () => void,
): void {
  el.style.height = "";
  el.style.overflowY = "hidden";
  el.scrollTop = 0;
  fitFn();
  if (action === "blur" && typeof el.blur === "function") {
    el.blur();
  }
}

export interface LoadStatsCloseContext {
  readonly isOpen: boolean;
  readonly key?: string;
  readonly targetInsideLoad?: boolean;
}

/** T989: Decide whether an Escape keypress or outside pointerdown should close `#load`. */
export function shouldCloseLoadStatsOnEvent(ctx: LoadStatsCloseContext): boolean {
  if (!ctx.isOpen) return false;
  if (ctx.key !== undefined) return ctx.key === "Escape";
  return ctx.targetInsideLoad === false;
}

export const STOP_TAP_GUARD_MS = 350;

/** T994: Ignore accidental double-tap on `#run` immediately after submitting a prompt. */
export function shouldIgnoreRapidStopTap(
  nowMs: number,
  runStartedAtMs: number,
  guardMs: number = STOP_TAP_GUARD_MS,
): boolean {
  if (runStartedAtMs <= 0) return false;
  const elapsed = nowMs - runStartedAtMs;
  return elapsed >= 0 && elapsed < guardMs;
}

/** T1000: Return true when the user currently has a non-empty text selection. */
export function hasActiveTextSelection(
  getSelectionFn: (() => { toString(): string } | null) | undefined =
    typeof window !== "undefined" && typeof window.getSelection === "function"
      ? () => window.getSelection()
      : undefined,
): boolean {
  if (!getSelectionFn) return false;
  try {
    const selection = getSelectionFn();
    return Boolean(selection && selection.toString().trim().length > 0);
  } catch (error) {
    console.warn(`mobile-ui: getSelection failed (${error instanceof Error ? error.message : String(error)})`);
    return false;
  }
}

export interface TouchGestureGuardInput {
  readonly hasSelection: boolean;
  readonly isMultiTouch?: boolean;
  readonly targetEditable?: boolean;
}

/** T1000: Decide whether a custom touch/swipe handler should yield to native interactions. */
export function shouldSuppressTouchGesture(input: TouchGestureGuardInput): boolean {
  return input.hasSelection || Boolean(input.isMultiTouch) || Boolean(input.targetEditable);
}
