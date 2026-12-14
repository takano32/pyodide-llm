import { type MessageKey, onLocaleChange, t } from "./i18n.ts";
import { told } from "../runtime/failure.ts";
// src/page/mobile-ui.ts (T978.2, T978.3, T981):
// Unified "+" attachment popover/bottom-sheet for RAG docs, audio, and vision media,
// active-attachment state tracking, and mobile viewport/keyboard ergonomics.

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

const SHEET_EDGE_MARGIN = 16;
const SHEET_DEFAULT_WIDTH = 320;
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

export function supportsPopoverApi(
  el: { readonly showPopover?: unknown; readonly hidePopover?: unknown },
): boolean {
  return typeof el.showPopover === "function" && typeof el.hidePopover === "function";
}

export interface AttachFocusRestoreContext {
  readonly filePickerLaunched: boolean;
  readonly activeElementIsPrompt?: boolean;
}

/**
 * T988: Decide whether closing `#attach-sheet` should restore focus to `#attach-open`.
 * When closing the sheet to launch a native `input[type=file]` picker (e.g. on Android Chrome),
 * restoring focus immediately causes scroll jumps or inadvertent soft-keyboard activation on cancel.
 */
export function shouldRestoreAttachTriggerFocus(ctx: AttachFocusRestoreContext): boolean {
  if (ctx.filePickerLaunched) return false;
  if (ctx.activeElementIsPrompt) return false;
  return true;
}

function isAttachSheetOpen(sheet: HTMLElement): boolean {
  if (sheet.dataset.open === "true") return true;
  try {
    return sheet.matches(":popover-open");
  } catch (error) {
    console.warn(`isAttachSheetOpen check skipped (${told(error)}): popover pseudo-class unsupported`);
    return false;
  }
}

function setHasItemsFlag(el: HTMLElement | null, value: boolean): void {
  if (!el) return;
  const next = value ? "true" : "false";
  if (el.dataset.hasItems !== next) {
    el.dataset.hasItems = next;
  }
}

function syncAttachmentFlags(): void {
  const ragBar = document.getElementById("rag-bar");
  const ragList = document.getElementById("rag-doc-list");
  const ragProg = document.getElementById("rag-progress");
  const ragCite = document.getElementById("rag-citations");
  const hasRag =
    Boolean(ragList && !ragList.hidden) ||
    Boolean(ragProg && !ragProg.hidden) ||
    Boolean(ragCite && !ragCite.hidden);
  setHasItemsFlag(ragBar, hasRag);

  const audioBar = document.getElementById("audio-attach-bar");
  const audioPrev = document.getElementById("audio-preview");
  const audioErr = document.getElementById("audio-error");
  const audioRec = document.getElementById("audio-rec-btn");
  const isRecording = audioRec?.getAttribute("aria-pressed") === "true";
  const hasAudio =
    Boolean(audioPrev && !audioPrev.hidden) ||
    Boolean(audioErr && !audioErr.hidden) ||
    isRecording;
  setHasItemsFlag(audioBar, hasAudio);

  const visionBar = document.getElementById("vision");
  const imagePrev = document.getElementById("image-previews");
  const imageErr = document.getElementById("image-error");
  const imageName = document.getElementById("image-name");
  const hasVision =
    Boolean(visionBar && !visionBar.hidden) &&
    (Boolean(imagePrev && !imagePrev.hidden) ||
      Boolean(imageErr && !imageErr.hidden) ||
      Boolean(imageName && imageName.textContent && imageName.textContent.trim().length > 0));
  setHasItemsFlag(visionBar, hasVision);

  const attachBtn = document.getElementById("attach-open");
  if (attachBtn) {
    attachBtn.classList.toggle("changed", hasRag || hasAudio || hasVision);
  }
}

function closeAttachPopover(sheet: HTMLElement): void {
  if (sheet.dataset.popoverFallback === "true") {
    sheet.dataset.open = "false";
    const trigger = document.getElementById("attach-open");
    if (trigger) trigger.setAttribute("aria-expanded", "false");
    return;
  }
  if (typeof sheet.hidePopover !== "function") return;
  try {
    if (sheet.matches(":popover-open")) {
      sheet.hidePopover();
    }
  } catch (error) {
    console.warn(`closeAttachPopover skipped (${told(error)}): popover already closed`);
  }
}

export function mountAttachSheetUI(): void {
  if (typeof document === "undefined") return;
  const sheet = document.getElementById("attach-sheet");
  const body = document.getElementById("attach-sheet-body");
  const trigger = document.getElementById("attach-open");
  if (!sheet || !body || !(trigger instanceof HTMLButtonElement)) return;

  const makeAction = (id: string, labelKey: MessageKey, hintKey: MessageKey, onClick: () => void): HTMLButtonElement => {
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
  };

  body.replaceChildren();

  let suppressRestoreFocus = false;
  const blurPromptIfFocused = (): void => {
    const promptEl = document.getElementById("prompt");
    if (promptEl instanceof HTMLTextAreaElement && document.activeElement === promptEl) {
      promptEl.blur();
    }
  };
  const launchFilePicker = (openPicker: () => void): void => {
    blurPromptIfFocused();
    suppressRestoreFocus = true;
    closeAttachPopover(sheet);
    openPicker();
    window.setTimeout(() => {
      suppressRestoreFocus = false;
    }, 0);
  };

  for (const inputId of ["rag-file", "image-file", "image-camera-file", "audio-file"]) {
    const inputEl = document.getElementById(inputId);
    if (inputEl instanceof HTMLInputElement) {
      inputEl.addEventListener("cancel", () => {
        blurPromptIfFocused();
      });
    }
  }

  const docsBtn = makeAction("attach-action-docs", "attach.docs", "attach.docsHint", () => {
    launchFilePicker(() => {
      const ragFile = document.getElementById("rag-file");
      if (ragFile instanceof HTMLInputElement) ragFile.click();
    });
  });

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
  const srcMode = document.getElementById("rag-search-mode");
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

  const audioBtn = makeAction("attach-action-audio", "attach.audio", "attach.audioHint", () => {
    launchFilePicker(() => {
      const pick = document.getElementById("audio-pick-btn");
      if (pick instanceof HTMLButtonElement) pick.click();
    });
  });

  const recBtn = makeAction("attach-action-record", "attach.record", "attach.recordHint", () => {
    closeAttachPopover(sheet);
    const rec = document.getElementById("audio-rec-btn");
    if (rec instanceof HTMLButtonElement) rec.click();
  });

  const imageBtn = makeAction("attach-action-vision", "attach.vision", "attach.visionHint", () => {
    launchFilePicker(() => {
      const imgFile = document.getElementById("image-file");
      if (imgFile instanceof HTMLInputElement) imgFile.click();
    });
  });

  const cameraBtn = makeAction("attach-action-camera", "attach.camera", "attach.cameraHint", () => {
    launchFilePicker(() => {
      const camFile = document.getElementById("image-camera-file");
      if (camFile instanceof HTMLInputElement) camFile.click();
    });
  });

  body.append(docsBtn, ragModeWrap, audioBtn, recBtn, imageBtn, cameraBtn);

  let syncing = false;
  const syncSheetContents = (): void => {
    if (syncing) return;
    syncing = true;
    try {
      const visionBar = document.getElementById("vision");
      const nextVisionHidden = !visionBar || visionBar.hidden;
      if (imageBtn.hidden !== nextVisionHidden) {
        imageBtn.hidden = nextVisionHidden;
      }
      if (cameraBtn.hidden !== nextVisionHidden) {
        cameraBtn.hidden = nextVisionHidden;
      }
      const rec = document.getElementById("audio-rec-btn");
      const recording = rec?.getAttribute("aria-pressed") === "true";
      const labelEl = recBtn.querySelector(".attach-action-label");
      const nextLabel = recording ? t("attach.stopRecording") : t("attach.record");
      if (labelEl && labelEl.textContent !== nextLabel) {
        labelEl.textContent = nextLabel;
      }
      const nextPressed = recording ? "true" : "false";
      if (recBtn.getAttribute("aria-pressed") !== nextPressed) {
        recBtn.setAttribute("aria-pressed", nextPressed);
      }
      syncAttachmentFlags();
    } finally {
      syncing = false;
    }
  };

  const repositionAttachSheet = (): void => {
    const rect = trigger.getBoundingClientRect();
    const vv = window.visualViewport;
    const viewport: AttachSheetViewport = {
      width: vv ? vv.width : window.innerWidth,
      height: vv ? vv.height : window.innerHeight,
      offsetLeft: vv ? vv.offsetLeft : 0,
      offsetTop: vv ? vv.offsetTop : 0,
    };
    const measuredWidth = sheet.getBoundingClientRect().width;
    const dir = document.documentElement.dir || window.getComputedStyle(document.documentElement).direction || "ltr";
    const pos = computeAttachSheetPosition(
      rect,
      viewport,
      measuredWidth > 0 ? measuredWidth : SHEET_DEFAULT_WIDTH,
      dir,
    );
    sheet.style.left = `${pos.left}px`;
    sheet.style.bottom = `${pos.bottom}px`;
    sheet.style.maxHeight = `${pos.maxHeight}px`;
  };

  const repositionIfOpen = (): void => {
    if (isAttachSheetOpen(sheet)) {
      repositionAttachSheet();
    }
  };

  onLocaleChange(() => { syncSheetContents(); });

  sheet.addEventListener("beforetoggle", (event) => {
    if ("newState" in event && event.newState !== "open") return;
    blurPromptIfFocused();
    syncSheetContents();
    repositionAttachSheet();
  });

  sheet.addEventListener("toggle", (event) => {
    if ("newState" in event && event.newState === "open") {
      suppressRestoreFocus = false;
      trigger.setAttribute("aria-expanded", "true");
      window.requestAnimationFrame(repositionIfOpen);
      docsBtn.focus({ preventScroll: true });
    } else {
      trigger.setAttribute("aria-expanded", "false");
      const restore = shouldRestoreAttachTriggerFocus({
        filePickerLaunched: suppressRestoreFocus,
        activeElementIsPrompt: document.activeElement?.id === "prompt",
      });
      suppressRestoreFocus = false;
      if (restore) {
        trigger.focus({ preventScroll: true });
      }
    }
  });

  if (!supportsPopoverApi(sheet)) {
    sheet.dataset.popoverFallback = "true";
    sheet.dataset.open = "false";
    trigger.setAttribute("aria-expanded", "false");

    const closeFallback = (restoreFocus: boolean): void => {
      if (sheet.dataset.open !== "true") return;
      sheet.dataset.open = "false";
      trigger.setAttribute("aria-expanded", "false");
      if (restoreFocus) trigger.focus({ preventScroll: true });
    };

    const openFallback = (): void => {
      const promptEl = document.getElementById("prompt");
      if (promptEl instanceof HTMLTextAreaElement) promptEl.blur();
      syncSheetContents();
      sheet.dataset.open = "true";
      trigger.setAttribute("aria-expanded", "true");
      repositionAttachSheet();
      window.requestAnimationFrame(repositionIfOpen);
      docsBtn.focus({ preventScroll: true });
    };

    trigger.addEventListener("click", (event) => {
      event.preventDefault();
      if (sheet.dataset.open === "true") {
        closeFallback(true);
      } else {
        openFallback();
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && sheet.dataset.open === "true") {
        event.preventDefault();
        closeFallback(true);
      }
    });

    document.addEventListener("pointerdown", (event) => {
      if (sheet.dataset.open !== "true") return;
      const target = event.target;
      if (target instanceof HTMLElement && !sheet.contains(target) && !trigger.contains(target)) {
        closeFallback(false);
      }
    });
  }

  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", repositionIfOpen, { passive: true });
    window.visualViewport.addEventListener("scroll", repositionIfOpen, { passive: true });
  }
  window.addEventListener("resize", repositionIfOpen, { passive: true });

  const observer = new MutationObserver(() => {
    syncSheetContents();
  });
  for (const id of ["rag-bar", "audio-attach-bar", "vision"]) {
    const target = document.getElementById(id);
    if (target) {
      observer.observe(target, {
        attributes: true,
        attributeFilter: ["hidden", "aria-pressed"],
        childList: true,
        subtree: true,
      });
    }
  }
  syncSheetContents();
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
 * false `keyboard-open` classification on idle landscape mobile screens (e.g. 667x375 / 568x320).
 */
export function computeViewportKeyboardState(metrics: ViewportMetrics): ViewportKeyboardState {
  const scale = metrics.visualScale ?? 1;
  const isPinchZoomed = scale > PINCH_ZOOM_THRESHOLD;
  const vw = isPinchZoomed
    ? metrics.innerWidth
    : (metrics.visualWidth ?? metrics.innerWidth);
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

export function mountViewportKeyboardUI(): void {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const promptEl = document.getElementById("prompt");
  const chatEl = document.getElementById("chat");
  let wasKeyboardOpen = false;
  let lastAppliedHeight = -1;

  const syncViewport = (): void => {
    const vv = window.visualViewport;
    const state = computeViewportKeyboardState({
      innerWidth: window.innerWidth,
      innerHeight: window.innerHeight,
      visualWidth: vv ? vv.width : undefined,
      visualHeight: vv ? vv.height : undefined,
      visualScale: vv ? vv.scale : undefined,
      promptFocused: promptEl !== null && document.activeElement === promptEl,
    });
    if (state.appHeightPx > 0 && state.appHeightPx !== lastAppliedHeight) {
      document.documentElement.style.setProperty("--app-height", `${state.appHeightPx}px`);
      lastAppliedHeight = state.appHeightPx;
    }
    document.body.classList.toggle("keyboard-open", state.keyboardOpen);
    document.body.classList.toggle("landscape-compact", state.landscapeCompact);

    if (state.keyboardOpen) {
      if (window.scrollY !== 0) {
        window.scrollTo(0, 0);
      }
      if (!wasKeyboardOpen && chatEl) {
        chatEl.scrollTop = chatEl.scrollHeight;
      }
    }
    wasKeyboardOpen = state.keyboardOpen;
  };

  // T998: Coalesce rapid visualViewport/resize bursts via rAF and preserve #chat scroll ratio across rotation
  let pendingRaf = 0;
  let pendingOrientTimer = 0;
  let savedScrollRatio: number | null = null;

  const scheduleViewportSync = (preserveScroll: boolean): void => {
    if (preserveScroll && chatEl && savedScrollRatio === null) {
      savedScrollRatio = computeScrollAnchorRatio({
        scrollTop: chatEl.scrollTop,
        scrollHeight: chatEl.scrollHeight,
        clientHeight: chatEl.clientHeight,
      });
    }
    if (pendingRaf !== 0) return;
    pendingRaf = window.requestAnimationFrame(() => {
      pendingRaf = 0;
      const ratioToRestore = savedScrollRatio;
      savedScrollRatio = null;
      syncViewport();
      if (ratioToRestore !== null && chatEl && !wasKeyboardOpen) {
        chatEl.scrollTop = restoreScrollTopFromRatio(ratioToRestore, chatEl.scrollHeight, chatEl.clientHeight);
      }
    });
  };

  const onOrientationChange = (): void => {
    scheduleViewportSync(true);
    if (pendingOrientTimer !== 0) window.clearTimeout(pendingOrientTimer);
    pendingOrientTimer = window.setTimeout(() => {
      pendingOrientTimer = 0;
      scheduleViewportSync(true);
    }, 100);
  };

  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", () => scheduleViewportSync(true), { passive: true });
    window.visualViewport.addEventListener("scroll", () => scheduleViewportSync(false), { passive: true });
  }
  window.addEventListener("resize", () => scheduleViewportSync(true), { passive: true });
  window.addEventListener("orientationchange", onOrientationChange, { passive: true });
  if (promptEl) {
    promptEl.addEventListener("focus", () => scheduleViewportSync(false));
    promptEl.addEventListener("blur", () => {
      window.setTimeout(() => scheduleViewportSync(false), 80);
    });
  }
  syncViewport();

  // T986: Lock background #chat scroll and enable swipe-down dismiss on #settings sheet
  const settingsSheet = document.getElementById("settings");
  if (settingsSheet) {
    settingsSheet.addEventListener("toggle", (event) => {
      const opened = "newState" in event && event.newState === "open";
      document.body.classList.toggle("drawer-scroll-lock", opened);
    });
    let touchStartX = 0;
    let touchStartY = 0;
    let trackingSwipe = false;
    settingsSheet.addEventListener("touchstart", (event) => {
      if (
        shouldSuppressTouchGesture({
          hasSelection: hasActiveTextSelection(),
          isMultiTouch: event.touches.length !== 1,
        }) ||
        settingsSheet.scrollTop > 0
      ) {
        trackingSwipe = false;
        return;
      }
      const touch = event.touches[0];
      if (!touch) return;
      touchStartX = touch.clientX;
      touchStartY = touch.clientY;
      trackingSwipe = true;
    }, { passive: true });
    settingsSheet.addEventListener("touchend", (event) => {
      if (!trackingSwipe) return;
      trackingSwipe = false;
      if (shouldSuppressTouchGesture({ hasSelection: hasActiveTextSelection() })) return;
      const touch = event.changedTouches[0];
      if (!touch) return;
      if (shouldSwipeDismiss(touch.clientX - touchStartX, touch.clientY - touchStartY, "down")) {
        if (typeof settingsSheet.hidePopover === "function") {
          try {
            if (settingsSheet.matches(":popover-open")) settingsSheet.hidePopover();
          } catch (error) {
            console.warn(`settings swipe-dismiss skipped (${told(error)}): popover already closed`);
          }
        }
      }
    }, { passive: true });
  }
}

export interface PromptKeyEventLike {
  readonly key: string;
  readonly ctrlKey: boolean;
  readonly metaKey: boolean;
  readonly isComposing?: boolean;
  readonly keyCode?: number;
}

/**
 * T984: Guard against accidental submit during Japanese/CJK IME composition
 * on iOS Safari, Android Chrome, and WebKit (`isComposing`, `keyCode === 229`,
 * `key === "Process"`, or active `compositionstart`..`compositionend` window).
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
 * T986: Determine whether a touch gesture is a clear swipe-to-dismiss gesture
 * (`"right"` for `#history-drawer`, `"down"` for `#settings` at `scrollTop === 0`).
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

/**
 * T989: Decide whether an Escape keypress or outside pointerdown should close `#load`.
 */
export function shouldCloseLoadStatsOnEvent(ctx: LoadStatsCloseContext): boolean {
  if (!ctx.isOpen) return false;
  if (ctx.key !== undefined) return ctx.key === "Escape";
  return ctx.targetInsideLoad === false;
}

/**
 * T989: Sync accessible `aria-expanded`/`aria-controls` on `#status-text` and close `#load`
 * on outside tap or Escape so mobile users can inspect `#load-stats` cleanly.
 */
export function mountLoadStatsPopover(): void {
  if (typeof document === "undefined") return;
  const load = document.getElementById("load");
  const summary = document.getElementById("status-text");
  const stats = document.getElementById("load-stats");
  if (!(load instanceof HTMLDetailsElement) || !summary || !stats) return;

  summary.setAttribute("aria-controls", "load-stats");
  const syncAria = (): void => {
    summary.setAttribute("aria-expanded", load.open ? "true" : "false");
  };
  syncAria();
  load.addEventListener("toggle", syncAria);

  document.addEventListener("pointerdown", (event) => {
    const target = event.target;
    const inside = target instanceof HTMLElement && load.contains(target);
    if (shouldCloseLoadStatsOnEvent({ isOpen: load.open, targetInsideLoad: inside })) {
      load.open = false;
    }
  });

  document.addEventListener("keydown", (event) => {
    if (shouldCloseLoadStatsOnEvent({ isOpen: load.open, key: event.key })) {
      event.preventDefault();
      load.open = false;
      summary.focus({ preventScroll: true });
    }
  });
}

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
  const chatEl = document.getElementById("chat");
  const btn = document.getElementById("scroll-to-bottom");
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
  const chatEl = document.getElementById("chat");
  const footer = document.querySelector("footer");
  if (!chatEl || !footer) return;

  const existing = document.getElementById("scroll-to-bottom");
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
  syncScrollToBottomButton();
}

export const STOP_TAP_GUARD_MS = 350;

/**
 * T994: Ignore accidental double-tap on `#run` immediately after submitting a prompt so mobile
 * users do not unintentionally cancel generation right as the button transitions to Stop.
 */
export function shouldIgnoreRapidStopTap(
  nowMs: number,
  runStartedAtMs: number,
  guardMs: number = STOP_TAP_GUARD_MS,
): boolean {
  if (runStartedAtMs <= 0) return false;
  const elapsed = nowMs - runStartedAtMs;
  return elapsed >= 0 && elapsed < guardMs;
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

/**
 * T1000: Return true when the user currently has a non-empty text selection,
 * so custom touch gestures and auto-scroll do not interrupt long-press copy.
 */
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

/**
 * T1000: Decide whether a custom touch/swipe handler should yield to native
 * text selection, pinch-zoom, or text input editing.
 */
export function shouldSuppressTouchGesture(input: TouchGestureGuardInput): boolean {
  return input.hasSelection || Boolean(input.isMultiTouch) || Boolean(input.targetEditable);
}

export const THEME_COLOR_LIGHT = "#ffffff";
export const THEME_COLOR_DARK = "#0f0f11";

/**
 * T1001: Resolve the `<meta name="theme-color">` hex value from an explicit
 * `data-theme` override ("light" | "dark") or the OS `prefers-color-scheme`.
 */
export function resolveThemeColor(
  explicitTheme: string | null | undefined,
  prefersDark: boolean,
): string {
  if (explicitTheme === "light") return THEME_COLOR_LIGHT;
  if (explicitTheme === "dark") return THEME_COLOR_DARK;
  return prefersDark ? THEME_COLOR_DARK : THEME_COLOR_LIGHT;
}

/**
 * T1001: Synchronize `<meta name="theme-color">` elements with the active theme
 * so iOS Safari and Android Chrome chrome bars match light/dark mode.
 */
export function syncThemeColorMeta(
  doc: Document | undefined = typeof document !== "undefined" ? document : undefined,
  prefersDark?: boolean,
): string {
  const isDark =
    typeof prefersDark === "boolean"
      ? prefersDark
      : typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-color-scheme: dark)").matches
        : false;
  const explicit = doc?.documentElement.getAttribute("data-theme");
  const color = resolveThemeColor(explicit, isDark);
  if (!doc) return color;

  const existing = doc.querySelectorAll('meta[name="theme-color"]');
  if (explicit === "light" || explicit === "dark") {
    let primary = doc.querySelector('meta[name="theme-color"]:not([media])');
    if (!primary) {
      primary = doc.createElement("meta");
      primary.setAttribute("name", "theme-color");
      doc.head.appendChild(primary);
    }
    primary.setAttribute("content", color);
    for (const tag of existing) {
      if (tag !== primary) tag.setAttribute("content", color);
    }
  } else {
    for (const tag of existing) {
      const media = tag.getAttribute("media") ?? "";
      if (media.includes("dark")) tag.setAttribute("content", THEME_COLOR_DARK);
      else if (media.includes("light")) tag.setAttribute("content", THEME_COLOR_LIGHT);
      else tag.setAttribute("content", color);
    }
  }
  return color;
}

/**
 * T1001: Keep `<meta name="theme-color">` in sync with `prefers-color-scheme`
 * changes and manual `data-theme` toggles on `<html>`.
 */
export function mountThemeColorSync(): void {
  if (typeof document === "undefined" || typeof window === "undefined") return;
  syncThemeColorMeta(document);
  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onSchemeChange = () => {
      syncThemeColorMeta(document, mq.matches);
    };
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onSchemeChange);
    }
  }
  const observer = new MutationObserver(() => {
    syncThemeColorMeta(document);
  });
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
}

/** T1004: Minimum hidden duration (ms) before probing foreground WebGPU/Worker liveness. */
export const BACKGROUND_EVICTION_MS = 30_000;

export interface ForegroundHealthProbeInput {
  readonly hiddenDurationMs: number;
  readonly modelLoaded: boolean;
  readonly generating: boolean;
  readonly minHiddenMs?: number;
}

/**
 * T1004: Decide whether returning from a background tab warrants checking
 * WebGPU adapter / worker liveness (mobile browsers often evict GPU contexts).
 */
export function shouldProbeForegroundHealth(input: ForegroundHealthProbeInput): boolean {
  const threshold = input.minHiddenMs ?? BACKGROUND_EVICTION_MS;
  if (!input.modelLoaded && !input.generating) return false;
  return input.hiddenDurationMs >= threshold;
}

export interface GpuAdapterProbeLike {
  requestAdapter?: () => Promise<unknown | null>;
}

/**
 * T1004: Probe whether WebGPU can still provide a live adapter after returning
 * from a background tab.
 */
export async function probeWebGpuAdapterHealth(
  gpuObj: GpuAdapterProbeLike | undefined,
): Promise<"ok" | "unavailable" | "lost"> {
  if (!gpuObj || typeof gpuObj.requestAdapter !== "function") return "unavailable";
  try {
    const adapter = await gpuObj.requestAdapter();
    return adapter ? "ok" : "lost";
  } catch (error) {
    console.warn(`mobile-ui: WebGPU adapter health probe failed (${error instanceof Error ? error.message : String(error)}): reporting lost`);
    return "lost";
  }
}

export interface VisibilityRecoveryHooks {
  readonly isModelLoaded: () => boolean;
  readonly isGenerating: () => boolean;
  readonly onRecoverNeeded: (reason: "webgpu-lost") => void;
  readonly minHiddenMs?: number;
}

/**
 * T1004: Listen to `visibilitychange` and trigger recovery UI if mobile
 * background suspension evicted the WebGPU adapter.
 */
export function mountVisibilityRecoveryUI(hooks: VisibilityRecoveryHooks): () => void {
  if (typeof document === "undefined") return () => {};
  let hiddenAt: number | null = document.hidden ? Date.now() : null;
  let probing = false;

  const onVisibilityChange = (): void => {
    if (document.hidden) {
      hiddenAt = Date.now();
      return;
    }
    const elapsed = hiddenAt === null ? 0 : Date.now() - hiddenAt;
    hiddenAt = null;
    if (
      probing ||
      !shouldProbeForegroundHealth({
        hiddenDurationMs: elapsed,
        modelLoaded: hooks.isModelLoaded(),
        generating: hooks.isGenerating(),
        minHiddenMs: hooks.minHiddenMs,
      })
    ) {
      return;
    }
    const rawGpu =
      typeof navigator !== "undefined" && "gpu" in navigator
        ? Reflect.get(navigator, "gpu")
        : undefined;
    const reqAdapter =
      rawGpu && typeof rawGpu === "object" ? Reflect.get(rawGpu, "requestAdapter") : undefined;
    const gpuObj: GpuAdapterProbeLike | undefined =
      rawGpu && typeof rawGpu === "object" && typeof reqAdapter === "function"
        ? {
            requestAdapter: () => Promise.resolve(Reflect.apply(reqAdapter, rawGpu, [])),
          }
        : undefined;
    probing = true;
    void probeWebGpuAdapterHealth(gpuObj)
      .then((status) => {
        if (status === "lost") {
          hooks.onRecoverNeeded("webgpu-lost");
        }
      })
      .finally(() => {
        probing = false;
      });
  };

  document.addEventListener("visibilitychange", onVisibilityChange);
  return () => {
    document.removeEventListener("visibilitychange", onVisibilityChange);
  };
}
