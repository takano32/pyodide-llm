// src/page/mobile-ui.ts (T978.2, T978.3, T981, T3163.2.1):
// Unified "+" attachment popover/bottom-sheet, active-attachment state tracking,
// and mobile viewport/keyboard/load-stats popover orchestration.
import { onLocaleChange, t } from "./i18n.ts";
import { told } from "../runtime/failure.ts";
import { getDomElement, getDynamicElement } from "./dom-registry.ts";
import {
  buildAttachActionButton,
  buildRagModeMirrorRow,
  computeAttachSheetPosition,
  computeViewportKeyboardState,
  hasActiveTextSelection,
  SHEET_DEFAULT_WIDTH,
  shouldCloseLoadStatsOnEvent,
  shouldRestoreAttachTriggerFocus,
  shouldSuppressTouchGesture,
  shouldSwipeDismiss,
  type AttachSheetViewport,
} from "./mobile-ui-geometry.ts";
import { computeScrollAnchorRatio, restoreScrollTopFromRatio } from "./mobile-ui-scroll.ts";
import { mountThemeColorSync } from "./mobile-ui-lifecycle.ts";

export { SHEET_EDGE_MARGIN, SHEET_DEFAULT_WIDTH, computeAttachSheetPosition, shouldRestoreAttachTriggerFocus, buildAttachActionButton, buildRagModeMirrorRow, computeViewportKeyboardState, shouldSubmitOnPromptKeydown, shouldSwipeDismiss, computePromptHeight, postSubmitKeyboardAction, resetPromptAfterSubmit, shouldCloseLoadStatsOnEvent, STOP_TAP_GUARD_MS, shouldIgnoreRapidStopTap, hasActiveTextSelection, shouldSuppressTouchGesture, type AttachSheetRect, type AttachSheetViewport, type AttachSheetPosition, type AttachFocusRestoreContext, type ViewportMetrics, type ViewportKeyboardState, type PromptKeyEventLike, type LoadStatsCloseContext, type TouchGestureGuardInput } from "./mobile-ui-geometry.ts";
export { AUTO_SCROLL_BOTTOM_THRESHOLD_PX, SCROLL_TO_BOTTOM_SHOW_THRESHOLD_PX, isNearChatBottom, chatScrollJumpMode, shouldShowScrollToBottomButton, syncScrollToBottomButton, mountChatScrollFollowUI, computeScrollAnchorRatio, restoreScrollTopFromRatio, type ChatScrollState, type ChatScrollJumpMode } from "./mobile-ui-scroll.ts";
export { THEME_COLOR_LIGHT, THEME_COLOR_DARK, resolveThemeColor, syncThemeColorMeta, mountThemeColorSync, BACKGROUND_EVICTION_MS, shouldProbeForegroundHealth, probeWebGpuAdapterHealth, mountVisibilityRecoveryUI, type ForegroundHealthProbeInput, type GpuAdapterProbeLike, type VisibilityRecoveryHooks } from "./mobile-ui-lifecycle.ts";

// Keep explicit value reference for static reachability checks
void mountThemeColorSync;

export function supportsPopoverApi(
  el: { readonly showPopover?: unknown; readonly hidePopover?: unknown },
): boolean {
  return typeof el.showPopover === "function" && typeof el.hidePopover === "function";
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
  const ragBar = getDomElement("rag-bar");
  const ragList = getDomElement("rag-doc-list");
  const ragProg = getDomElement("rag-progress");
  const ragCite = getDomElement("rag-citations");
  const hasRag =
    Boolean(ragList && !ragList.hidden) ||
    Boolean(ragProg && !ragProg.hidden) ||
    Boolean(ragCite && !ragCite.hidden);
  setHasItemsFlag(ragBar, hasRag);

  const audioBar = getDomElement("audio-attach-bar");
  const audioPrev = getDomElement("audio-preview");
  const audioErr = getDomElement("audio-error");
  const audioRec = getDomElement("audio-rec-btn");
  const isRecording = audioRec?.getAttribute("aria-pressed") === "true";
  const hasAudio =
    Boolean(audioPrev && !audioPrev.hidden) ||
    Boolean(audioErr && !audioErr.hidden) ||
    isRecording;
  setHasItemsFlag(audioBar, hasAudio);

  const visionBar = getDomElement("vision");
  const imagePrev = getDomElement("image-previews");
  const imageErr = getDomElement("image-error");
  const imageName = getDomElement("image-name");
  const hasVision =
    Boolean(visionBar && !visionBar.hidden) &&
    (Boolean(imagePrev && !imagePrev.hidden) ||
      Boolean(imageErr && !imageErr.hidden) ||
      Boolean(imageName && imageName.textContent && imageName.textContent.trim().length > 0));
  setHasItemsFlag(visionBar, hasVision);

  const attachBtn = getDomElement("attach-open");
  if (attachBtn) {
    attachBtn.classList.toggle("changed", hasRag || hasAudio || hasVision);
  }
}

function closeAttachPopover(sheet: HTMLElement): void {
  if (sheet.dataset.popoverFallback === "true") {
    sheet.dataset.open = "false";
    const trigger = getDomElement("attach-open");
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

let attachSheetAc: AbortController | null = null;
let viewportUiAc: AbortController | null = null;
let loadStatsAc: AbortController | null = null;

export function mountAttachSheetUI(): void {
  if (typeof document === "undefined") return;
  attachSheetAc?.abort();
  const { signal } = (attachSheetAc = new AbortController());
  const sheet = getDomElement("attach-sheet");
  const body = getDomElement("attach-sheet-body");
  const trigger = getDomElement("attach-open");
  if (!sheet || !body || !(trigger instanceof HTMLButtonElement)) return;

  body.replaceChildren();

  let suppressRestoreFocus = false;
  const blurPromptIfFocused = (): void => {
    const promptEl = getDomElement("prompt");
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
    const inputEl = getDynamicElement(inputId);
    if (inputEl instanceof HTMLInputElement) {
      inputEl.addEventListener("cancel", () => { blurPromptIfFocused(); });
    }
  }

  const docsBtn = buildAttachActionButton("attach-action-docs", "attach.docs", "attach.docsHint", () => {
    launchFilePicker(() => {
      const ragFile = getDomElement("rag-file");
      if (ragFile instanceof HTMLInputElement) ragFile.click();
    });
  });
  const ragModeWrap = buildRagModeMirrorRow();
  const audioBtn = buildAttachActionButton("attach-action-audio", "attach.audio", "attach.audioHint", () => {
    launchFilePicker(() => {
      const pick = getDomElement("audio-pick-btn");
      if (pick instanceof HTMLButtonElement) pick.click();
    });
  });
  const recBtn = buildAttachActionButton("attach-action-record", "attach.record", "attach.recordHint", () => {
    closeAttachPopover(sheet);
    const rec = getDomElement("audio-rec-btn");
    if (rec instanceof HTMLButtonElement) rec.click();
  });
  const imageBtn = buildAttachActionButton("attach-action-vision", "attach.vision", "attach.visionHint", () => {
    launchFilePicker(() => {
      const imgFile = getDomElement("image-file");
      if (imgFile instanceof HTMLInputElement) imgFile.click();
    });
  });
  const cameraBtn = buildAttachActionButton("attach-action-camera", "attach.camera", "attach.cameraHint", () => {
    launchFilePicker(() => {
      const camFile = getDomElement("image-camera-file");
      if (camFile instanceof HTMLInputElement) camFile.click();
    });
  });

  body.append(docsBtn, ragModeWrap, audioBtn, recBtn, imageBtn, cameraBtn);

  let syncing = false;
  const syncSheetContents = (): void => {
    if (syncing) return;
    syncing = true;
    try {
      const visionBar = getDomElement("vision");
      const nextVisionHidden = !visionBar || visionBar.hidden;
      if (imageBtn.hidden !== nextVisionHidden) imageBtn.hidden = nextVisionHidden;
      if (cameraBtn.hidden !== nextVisionHidden) cameraBtn.hidden = nextVisionHidden;
      const rec = getDomElement("audio-rec-btn");
      const recording = rec?.getAttribute("aria-pressed") === "true";
      const labelEl = recBtn.querySelector(".attach-action-label");
      const nextLabel = recording ? t("attach.stopRecording") : t("attach.record");
      if (labelEl && labelEl.textContent !== nextLabel) labelEl.textContent = nextLabel;
      const nextPressed = recording ? "true" : "false";
      if (recBtn.getAttribute("aria-pressed") !== nextPressed) recBtn.setAttribute("aria-pressed", nextPressed);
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
    const pos = computeAttachSheetPosition(rect, viewport, measuredWidth > 0 ? measuredWidth : SHEET_DEFAULT_WIDTH, dir);
    sheet.style.left = `${pos.left}px`;
    sheet.style.bottom = `${pos.bottom}px`;
    sheet.style.maxHeight = `${pos.maxHeight}px`;
  };

  const repositionIfOpen = (): void => {
    if (isAttachSheetOpen(sheet)) repositionAttachSheet();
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
      if (restore) trigger.focus({ preventScroll: true });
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
      const promptEl = getDomElement("prompt");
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
      if (sheet.dataset.open === "true") closeFallback(true);
      else openFallback();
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
  window.addEventListener("resize", repositionIfOpen, { passive: true, signal });

  const observer = new MutationObserver(() => { syncSheetContents(); });
  for (const id of ["rag-bar", "audio-attach-bar", "vision"]) {
    const target = getDynamicElement(id);
    if (target) {
      observer.observe(target, { attributes: true, attributeFilter: ["hidden", "aria-pressed"], childList: true, subtree: true });
    }
  }
  syncSheetContents();
}

export function mountViewportKeyboardUI(): void {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const promptEl = getDomElement("prompt");
  const chatEl = getDomElement("chat");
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
      if (window.scrollY !== 0) window.scrollTo(0, 0);
      if (!wasKeyboardOpen && chatEl) chatEl.scrollTop = chatEl.scrollHeight;
    }
    wasKeyboardOpen = state.keyboardOpen;
  };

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
  viewportUiAc?.abort();
  const vpSignal = (viewportUiAc = new AbortController()).signal;
  window.addEventListener("resize", () => scheduleViewportSync(true), { passive: true, signal: vpSignal });
  window.addEventListener("orientationchange", onOrientationChange, { passive: true, signal: vpSignal });
  if (promptEl) {
    promptEl.addEventListener("focus", () => scheduleViewportSync(false));
    promptEl.addEventListener("blur", () => { window.setTimeout(() => scheduleViewportSync(false), 80); });
  }
  // T3164.2.1: Defer initial viewport measurement to rAF to avoid forced reflow during boot.
  if (typeof window.requestAnimationFrame === "function") {
    scheduleViewportSync(false);
  } else {
    syncViewport();
  }

  const settingsSheet = getDomElement("settings");
  if (settingsSheet) {
    settingsSheet.addEventListener("toggle", (event) => {
      document.body.classList.toggle("drawer-scroll-lock", "newState" in event && event.newState === "open");
    });
    let touchStartX = 0;
    let touchStartY = 0;
    let trackingSwipe = false;
    settingsSheet.addEventListener("touchstart", (event) => {
      if (shouldSuppressTouchGesture({ hasSelection: hasActiveTextSelection(), isMultiTouch: event.touches.length !== 1 }) || settingsSheet.scrollTop > 0) {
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
      if (shouldSwipeDismiss(touch.clientX - touchStartX, touch.clientY - touchStartY, "down") && typeof settingsSheet.hidePopover === "function") {
        try {
          if (settingsSheet.matches(":popover-open")) settingsSheet.hidePopover();
        } catch (error) {
          console.warn(`settings swipe-dismiss skipped (${told(error)}): popover already closed`);
        }
      }
    }, { passive: true });
  }
}

export function mountLoadStatsPopover(): void {
  if (typeof document === "undefined") return;
  const load = getDomElement("load");
  const summary = getDomElement("status-text");
  const stats = getDomElement("load-stats");
  if (!(load instanceof HTMLDetailsElement) || !summary || !stats) return;

  summary.setAttribute("aria-controls", "load-stats");
  const syncAria = (): void => { summary.setAttribute("aria-expanded", load.open ? "true" : "false"); };
  syncAria();
  loadStatsAc?.abort();
  const lsSignal = (loadStatsAc = new AbortController()).signal;
  load.addEventListener("toggle", syncAria, { signal: lsSignal });

  document.addEventListener("pointerdown", (event) => {
    const target = event.target;
    const inside = target instanceof HTMLElement && load.contains(target);
    if (shouldCloseLoadStatsOnEvent({ isOpen: load.open, targetInsideLoad: inside })) load.open = false;
  }, { signal: lsSignal });
  document.addEventListener("keydown", (event) => {
    if (shouldCloseLoadStatsOnEvent({ isOpen: load.open, key: event.key })) {
      event.preventDefault();
      load.open = false;
      summary.focus({ preventScroll: true });
    }
  }, { signal: lsSignal });
}
