import { told } from "../runtime/failure.ts";
// src/page/mobile-ui.ts (T978.2, T978.3):
// Unified "+" attachment popover/bottom-sheet for RAG docs, audio, and vision media,
// active-attachment state tracking, and mobile viewport/keyboard ergonomics.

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

  const makeAction = (id: string, label: string, hint: string, onClick: () => void): HTMLButtonElement => {
    const btn = document.createElement("button");
    btn.id = id;
    btn.type = "button";
    btn.className = "attach-action-btn";
    const titleSpan = document.createElement("span");
    titleSpan.className = "attach-action-label";
    titleSpan.textContent = label;
    const hintSpan = document.createElement("span");
    hintSpan.className = "attach-action-hint";
    hintSpan.textContent = hint;
    btn.append(titleSpan, hintSpan);
    btn.addEventListener("click", onClick);
    return btn;
  };

  body.replaceChildren();

  const docsBtn = makeAction("attach-action-docs", "Attach documents", ".md / .txt / code (RAG)", () => {
    closeAttachPopover(sheet);
    const ragFile = document.getElementById("rag-file");
    if (ragFile instanceof HTMLInputElement) ragFile.click();
  });

  const ragModeWrap = document.createElement("label");
  ragModeWrap.className = "attach-mode-row";
  ragModeWrap.textContent = "Document search mode";
  const ragModeMirror = document.createElement("select");
  ragModeMirror.id = "attach-rag-mode";
  ragModeMirror.setAttribute("aria-label", "Document search mode");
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

  const audioBtn = makeAction("attach-action-audio", "Attach audio file", ".wav / .mp3 / .webm (max 30s)", () => {
    closeAttachPopover(sheet);
    const pick = document.getElementById("audio-pick-btn");
    if (pick instanceof HTMLButtonElement) pick.click();
  });

  const recBtn = makeAction("attach-action-record", "Record audio", "Microphone clip (max 30s)", () => {
    closeAttachPopover(sheet);
    const rec = document.getElementById("audio-rec-btn");
    if (rec instanceof HTMLButtonElement) rec.click();
  });

  const imageBtn = makeAction("attach-action-vision", "Attach image / video", "Multimodal input", () => {
    closeAttachPopover(sheet);
    const imgFile = document.getElementById("image-file");
    if (imgFile instanceof HTMLInputElement) imgFile.click();
  });

  body.append(docsBtn, ragModeWrap, audioBtn, recBtn, imageBtn);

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
      const rec = document.getElementById("audio-rec-btn");
      const recording = rec?.getAttribute("aria-pressed") === "true";
      const labelEl = recBtn.querySelector(".attach-action-label");
      const nextLabel = recording ? "Stop recording" : "Record audio";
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

  sheet.addEventListener("beforetoggle", (event) => {
    if ("newState" in event && event.newState !== "open") return;
    const promptEl = document.getElementById("prompt");
    if (promptEl instanceof HTMLTextAreaElement) promptEl.blur();
    syncSheetContents();
    const rect = trigger.getBoundingClientRect();
    sheet.style.left = `${rect.left}px`;
    sheet.style.bottom = `${window.innerHeight - rect.top + 10}px`;
    sheet.style.maxHeight = `${Math.max(180, rect.top - 26)}px`;
  });

  sheet.addEventListener("toggle", (event) => {
    if ("newState" in event && event.newState === "open") {
      docsBtn.focus({ preventScroll: true });
    } else {
      trigger.focus({ preventScroll: true });
    }
  });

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

export function mountViewportKeyboardUI(): void {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const promptEl = document.getElementById("prompt");
  const chatEl = document.getElementById("chat");
  let wasKeyboardOpen = false;

  const syncViewport = (): void => {
    const vv = window.visualViewport;
    const vh = vv ? vv.height : window.innerHeight;
    const vw = vv ? vv.width : window.innerWidth;
    if (vh > 0) {
      document.documentElement.style.setProperty("--app-height", `${Math.round(vh)}px`);
    }
    const narrow = vw <= MOBILE_MAX_WIDTH;
    const promptFocused = promptEl !== null && document.activeElement === promptEl;
    const shortViewport = vh > 0 && vh < KEYBOARD_COMPACT_MAX_HEIGHT;
    const keyboardOpen = narrow && (shortViewport || promptFocused);
    document.body.classList.toggle("keyboard-open", keyboardOpen);

    if (keyboardOpen) {
      if (window.scrollY !== 0) {
        window.scrollTo(0, 0);
      }
      if (!wasKeyboardOpen && chatEl) {
        chatEl.scrollTop = chatEl.scrollHeight;
      }
    }
    wasKeyboardOpen = keyboardOpen;
  };

  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", syncViewport, { passive: true });
    window.visualViewport.addEventListener("scroll", syncViewport, { passive: true });
  }
  window.addEventListener("resize", syncViewport, { passive: true });
  if (promptEl) {
    promptEl.addEventListener("focus", syncViewport);
    promptEl.addEventListener("blur", () => {
      window.setTimeout(syncViewport, 80);
    });
  }
  syncViewport();
}
