// src/page/image.ts (T284, T887.3.1, T922, T1231): multimodal attachment bar UI preview,
// clipboard paste, drag-and-drop, queue management, and public facade.
import { $, $el } from "./dom.ts";
import { onLocaleChange, t } from "./i18n.ts";
import type { Model } from "./model.ts";
import type { ImageInput, VideoInput } from "../runtime/contracts/messages.ts";
import {
  MAX_IMAGE_SIDE,
  MAX_DECODE_PIXELS,
  isHeicFile,
  MAX_IMAGE_FILE_BYTES,
  MAX_VIDEO_FILE_BYTES,
  isVideoFile,
  isSupportedImageFile,
  validateAttachmentFile,
  estimateImagePatchBudget,
  parseJpegExifOrientation,
  computeExifResizeDimensions,
  decodeImage,
  type PatchBudget,
  type AttachmentValidation,
} from "./image-decode.ts";
import {
  DEFAULT_MAX_VIDEO_FRAMES,
  computeVideoSampleTimestamps,
  formatVideoDecodeError,
  checkVideoCodecSupport,
  decodeVideoFrames,
} from "./image-video.ts";

export {
  MAX_IMAGE_SIDE,
  MAX_DECODE_PIXELS,
  isHeicFile,
  MAX_IMAGE_FILE_BYTES,
  MAX_VIDEO_FILE_BYTES,
  DEFAULT_MAX_VIDEO_FRAMES,
  isVideoFile,
  isSupportedImageFile,
  validateAttachmentFile,
  estimateImagePatchBudget,
  parseJpegExifOrientation,
  computeExifResizeDimensions,
  decodeImage,
  computeVideoSampleTimestamps,
  formatVideoDecodeError,
  checkVideoCodecSupport,
  decodeVideoFrames,
  type PatchBudget,
  type AttachmentValidation,
};

export const MAX_ATTACHMENTS = 4;

const bar = $("vision");
const input = $el("image-file", HTMLInputElement);
const label = $("image-name");
const clear = $el("image-clear", HTMLButtonElement);

function getOptionalEl(id: string): HTMLElement | null {
  if (typeof document === "undefined" || typeof document.getElementById !== "function") return null;
  const el = document.getElementById(id);
  return el instanceof HTMLElement ? el : null;
}

let pendingFiles: File[] = [];
let lastError = "";
const previewUrls = new Map<File, string>();
const fileDimensions = new Map<File, { width: number; height: number }>();

export function formatAttachmentLabel(file: File, index: number): string {
  const trimmed = file.name.trim();
  if (trimmed.length > 0) return trimmed;
  return isVideoFile(file) ? `video-${index + 1}` : `image-${index + 1}`;
}

export function getActivePreviewUrlCount(): number {
  return previewUrls.size;
}

function revokePreviewUrl(file: File): void {
  const url = previewUrls.get(file);
  if (url) {
    if (typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(url);
    }
    previewUrls.delete(file);
  }
  fileDimensions.delete(file);
}

export function revokeAllPreviewUrls(): void {
  for (const file of Array.from(previewUrls.keys())) {
    revokePreviewUrl(file);
  }
  fileDimensions.clear();
}

function setError(message: string): void {
  lastError = message;
  const errEl = getOptionalEl("image-error");
  if (errEl) {
    errEl.textContent = message;
    errEl.hidden = !message;
  }
}

function renderBudget(): void {
  const budgetEl = getOptionalEl("image-budget");
  if (!budgetEl) return;
  if (pendingFiles.length === 0) {
    budgetEl.textContent = "";
    budgetEl.hidden = true;
    return;
  }
  let totalTokens = 0;
  let totalMb = 0;
  let knownCount = 0;
  for (const file of pendingFiles) {
    if (isVideoFile(file)) {
      const b = estimateImagePatchBudget(MAX_IMAGE_SIDE, MAX_IMAGE_SIDE);
      totalTokens += b.tokens * DEFAULT_MAX_VIDEO_FRAMES;
      totalMb += b.estimatedMemoryMb;
      knownCount += 1;
    } else {
      const dims = fileDimensions.get(file);
      const b = dims
        ? estimateImagePatchBudget(dims.width, dims.height)
        : estimateImagePatchBudget(MAX_IMAGE_SIDE, MAX_IMAGE_SIDE);
      totalTokens += b.tokens;
      totalMb += b.estimatedMemoryMb;
      knownCount += 1;
    }
  }
  if (knownCount > 0) {
    budgetEl.textContent = t("image.budget", { tokens: totalTokens, mb: totalMb.toFixed(1) });
    budgetEl.hidden = false;
  }
}

function renderPreviews(): void {
  const activeSet = new Set(pendingFiles);
  for (const tracked of Array.from(previewUrls.keys())) {
    if (!activeSet.has(tracked)) {
      revokePreviewUrl(tracked);
    }
  }
  const listEl = getOptionalEl("image-previews");
  if (!listEl || typeof document.createElement !== "function") return;
  listEl.innerHTML = "";
  listEl.hidden = pendingFiles.length === 0;

  pendingFiles.forEach((file, idx) => {
    const displayName = formatAttachmentLabel(file, idx);
    const card = document.createElement("div");
    card.className = "image-thumb-card";

    if (!isVideoFile(file)) {
      let url = previewUrls.get(file);
      if (!url && typeof URL.createObjectURL === "function") {
        url = URL.createObjectURL(file);
        previewUrls.set(file, url);
      }
      if (url) {
        const img = document.createElement("img");
        img.src = url;
        img.alt = displayName;
        img.className = "image-thumb";
        img.onload = () => {
          if (img.naturalWidth > 0 && img.naturalHeight > 0) {
            fileDimensions.set(file, { width: img.naturalWidth, height: img.naturalHeight });
            renderBudget();
          }
        };
        card.appendChild(img);
      }
    }

    const nameSpan = document.createElement("span");
    nameSpan.className = "image-thumb-name";
    nameSpan.textContent = displayName;
    nameSpan.title = displayName;
    card.appendChild(nameSpan);

    const actions = document.createElement("div");
    actions.className = "image-thumb-actions";

    if (idx > 0) {
      const leftBtn = document.createElement("button");
      leftBtn.type = "button";
      leftBtn.textContent = "←";
      leftBtn.ariaLabel = t("image.moveEarlier", { name: displayName });
      leftBtn.onclick = () => moveAttachment(idx, idx - 1);
      actions.appendChild(leftBtn);
    }
    if (idx < pendingFiles.length - 1) {
      const rightBtn = document.createElement("button");
      rightBtn.type = "button";
      rightBtn.textContent = "→";
      rightBtn.ariaLabel = t("image.moveLater", { name: displayName });
      rightBtn.onclick = () => moveAttachment(idx, idx + 1);
      actions.appendChild(rightBtn);
    }
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.textContent = "×";
    delBtn.ariaLabel = t("image.remove", { name: displayName });
    delBtn.onclick = () => removeAttachmentAt(idx);
    actions.appendChild(delBtn);

    card.appendChild(actions);
    listEl.appendChild(card);
  });
}

function renderAttachment(): void {
  if (pendingFiles.length === 0) {
    label.textContent = "";
  } else if (pendingFiles.length === 1) {
    const first = pendingFiles[0];
    label.textContent = first ? formatAttachmentLabel(first, 0) : "";
  } else {
    label.textContent = t("image.fileCount", {
      count: pendingFiles.length,
      names: pendingFiles.map((f, idx) => formatAttachmentLabel(f, idx)).join(", "),
    });
  }
  clear.hidden = pendingFiles.length === 0;
  renderBudget();
  renderPreviews();
}

export function getPendingAttachments(): readonly File[] {
  return pendingFiles.slice();
}

export function getLastAttachmentError(): string {
  return lastError;
}

export function addAttachmentFiles(files: readonly File[]): { added: number; errors: string[] } {
  const errors: string[] = [];
  let added = 0;

  for (const file of files) {
    const check = validateAttachmentFile(file);
    if (!check.ok) {
      errors.push(check.error);
      continue;
    }
    if (pendingFiles.length >= MAX_ATTACHMENTS) {
      errors.push(t("image.maxAttachments", { max: MAX_ATTACHMENTS }));
      break;
    }
    pendingFiles.push(file);
    added += 1;
  }

  setError(errors.join(" / "));
  renderAttachment();
  return { added, errors };
}

function restoreAttachmentFocus(hadFocusInside: boolean): void {
  if (!hadFocusInside || typeof document === "undefined") return;
  const listEl = getOptionalEl("image-previews");
  const nextBtn = listEl && typeof listEl.querySelector === "function" ? listEl.querySelector("button") : null;
  if (nextBtn instanceof HTMLElement && typeof nextBtn.focus === "function") {
    nextBtn.focus();
  } else if (typeof input.focus === "function") {
    input.focus();
  }
}

export function removeAttachmentAt(index: number): void {
  if (index < 0 || index >= pendingFiles.length) return;
  const listEl = getOptionalEl("image-previews");
  const active = typeof document !== "undefined" ? document.activeElement : null;
  const hadFocus = Boolean(
    listEl && active instanceof HTMLElement && typeof listEl.contains === "function" && listEl.contains(active),
  );
  const [removed] = pendingFiles.splice(index, 1);
  if (removed) revokePreviewUrl(removed);
  if (pendingFiles.length === 0) {
    input.value = "";
    const camEl = getOptionalEl("image-camera-file");
    if (camEl instanceof HTMLInputElement) camEl.value = "";
  }
  renderAttachment();
  restoreAttachmentFocus(hadFocus);
}

export function moveAttachment(fromIndex: number, toIndex: number): void {
  if (
    fromIndex < 0 ||
    fromIndex >= pendingFiles.length ||
    toIndex < 0 ||
    toIndex >= pendingFiles.length ||
    fromIndex === toIndex
  ) {
    return;
  }
  const [item] = pendingFiles.splice(fromIndex, 1);
  if (item) {
    pendingFiles.splice(toIndex, 0, item);
  }
  renderAttachment();
}

export function clearImage(): void {
  const active = typeof document !== "undefined" ? document.activeElement : null;
  const hadFocus = active === clear;
  revokeAllPreviewUrls();
  pendingFiles = [];
  input.value = "";
  const camEl = getOptionalEl("image-camera-file");
  if (camEl instanceof HTMLInputElement) camEl.value = "";
  setError("");
  renderAttachment();
  restoreAttachmentFocus(hadFocus);
}

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("pagehide", () => {
    revokeAllPreviewUrls();
  });
}

onLocaleChange(() => {
  renderAttachment();
});

input.onchange = () => {
  const list = input.files ? Array.from(input.files) : [];
  if (list.length > 0) {
    addAttachmentFiles(list);
  }
};
const cameraInput = getOptionalEl("image-camera-file");
if (cameraInput instanceof HTMLInputElement) {
  cameraInput.onchange = () => {
    const list = cameraInput.files ? Array.from(cameraInput.files) : [];
    if (list.length > 0) {
      addAttachmentFiles(list);
    }
  };
}
clear.onclick = clearImage;

// T922.1.1: Clipboard paste (Ctrl+V / Cmd+V) image attachment when multimodal bar is visible
if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
  document.addEventListener("paste", (ev) => {
    if (bar.hidden) return;
    if (!(ev instanceof ClipboardEvent) || !ev.clipboardData) return;
    const files: File[] = [];
    for (const item of Array.from(ev.clipboardData.items ?? [])) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) files.push(file);
      }
    }
    if (files.length === 0 && ev.clipboardData.files) {
      for (const file of Array.from(ev.clipboardData.files)) {
        if (file.type.startsWith("image/")) files.push(file);
      }
    }
    if (files.length > 0) {
      ev.preventDefault();
      addAttachmentFiles(files);
    }
  });
}

// T922.1.2: Drag & drop image attachment on composer / prompt area
const dropTarget = getOptionalEl("composer") ?? getOptionalEl("prompt");
if (dropTarget && typeof dropTarget.addEventListener === "function") {
  dropTarget.addEventListener("dragover", (ev) => {
    if (bar.hidden) return;
    ev.preventDefault();
    dropTarget.classList.add("drop-active");
  });
  dropTarget.addEventListener("dragleave", () => {
    dropTarget.classList.remove("drop-active");
  });
  dropTarget.addEventListener("drop", (ev) => {
    dropTarget.classList.remove("drop-active");
    if (bar.hidden) return;
    if (!(ev instanceof DragEvent) || !ev.dataTransfer) return;
    const files = Array.from(ev.dataTransfer.files);
    if (files.length > 0) {
      ev.preventDefault();
      addAttachmentFiles(files);
    }
  });
}

/** Show the image/video attachment bar only for models that declare an mmproj vision tower. */
export function showVision(current: Model) {
  const hasVision = Boolean("hf" in current && current.hf && "mmproj" in current.hf && current.hf.mmproj);
  bar.hidden = !hasVision;
  if (!hasVision) clearImage();
}

/** Decode and consume the currently attached image for the active multimodal model, or undefined if none. */
export async function imageAsked(current: Model): Promise<ImageInput | undefined> {
  const media = await mediaAsked(current);
  return media.image;
}

/** T887.3.1 / T922: Decode and consume attached image(s) or video for the active multimodal model. */
export async function mediaAsked(current: Model): Promise<{ image?: ImageInput; video?: VideoInput }> {
  const mmproj = "hf" in current && current.hf && "mmproj" in current.hf ? current.hf.mmproj : undefined;
  const first = pendingFiles[0];
  if (!first || !mmproj) return {};
  const queued = pendingFiles.slice();
  clearImage();
  if (isVideoFile(first)) {
    const { frames, width, height } = await decodeVideoFrames(first, DEFAULT_MAX_VIDEO_FRAMES);
    return { video: { frames, width, height, mmproj, maxFrames: DEFAULT_MAX_VIDEO_FRAMES } };
  }
  if (queued.length === 1) {
    const { rgba, width, height } = await decodeImage(first);
    return { image: { rgba, width, height, mmproj } };
  }
  // Multiple images: encode as a multi-frame sequence (same spatial target) so all images reach the vision tower
  const decoded = await Promise.all(queued.filter((f) => !isVideoFile(f)).map((f) => decodeImage(f)));
  const primary = decoded[0];
  if (!primary) return {};
  if (decoded.length === 1) {
    return { image: { rgba: primary.rgba, width: primary.width, height: primary.height, mmproj } };
  }
  return {
    video: {
      frames: decoded.map((d) => d.rgba),
      width: primary.width,
      height: primary.height,
      mmproj,
      maxFrames: decoded.length,
    },
  };
}
