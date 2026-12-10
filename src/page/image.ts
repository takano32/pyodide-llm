// src/page/image.ts (T284, T887.3.1, T922): multimodal attachment bar with clipboard paste,
// drag-and-drop, multi-image preview/reorder/delete, patch token budget estimation,
// EXIF orientation resize, and safe file validation.
import { $, $el } from "./dom.ts";
import type { Model } from "./model.ts";
import type { ImageInput, VideoInput } from "../runtime/contracts/messages.ts";

export const MAX_IMAGE_SIDE = 768;
export const DEFAULT_MAX_VIDEO_FRAMES = 8;
export const MAX_ATTACHMENTS = 4;
export const MAX_IMAGE_FILE_BYTES = 20 * 1024 * 1024; // 20 MiB
export const MAX_VIDEO_FILE_BYTES = 100 * 1024 * 1024; // 100 MiB

const SUPPORTED_IMAGE_MIMES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
  "image/gif",
  "image/avif",
]);
const SUPPORTED_IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"];
const SUPPORTED_VIDEO_MIMES = new Set(["video/mp4", "video/webm", "video/quicktime"]);
const SUPPORTED_VIDEO_EXTS = [".mp4", ".webm", ".m4v"];

export interface PatchBudget {
  resizedWidth: number;
  resizedHeight: number;
  gridH: number;
  gridW: number;
  patches: number;
  tokens: number;
  estimatedMemoryMb: number;
}

export type AttachmentValidation =
  | { ok: true; kind: "image" | "video" }
  | { ok: false; error: string };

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

/** Return true if a File (or file-like metadata) is a supported browser video (MP4/WebM). */
export function isVideoFile(file: { type?: string; name?: string }): boolean {
  const mime = (file.type ?? "").toLowerCase();
  if (mime.startsWith("video/")) return true;
  const name = (file.name ?? "").toLowerCase();
  return SUPPORTED_VIDEO_EXTS.some((ext) => name.endsWith(ext));
}

/** Return true if a File (or file-like metadata) is a supported browser image. */
export function isSupportedImageFile(file: { type?: string; name?: string }): boolean {
  const mime = (file.type ?? "").toLowerCase();
  if (SUPPORTED_IMAGE_MIMES.has(mime)) return true;
  const name = (file.name ?? "").toLowerCase();
  return SUPPORTED_IMAGE_EXTS.some((ext) => name.endsWith(ext));
}

/** T922.2.3: Validate attachment MIME/extension and size ceiling before queuing. */
export function validateAttachmentFile(file: {
  name?: string;
  type?: string;
  size?: number;
}): AttachmentValidation {
  const name = file.name ?? "file";
  const size = typeof file.size === "number" ? file.size : 0;
  const mime = (file.type ?? "").toLowerCase();

  if (isVideoFile(file)) {
    const extOk = SUPPORTED_VIDEO_EXTS.some((ext) => name.toLowerCase().endsWith(ext));
    if (mime && !SUPPORTED_VIDEO_MIMES.has(mime) && !extOk) {
      return { ok: false, error: `Unsupported video format: ${name} (${mime})` };
    }
    if (size > MAX_VIDEO_FILE_BYTES) {
      const mb = (size / (1024 * 1024)).toFixed(1);
      return { ok: false, error: `Video too large (${mb} MB > 100 MB limit): ${name}` };
    }
    return { ok: true, kind: "video" };
  }

  if (isSupportedImageFile(file)) {
    if (size > MAX_IMAGE_FILE_BYTES) {
      const mb = (size / (1024 * 1024)).toFixed(1);
      return { ok: false, error: `Image too large (${mb} MB > 20 MB limit): ${name}` };
    }
    return { ok: true, kind: "image" };
  }

  return {
    ok: false,
    error: `Unsupported file format: ${name} (use PNG, JPEG, WebP, GIF, AVIF, MP4, or WebM)`,
  };
}

/** T922.2.1: Estimate vision patch grid, merged tokens, and memory (mirrors engine/mmproj.py). */
export function estimateImagePatchBudget(
  width: number,
  height: number,
  options: { patchSize?: number; mergeSize?: number; maxSize?: number; hiddenDim?: number } = {},
): PatchBudget {
  const patchSize = options.patchSize ?? 16;
  const mergeSize = options.mergeSize ?? 2;
  const maxSize = options.maxSize ?? MAX_IMAGE_SIDE;
  const hiddenDim = options.hiddenDim ?? 1024;
  if (width <= 0 || height <= 0) {
    throw new Error("Image width and height must be positive");
  }
  const factor = patchSize * mergeSize;
  let h = Math.round(height);
  let w = Math.round(width);
  if (Math.max(h, w) > maxSize) {
    const scale = maxSize / Math.max(h, w);
    h = Math.max(factor, Math.round(h * scale));
    w = Math.max(factor, Math.round(w * scale));
  }
  const resizedHeight = Math.max(factor, Math.round(h / factor) * factor);
  const resizedWidth = Math.max(factor, Math.round(w / factor) * factor);
  const gridH = Math.floor(resizedHeight / patchSize);
  const gridW = Math.floor(resizedWidth / patchSize);
  const patches = gridH * gridW;
  const tokens = Math.floor(gridH / mergeSize) * Math.floor(gridW / mergeSize);
  const patchBytes = patches * 3 * patchSize * patchSize * 4;
  const embedBytes = patches * hiddenDim * 4 * 4;
  const estimatedMemoryMb = Math.round(((patchBytes + embedBytes) / (1024 * 1024)) * 100) / 100;
  return { resizedWidth, resizedHeight, gridH, gridW, patches, tokens, estimatedMemoryMb };
}

/** T922.2.2: Parse EXIF Orientation tag (1..8) from JPEG APP1 header; returns 1 if absent. */
export function parseJpegExifOrientation(bytes: Uint8Array): number {
  if (bytes.byteLength < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return 1;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 2;
  while (pos + 4 <= bytes.byteLength) {
    if (bytes[pos] !== 0xff) break;
    const marker = bytes[pos + 1];
    pos += 2;
    if (marker === undefined || marker === 0xd9 || marker === 0xda) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    const segLen = view.getUint16(pos, false);
    if (segLen < 2 || pos + segLen > bytes.byteLength) break;
    if (
      marker === 0xe1 &&
      segLen >= 16 &&
      bytes[pos + 2] === 0x45 &&
      bytes[pos + 3] === 0x78 &&
      bytes[pos + 4] === 0x69 &&
      bytes[pos + 5] === 0x66 &&
      bytes[pos + 6] === 0x00 &&
      bytes[pos + 7] === 0x00
    ) {
      const tiffStart = pos + 8;
      const tiffEnd = pos + segLen;
      if (tiffStart + 8 > tiffEnd) return 1;
      const little = bytes[tiffStart] === 0x49 && bytes[tiffStart + 1] === 0x49;
      const big = bytes[tiffStart] === 0x4d && bytes[tiffStart + 1] === 0x4d;
      if (!little && !big) return 1;
      if (view.getUint16(tiffStart + 2, little) !== 42) return 1;
      const ifdOff = view.getUint32(tiffStart + 4, little);
      if (tiffStart + ifdOff + 2 > tiffEnd) return 1;
      const count = view.getUint16(tiffStart + ifdOff, little);
      let entry = tiffStart + ifdOff + 2;
      for (let i = 0; i < count; i += 1) {
        if (entry + 12 > tiffEnd) break;
        const tag = view.getUint16(entry, little);
        if (tag === 0x0112) {
          const val = view.getUint16(entry + 8, little);
          return val >= 1 && val <= 8 ? val : 1;
        }
        entry += 12;
      }
      return 1;
    }
    pos += segLen;
  }
  return 1;
}

/** T922.2.2: Compute target resize dimensions after EXIF orientation swap & mobile downscale. */
export function computeExifResizeDimensions(
  naturalWidth: number,
  naturalHeight: number,
  orientation: number,
  maxSide = MAX_IMAGE_SIDE,
): { width: number; height: number; swapped: boolean } {
  const swapped = orientation >= 5 && orientation <= 8;
  const effW = swapped ? naturalHeight : naturalWidth;
  const effH = swapped ? naturalWidth : naturalHeight;
  const scale = Math.min(1, maxSide / Math.max(effW, effH, 1));
  return {
    width: Math.max(1, Math.round(effW * scale)),
    height: Math.max(1, Math.round(effH * scale)),
    swapped,
  };
}

function revokePreviewUrl(file: File): void {
  const url = previewUrls.get(file);
  if (url) {
    URL.revokeObjectURL(url);
    previewUrls.delete(file);
  }
  fileDimensions.delete(file);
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
    budgetEl.textContent = `~${totalTokens} vision tokens (~${totalMb.toFixed(1)} MB)`;
    budgetEl.hidden = false;
  }
}

function renderPreviews(): void {
  const listEl = getOptionalEl("image-previews");
  if (!listEl || typeof document.createElement !== "function") return;
  listEl.innerHTML = "";
  listEl.hidden = pendingFiles.length === 0;

  pendingFiles.forEach((file, idx) => {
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
        img.alt = file.name;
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
    nameSpan.textContent = file.name;
    card.appendChild(nameSpan);

    const actions = document.createElement("div");
    actions.className = "image-thumb-actions";

    if (idx > 0) {
      const leftBtn = document.createElement("button");
      leftBtn.type = "button";
      leftBtn.textContent = "←";
      leftBtn.ariaLabel = `Move ${file.name} earlier`;
      leftBtn.onclick = () => moveAttachment(idx, idx - 1);
      actions.appendChild(leftBtn);
    }
    if (idx < pendingFiles.length - 1) {
      const rightBtn = document.createElement("button");
      rightBtn.type = "button";
      rightBtn.textContent = "→";
      rightBtn.ariaLabel = `Move ${file.name} later`;
      rightBtn.onclick = () => moveAttachment(idx, idx + 1);
      actions.appendChild(rightBtn);
    }
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.textContent = "×";
    delBtn.ariaLabel = `Remove ${file.name}`;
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
    label.textContent = pendingFiles[0]?.name ?? "";
  } else {
    label.textContent = `${pendingFiles.length} files (${pendingFiles.map((f) => f.name).join(", ")})`;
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
      errors.push(`Maximum ${MAX_ATTACHMENTS} attachments allowed`);
      break;
    }
    pendingFiles.push(file);
    added += 1;
  }

  setError(errors.join(" / "));
  renderAttachment();
  return { added, errors };
}

export function removeAttachmentAt(index: number): void {
  if (index < 0 || index >= pendingFiles.length) return;
  const [removed] = pendingFiles.splice(index, 1);
  if (removed) revokePreviewUrl(removed);
  if (pendingFiles.length === 0) {
    input.value = "";
  }
  renderAttachment();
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
  for (const file of pendingFiles) {
    revokePreviewUrl(file);
  }
  pendingFiles = [];
  input.value = "";
  setError("");
  renderAttachment();
}

input.onchange = () => {
  const list = input.files ? Array.from(input.files) : [];
  if (list.length > 0) {
    addAttachmentFiles(list);
  }
};
clear.onclick = clearImage;

// T922.1.1: Clipboard paste (Ctrl+V / Cmd+V) image attachment when multimodal bar is visible
if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
  document.addEventListener("paste", (ev) => {
    if (bar.hidden) return;
    if (!(ev instanceof ClipboardEvent) || !ev.clipboardData) return;
    const files: File[] = [];
    for (const item of Array.from(ev.clipboardData.items)) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) files.push(file);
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

/** Compute uniformly spaced frame timestamps (seconds) in [0, duration) up to maxFrames. */
export function computeVideoSampleTimestamps(durationSec: number, maxFrames = DEFAULT_MAX_VIDEO_FRAMES): number[] {
  const limit = Math.max(1, Math.floor(maxFrames));
  if (!Number.isFinite(durationSec) || durationSec <= 0) return [0];
  const count = Math.max(1, Math.min(limit, Math.max(2, Math.ceil(durationSec))));
  if (count === 1) return [0];
  const end = Math.max(0, durationSec - 0.01);
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    out.push((end * i) / (count - 1));
  }
  return out;
}

function applyCanvasOrientation(
  ctx: CanvasRenderingContext2D,
  orientation: number,
  width: number,
  height: number,
): void {
  switch (orientation) {
    case 2:
      ctx.transform(-1, 0, 0, 1, width, 0);
      break;
    case 3:
      ctx.transform(-1, 0, 0, -1, width, height);
      break;
    case 4:
      ctx.transform(1, 0, 0, -1, 0, height);
      break;
    case 5:
      ctx.transform(0, 1, 1, 0, 0, 0);
      break;
    case 6:
      ctx.transform(0, 1, -1, 0, width, 0);
      break;
    case 7:
      ctx.transform(0, -1, -1, 0, width, height);
      break;
    case 8:
      ctx.transform(0, -1, 1, 0, 0, height);
      break;
    default:
      break;
  }
}

async function decodeImage(file: File): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  let orientation = 1;
  try {
    if (typeof file.arrayBuffer === "function") {
      const head = new Uint8Array(await file.slice(0, 131072).arrayBuffer());
      orientation = parseJpegExifOrientation(head);
    }
  } catch {
    orientation = 1;
  }

  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file);
    const img = document.createElement("img");
    img.onload = () => {
      try {
        const { width, height, swapped } = computeExifResizeDimensions(
          img.naturalWidth,
          img.naturalHeight,
          orientation,
          MAX_IMAGE_SIDE,
        );
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("Could not create 2D canvas context for image input.");
        if (orientation !== 1 && typeof ctx.transform === "function") {
          applyCanvasOrientation(ctx, orientation, width, height);
        }
        const drawW = swapped ? height : width;
        const drawH = swapped ? width : height;
        ctx.drawImage(img, 0, 0, drawW, drawH);
        const { data } = ctx.getImageData(0, 0, width, height);
        resolve({ rgba: data, width, height });
      } catch (err) {
        reject(err);
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error(`Could not decode image: ${file.name}`));
    };
    img.src = objectUrl;
  });
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error(`Could not seek video to ${timeSec.toFixed(2)}s`));
    };
    const cleanup = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
    };
    video.addEventListener("seeked", onSeeked, { once: true });
    video.addEventListener("error", onError, { once: true });
    video.currentTime = timeSec;
  });
}

/** T887.3.1: Extract up to maxFrames uniformly sampled RGBA frames from an MP4/WebM File via <video> + <canvas>. */
export async function decodeVideoFrames(
  file: File,
  maxFrames = DEFAULT_MAX_VIDEO_FRAMES,
): Promise<{ frames: Uint8ClampedArray[]; width: number; height: number }> {
  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  try {
    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        video.removeEventListener("loadeddata", onLoaded);
        video.removeEventListener("error", onError);
        resolve();
      };
      const onError = () => {
        video.removeEventListener("loadeddata", onLoaded);
        video.removeEventListener("error", onError);
        reject(new Error(`Could not decode video: ${file.name}`));
      };
      video.addEventListener("loadeddata", onLoaded, { once: true });
      video.addEventListener("error", onError, { once: true });
      video.src = objectUrl;
    });
    const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(video.videoWidth, video.videoHeight, 1));
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Could not create 2D canvas context for video input.");
    const timestamps = computeVideoSampleTimestamps(video.duration, maxFrames);
    const frames: Uint8ClampedArray[] = [];
    for (const t of timestamps) {
      await seekVideo(video, t);
      ctx.drawImage(video, 0, 0, width, height);
      frames.push(ctx.getImageData(0, 0, width, height).data);
    }
    return { frames, width, height };
  } finally {
    video.src = "";
    URL.revokeObjectURL(objectUrl);
  }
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
