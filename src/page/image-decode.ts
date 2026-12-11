// src/page/image-decode.ts (T1231, T922): Image validation, patch budget estimation,
// JPEG EXIF orientation parsing, resize dimension calculation, and canvas decode.

export const MAX_IMAGE_SIDE = 768;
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

export async function decodeImage(
  file: File,
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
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
