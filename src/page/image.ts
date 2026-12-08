// src/page/image.ts (T284, T887.3.1): optional image/video attachment bar above the composer for multimodal models
// (entries whose hf.mmproj names a vision tower GGUF, e.g. Ternary Bonsai 2 27B). Hidden for text-only models.
import { $, $el } from "./dom.ts";
import type { Model } from "./model.ts";
import type { ImageInput, VideoInput } from "../runtime/contracts/messages.ts";

const MAX_IMAGE_SIDE = 768;
export const DEFAULT_MAX_VIDEO_FRAMES = 8;

const bar = $("vision");
const input = $el("image-file", HTMLInputElement);
const label = $("image-name");
const clear = $el("image-clear", HTMLButtonElement);
let pending: File | null = null;

function renderAttachment() {
  label.textContent = pending ? pending.name : "";
  clear.hidden = !pending;
}

function clearImage() {
  pending = null;
  input.value = "";
  renderAttachment();
}

input.onchange = () => {
  pending = input.files?.[0] ?? null;
  renderAttachment();
};
clear.onclick = clearImage;

/** Show the image/video attachment bar only for models that declare an mmproj vision tower. */
export function showVision(current: Model) {
  const hasVision = Boolean("hf" in current && current.hf && "mmproj" in current.hf && current.hf.mmproj);
  bar.hidden = !hasVision;
  if (!hasVision) clearImage();
}

/** Return true if a File (or file-like metadata) is a supported browser video (MP4/WebM). */
export function isVideoFile(file: { type?: string; name?: string }): boolean {
  const mime = (file.type ?? "").toLowerCase();
  if (mime.startsWith("video/")) return true;
  const name = (file.name ?? "").toLowerCase();
  return name.endsWith(".mp4") || name.endsWith(".webm") || name.endsWith(".m4v");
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

function decodeImage(file: File): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file);
    const img = document.createElement("img");
    img.onload = () => {
      try {
        const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(img.naturalWidth, img.naturalHeight, 1));
        const width = Math.max(1, Math.round(img.naturalWidth * scale));
        const height = Math.max(1, Math.round(img.naturalHeight * scale));
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("Could not create 2D canvas context for image input.");
        ctx.drawImage(img, 0, 0, width, height);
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

/** T887.3.1: Decode and consume the currently attached image or video (MP4/WebM) for the active multimodal model. */
export async function mediaAsked(current: Model): Promise<{ image?: ImageInput; video?: VideoInput }> {
  const mmproj = "hf" in current && current.hf && "mmproj" in current.hf ? current.hf.mmproj : undefined;
  if (!pending || !mmproj) return {};
  const file = pending;
  clearImage();
  if (isVideoFile(file)) {
    const { frames, width, height } = await decodeVideoFrames(file, DEFAULT_MAX_VIDEO_FRAMES);
    return { video: { frames, width, height, mmproj, maxFrames: DEFAULT_MAX_VIDEO_FRAMES } };
  }
  const { rgba, width, height } = await decodeImage(file);
  return { image: { rgba, width, height, mmproj } };
}
