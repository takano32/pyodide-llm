// src/page/image-video.ts (T1231, T887.3.1): Video timestamp sampling & frame extraction.
import { MAX_IMAGE_SIDE } from "./image-decode.ts";

export const DEFAULT_MAX_VIDEO_FRAMES = 8;

/** Compute uniformly spaced frame timestamps (seconds) in [0, duration) up to maxFrames. */
export function computeVideoSampleTimestamps(
  durationSec: number,
  maxFrames = DEFAULT_MAX_VIDEO_FRAMES,
): number[] {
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
