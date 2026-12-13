// src/page/image-video.ts (T1231, T887.3.1): Video timestamp sampling & frame extraction.
import { MAX_IMAGE_SIDE } from "./image-decode.ts";

export const DEFAULT_MAX_VIDEO_FRAMES = 8;

const MEDIA_ERR_ABORTED = 1;
const MEDIA_ERR_NETWORK = 2;
const MEDIA_ERR_DECODE = 3;
const MEDIA_ERR_SRC_NOT_SUPPORTED = 4;

function inferVideoMime(file: { name?: string; type?: string }): string {
  const raw = (file.type ?? "").trim().toLowerCase();
  if (raw) return raw;
  const name = (file.name ?? "").toLowerCase();
  if (name.endsWith(".webm")) return "video/webm";
  if (name.endsWith(".mp4") || name.endsWith(".m4v")) return "video/mp4";
  if (name.endsWith(".mov")) return "video/quicktime";
  return "";
}

/** T1256: Format an explicit, actionable error message when the browser cannot decode a video container/codec. */
export function formatVideoDecodeError(
  file: { name?: string; type?: string },
  errorCode?: number | null,
  detail?: string,
): string {
  const name = file.name?.trim() || "video";
  const mime = inferVideoMime(file);
  const fmt = mime ? ` (${mime})` : "";
  const extra = detail?.trim() ? ` [${detail.trim()}]` : "";
  if (errorCode === MEDIA_ERR_SRC_NOT_SUPPORTED) {
    return `Unsupported video container or codec for ${name}${fmt}: this browser cannot play it. Try H.264 MP4 or VP8/VP9 WebM.${extra}`;
  }
  if (errorCode === MEDIA_ERR_DECODE) {
    return `Video codec decode failed for ${name}${fmt}: the video track may use an unsupported codec (such as HEVC/AV1) or be corrupted. Try H.264 MP4 or VP8/VP9 WebM.${extra}`;
  }
  if (errorCode === MEDIA_ERR_NETWORK) {
    return `Could not read video file ${name}${fmt} due to a file/network error.${extra}`;
  }
  if (errorCode === MEDIA_ERR_ABORTED) {
    return `Video loading was aborted for ${name}${fmt}.${extra}`;
  }
  return `Could not decode video ${name}${fmt}: unsupported codec or unreadable container. Try H.264 MP4 or VP8/VP9 WebM.${extra}`;
}

/** T1256: Pre-flight browser container/codec capability check via HTMLVideoElement.canPlayType. */
export function checkVideoCodecSupport(
  file: { name?: string; type?: string },
  videoEl?: Pick<HTMLVideoElement, "canPlayType">,
): { supported: boolean; reason?: string } {
  const mime = inferVideoMime(file);
  if (!mime || !videoEl || typeof videoEl.canPlayType !== "function") {
    return { supported: true };
  }
  const support = videoEl.canPlayType(mime);
  if (support === "") {
    return {
      supported: false,
      reason: formatVideoDecodeError(file, MEDIA_ERR_SRC_NOT_SUPPORTED),
    };
  }
  return { supported: true };
}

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
    const codecCheck = checkVideoCodecSupport(file, video);
    if (!codecCheck.supported) {
      throw new Error(codecCheck.reason ?? formatVideoDecodeError(file, MEDIA_ERR_SRC_NOT_SUPPORTED));
    }
    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        video.removeEventListener("loadeddata", onLoaded);
        video.removeEventListener("error", onError);
        resolve();
      };
      const onError = () => {
        video.removeEventListener("loadeddata", onLoaded);
        video.removeEventListener("error", onError);
        reject(new Error(formatVideoDecodeError(file, video.error?.code, video.error?.message)));
      };
      video.addEventListener("loadeddata", onLoaded, { once: true });
      video.addEventListener("error", onError, { once: true });
      video.src = objectUrl;
    });
    if (video.videoWidth <= 0 || video.videoHeight <= 0) {
      throw new Error(formatVideoDecodeError(file, MEDIA_ERR_DECODE, "no decodable video track (0x0)"));
    }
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

export const DEFAULT_MAX_THUMBNAIL_PREVIEW = 8;

export type VideoThumbnailItem = {
  readonly index: number;
  readonly frameNumber: number;
  readonly timestampSec: number;
  readonly timestampLabel: string;
  readonly ariaLabel: string;
  readonly dataUrl?: string;
};

export type VideoThumbnailStrip = {
  readonly totalFrames: number;
  readonly visibleFrames: number;
  readonly hiddenFrames: number;
  readonly width: number;
  readonly height: number;
  readonly summaryLabel: string;
  readonly items: readonly VideoThumbnailItem[];
};

export type BuildVideoThumbnailStripInput = {
  readonly frames: readonly Uint8ClampedArray[];
  readonly width: number;
  readonly height: number;
  readonly durationSec?: number;
  readonly timestamps?: readonly number[];
  readonly maxPreview?: number;
  readonly encodeDataUrl?: (frame: Uint8ClampedArray, width: number, height: number) => string;
};

/** T2884: Format a video keyframe timestamp in seconds as `M:SS.d` for thumbnail strip labels. */
export function formatVideoTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00.0";
  const roundedTenths = Math.round(seconds * 10);
  const totalSeconds = Math.floor(roundedTenths / 10);
  const tenths = roundedTenths % 10;
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${mins}:${String(secs).padStart(2, "0")}.${tenths}`;
}

/** T2884: Build a capped, accessible keyframe thumbnail strip model from extracted video frames. */
export function buildVideoThumbnailStrip(input: BuildVideoThumbnailStripInput): VideoThumbnailStrip {
  const { frames, width, height, durationSec, timestamps, maxPreview = DEFAULT_MAX_THUMBNAIL_PREVIEW, encodeDataUrl } = input;
  const totalFrames = frames.length;
  if (totalFrames > 0 && (!Number.isFinite(width) || width <= 0 || !Number.isFinite(height) || height <= 0)) {
    throw new Error(`Invalid video thumbnail dimensions: ${width}x${height}`);
  }
  const safeWidth = totalFrames > 0 ? Math.round(width) : 0;
  const safeHeight = totalFrames > 0 ? Math.round(height) : 0;

  if (totalFrames === 0) {
    return {
      totalFrames: 0,
      visibleFrames: 0,
      hiddenFrames: 0,
      width: safeWidth,
      height: safeHeight,
      summaryLabel: "0 keyframes extracted",
      items: [],
    };
  }

  const limit = Math.max(1, Math.floor(Number.isFinite(maxPreview) ? maxPreview : DEFAULT_MAX_THUMBNAIL_PREVIEW));
  const resolvedTimestamps: number[] =
    timestamps && timestamps.length === totalFrames
      ? timestamps.map((t) => (Number.isFinite(t) && t >= 0 ? t : 0))
      : durationSec !== undefined && Number.isFinite(durationSec) && durationSec > 0
        ? computeVideoSampleTimestamps(durationSec, totalFrames)
        : Array.from({ length: totalFrames }, () => 0);

  const visibleCount = Math.min(totalFrames, limit);
  const items: VideoThumbnailItem[] = [];
  for (let i = 0; i < visibleCount; i++) {
    const frame = frames[i];
    const timestampSec = resolvedTimestamps[i] ?? 0;
    const timestampLabel = formatVideoTimestamp(timestampSec);
    const frameNumber = i + 1;
    const ariaLabel = `Keyframe ${frameNumber} of ${totalFrames} at ${timestampLabel}`;
    const dataUrl = encodeDataUrl && frame ? encodeDataUrl(frame, safeWidth, safeHeight) : undefined;
    items.push({
      index: i,
      frameNumber,
      timestampSec,
      timestampLabel,
      ariaLabel,
      ...(dataUrl !== undefined ? { dataUrl } : {}),
    });
  }

  const hiddenFrames = totalFrames - visibleCount;
  const dims = `${safeWidth}x${safeHeight}`;
  const summaryLabel =
    hiddenFrames > 0
      ? `${visibleCount} of ${totalFrames} keyframes shown (${dims})`
      : `${totalFrames} ${totalFrames === 1 ? "keyframe" : "keyframes"} (${dims})`;

  return {
    totalFrames,
    visibleFrames: visibleCount,
    hiddenFrames,
    width: safeWidth,
    height: safeHeight,
    summaryLabel,
    items,
  };
}

export type ThumbnailElementLike = {
  className: string;
  textContent: string | null;
  setAttribute: (name: string, value: string) => void;
  appendChild: (child: ThumbnailElementLike) => ThumbnailElementLike;
};

export type ThumbnailDocumentLike<E extends ThumbnailElementLike = ThumbnailElementLike> = {
  createElement: (tagName: string) => E;
};

/** T2884: Render a VideoThumbnailStrip into an accessible DOM container element. */
export function renderVideoThumbnailStrip<E extends ThumbnailElementLike>(
  doc: ThumbnailDocumentLike<E>,
  strip: VideoThumbnailStrip,
): E {
  const container = doc.createElement("div");
  container.className = "video-thumbnail-strip";
  container.setAttribute("role", "region");
  container.setAttribute("aria-label", strip.summaryLabel);

  const summary = doc.createElement("div");
  summary.className = "video-thumbnail-strip__summary";
  summary.textContent = strip.summaryLabel;
  container.appendChild(summary);

  const list = doc.createElement("ul");
  list.className = "video-thumbnail-strip__list";
  for (const item of strip.items) {
    const li = doc.createElement("li");
    li.className = "video-thumbnail-strip__item";
    li.setAttribute("aria-label", item.ariaLabel);

    if (item.dataUrl) {
      const img = doc.createElement("img");
      img.className = "video-thumbnail-strip__img";
      img.setAttribute("src", item.dataUrl);
      img.setAttribute("alt", item.ariaLabel);
      li.appendChild(img);
    }

    const badge = doc.createElement("span");
    badge.className = "video-thumbnail-strip__time";
    badge.textContent = `#${item.frameNumber} · ${item.timestampLabel}`;
    li.appendChild(badge);
    list.appendChild(li);
  }
  container.appendChild(list);

  if (strip.hiddenFrames > 0) {
    const more = doc.createElement("span");
    more.className = "video-thumbnail-strip__more";
    more.textContent = `+${strip.hiddenFrames} more`;
    container.appendChild(more);
  }

  return container;
}
