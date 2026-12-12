// T1256: Verify clear error messages when loading WebM/MP4 files with unsupported codecs or containers.

import { afterEach, describe, expect, it, vi } from "vitest";
import { validateAttachmentFile } from "../../src/page/image-decode.ts";
import {
  checkVideoCodecSupport,
  decodeVideoFrames,
  formatVideoDecodeError,
} from "../../src/page/image-video.ts";

class FakeVideoElement {
  muted = false;
  playsInline = false;
  preload = "";
  videoWidth = 0;
  videoHeight = 0;
  duration = 0;
  error: { code: number; message?: string } | null = null;
  private listeners = new Map<string, Array<() => void>>();
  private canPlayResult: CanPlayTypeResult;
  private onSrcSet: (el: FakeVideoElement) => void;

  constructor(canPlayResult: CanPlayTypeResult, onSrcSet: (el: FakeVideoElement) => void) {
    this.canPlayResult = canPlayResult;
    this.onSrcSet = onSrcSet;
  }

  canPlayType(): CanPlayTypeResult {
    return this.canPlayResult;
  }

  addEventListener(type: string, fn: () => void): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(fn);
    this.listeners.set(type, arr);
  }

  removeEventListener(type: string, fn: () => void): void {
    const arr = this.listeners.get(type) ?? [];
    this.listeners.set(
      type,
      arr.filter((item) => item !== fn),
    );
  }

  emit(type: string): void {
    for (const fn of this.listeners.get(type) ?? []) {
      fn();
    }
  }

  set src(value: string) {
    if (value) {
      this.onSrcSet(this);
    }
  }
}

describe("unsupported WebM / MP4 video codec error reporting (T1256)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("rejects unsupported container formats like MKV and AVI with explicit message", () => {
    const mkv = validateAttachmentFile({ name: "clip.mkv", type: "video/x-matroska", size: 1024 });
    expect(mkv.ok).toBe(false);
    if (!mkv.ok) {
      expect(mkv.error).toContain("Unsupported video format");
      expect(mkv.error).toContain("clip.mkv");
    }
  });

  it("fails fast with clear codec guidance when browser canPlayType returns empty string for WebM or MP4", async () => {
    const revoked: string[] = [];
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:video-1");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((u) => {
      revoked.push(u);
    });

    const videoEl = new FakeVideoElement("", () => {});
    vi.stubGlobal("document", {
      createElement: () => videoEl,
    });

    const webm = new File([new Uint8Array([0x1a, 0x45, 0xdf, 0xa3])], "av1-clip.webm", {
      type: "video/webm",
    });

    const preCheck = checkVideoCodecSupport(webm, videoEl);
    expect(preCheck.supported).toBe(false);
    expect(preCheck.reason).toContain("av1-clip.webm");
    expect(preCheck.reason).toContain("video/webm");
    expect(preCheck.reason).toContain("H.264 MP4");

    await expect(decodeVideoFrames(webm)).rejects.toThrow(/Unsupported video container or codec.*av1-clip\.webm/);
    expect(revoked).toEqual(["blob:video-1"]);
  });

  it("reports MEDIA_ERR_DECODE and MEDIA_ERR_SRC_NOT_SUPPORTED clearly on MP4 playback error and revokes URL", async () => {
    const revoked: string[] = [];
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:video-2");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((u) => {
      revoked.push(u);
    });

    const videoEl = new FakeVideoElement("maybe", (el) => {
      el.error = { code: 3, message: "PIPELINE_ERROR_DECODE: hevc" };
      queueMicrotask(() => el.emit("error"));
    });
    vi.stubGlobal("document", {
      createElement: () => videoEl,
    });

    const mp4 = new File([new Uint8Array([0, 0, 0, 24])], "hevc-sample.mp4", { type: "video/mp4" });
    await expect(decodeVideoFrames(mp4)).rejects.toThrow(
      /Video codec decode failed for hevc-sample\.mp4 \(video\/mp4\).*HEVC\/AV1.*PIPELINE_ERROR_DECODE/,
    );
    expect(revoked).toEqual(["blob:video-2"]);
  });

  it("reports 0x0 video track (unsupported video codec inside MP4 container) cleanly", async () => {
    const revoked: string[] = [];
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:video-3");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((u) => {
      revoked.push(u);
    });

    const videoEl = new FakeVideoElement("probably", (el) => {
      el.videoWidth = 0;
      el.videoHeight = 0;
      el.duration = 4;
      queueMicrotask(() => el.emit("loadeddata"));
    });
    vi.stubGlobal("document", {
      createElement: () => videoEl,
    });

    const mp4 = new File([new Uint8Array([0, 0, 0, 24])], "audio-only-track.mp4", { type: "video/mp4" });
    await expect(decodeVideoFrames(mp4)).rejects.toThrow(/no decodable video track \(0x0\)/);
    expect(revoked).toEqual(["blob:video-3"]);
  });

  it("formats network, aborted, and fallback MediaError messages consistently", () => {
    expect(formatVideoDecodeError({ name: "a.mp4", type: "video/mp4" }, 2)).toContain("file/network error");
    expect(formatVideoDecodeError({ name: "b.webm", type: "video/webm" }, 1)).toContain("aborted");
    expect(formatVideoDecodeError({ name: "c.webm" }, null)).toContain("H.264 MP4 or VP8/VP9 WebM");
  });
});
