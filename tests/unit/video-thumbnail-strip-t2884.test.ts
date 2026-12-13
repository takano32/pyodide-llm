// T2884: Unit tests for video keyframe thumbnail strip model, timestamp formatting,
// preview capping, accessible labels, and DOM rendering in `src/page/image-video.ts`.

import { describe, expect, it } from "vitest";
import {
  buildVideoThumbnailStrip,
  DEFAULT_MAX_THUMBNAIL_PREVIEW,
  formatVideoTimestamp,
  renderVideoThumbnailStrip,
} from "../../src/page/image-video.ts";

function makeFrames(count: number, width = 160, height = 90): Uint8ClampedArray[] {
  return Array.from({ length: count }, (_, idx) => {
    const buf = new Uint8ClampedArray(width * height * 4);
    buf[0] = idx;
    return buf;
  });
}

describe("T2884: video keyframe thumbnail strip", () => {
  it("formats video timestamps cleanly across zero, sub-minute, minute, and invalid values", () => {
    expect(formatVideoTimestamp(0)).toBe("0:00.0");
    expect(formatVideoTimestamp(5.24)).toBe("0:05.2");
    expect(formatVideoTimestamp(5.26)).toBe("0:05.3");
    expect(formatVideoTimestamp(65.4)).toBe("1:05.4");
    expect(formatVideoTimestamp(3661.2)).toBe("61:01.2");
    expect(formatVideoTimestamp(-3)).toBe("0:00.0");
    expect(formatVideoTimestamp(Number.NaN)).toBe("0:00.0");
    expect(formatVideoTimestamp(Number.POSITIVE_INFINITY)).toBe("0:00.0");
  });

  it("builds a complete thumbnail strip with timestamps, frame numbers, and accessible labels", () => {
    const frames = makeFrames(4, 320, 180);
    const strip = buildVideoThumbnailStrip({
      frames,
      width: 320,
      height: 180,
      durationSec: 12,
      encodeDataUrl: (frame) => `data:image/png;base64,frame-${frame[0]}`,
    });

    expect(strip.totalFrames).toBe(4);
    expect(strip.visibleFrames).toBe(4);
    expect(strip.hiddenFrames).toBe(0);
    expect(strip.width).toBe(320);
    expect(strip.height).toBe(180);
    expect(strip.summaryLabel).toBe("4 keyframes (320x180)");
    expect(strip.items).toHaveLength(4);

    expect(strip.items[0]?.index).toBe(0);
    expect(strip.items[0]?.frameNumber).toBe(1);
    expect(strip.items[0]?.timestampSec).toBe(0);
    expect(strip.items[0]?.timestampLabel).toBe("0:00.0");
    expect(strip.items[0]?.ariaLabel).toBe("Keyframe 1 of 4 at 0:00.0");
    expect(strip.items[0]?.dataUrl).toBe("data:image/png;base64,frame-0");

    expect(strip.items[3]?.frameNumber).toBe(4);
    expect(strip.items[3]?.timestampSec).toBeCloseTo(11.99, 2);
    expect(strip.items[3]?.timestampLabel).toBe("0:12.0");
    expect(strip.items[3]?.ariaLabel).toBe("Keyframe 4 of 4 at 0:12.0");
    expect(strip.items[3]?.dataUrl).toBe("data:image/png;base64,frame-3");
  });

  it("caps preview items at maxPreview and computes hiddenFrames accurately", () => {
    const frames = makeFrames(12, 128, 72);
    const strip = buildVideoThumbnailStrip({
      frames,
      width: 128,
      height: 72,
      timestamps: Array.from({ length: 12 }, (_, i) => i * 1.5),
      maxPreview: 5,
    });

    expect(DEFAULT_MAX_THUMBNAIL_PREVIEW).toBe(8);
    expect(strip.totalFrames).toBe(12);
    expect(strip.visibleFrames).toBe(5);
    expect(strip.hiddenFrames).toBe(7);
    expect(strip.summaryLabel).toBe("5 of 12 keyframes shown (128x72)");
    expect(strip.items).toHaveLength(5);
    expect(strip.items[4]?.timestampLabel).toBe("0:06.0");
    expect(strip.items[4]?.ariaLabel).toBe("Keyframe 5 of 12 at 0:06.0");
  });

  it("handles empty frames cleanly and rejects invalid non-positive dimensions", () => {
    const empty = buildVideoThumbnailStrip({
      frames: [],
      width: 0,
      height: 0,
    });
    expect(empty).toEqual({
      totalFrames: 0,
      visibleFrames: 0,
      hiddenFrames: 0,
      width: 0,
      height: 0,
      summaryLabel: "0 keyframes extracted",
      items: [],
    });

    expect(() =>
      buildVideoThumbnailStrip({
        frames: makeFrames(1, 10, 10),
        width: 0,
        height: 100,
      }),
    ).toThrow(/Invalid video thumbnail dimensions/);
  });

  it("renders accessible DOM nodes including images, timestamps, and +N more indicator", () => {
    type FakeElement = {
      tag: string;
      className: string;
      textContent: string | null;
      attrs: Record<string, string>;
      children: FakeElement[];
      setAttribute: (k: string, v: string) => void;
      appendChild: (child: FakeElement) => FakeElement;
    };
    const fakeElements: FakeElement[] = [];

    const makeFakeEl = (tag: string): FakeElement => {
      const attrs: Record<string, string> = {};
      const children: FakeElement[] = [];
      const el: FakeElement = {
        tag,
        className: "",
        textContent: "",
        attrs,
        children,
        setAttribute: (k: string, v: string) => {
          attrs[k] = v;
        },
        appendChild: (child: FakeElement) => {
          children.push(child);
          return child;
        },
      };
      fakeElements.push(el);
      return el;
    };

    const fakeDoc = {
      createElement: (tag: string): FakeElement => makeFakeEl(tag),
    };

    const strip = buildVideoThumbnailStrip({
      frames: makeFrames(4, 160, 90),
      width: 160,
      height: 90,
      durationSec: 6,
      maxPreview: 2,
      encodeDataUrl: (f) => `data:image/png;base64,${f[0]}`,
    });

    const root = renderVideoThumbnailStrip(fakeDoc, strip);
    expect(root).toBeDefined();

    const region = fakeElements[0];
    expect(region?.className).toBe("video-thumbnail-strip");
    expect(region?.attrs.role).toBe("region");
    expect(region?.attrs["aria-label"]).toBe("2 of 4 keyframes shown (160x90)");

    const imgs = fakeElements.filter((el) => el.tag === "img");
    expect(imgs).toHaveLength(2);
    expect(imgs[0]?.attrs.src).toBe("data:image/png;base64,0");
    expect(imgs[0]?.attrs.alt).toBe("Keyframe 1 of 4 at 0:00.0");

    const more = fakeElements.find((el) => el.className === "video-thumbnail-strip__more");
    expect(more?.textContent).toBe("+2 more");
  });
});
