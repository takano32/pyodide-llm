// tests/unit/browser-compat-image-bitmap.test.ts (T2784):
// Cross-browser compatibility tests for createImageBitmap high-res resize & EXIF rotation preservation.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  computeExifResizeDimensions,
  decodeImage,
  MAX_IMAGE_SIDE,
  parseJpegExifOrientation,
} from "../../src/page/image-decode.ts";

let cleanup: (() => void)[] = [];
afterEach(() => {
  for (const fn of cleanup.reverse()) fn();
  cleanup = [];
});

function buildMinimalExifJpeg(orientation: number): Uint8Array {
  // Minimal JPEG with APP1 Exif header (little-endian TIFF, 1 IFD entry: tag 0x0112 SHORT)
  return new Uint8Array([
    0xff, 0xd8, // SOI
    0xff, 0xe1, 0x00, 0x22, // APP1 length 34
    0x45, 0x78, 0x69, 0x66, 0x00, 0x00, // "Exif\0\0"
    0x49, 0x49, // "II" little-endian
    0x2a, 0x00, // 42
    0x08, 0x00, 0x00, 0x00, // IFD0 offset = 8
    0x01, 0x00, // 1 entry
    0x12, 0x01, // tag 0x0112 (Orientation)
    0x03, 0x00, // type SHORT
    0x01, 0x00, 0x00, 0x00, // count = 1
    orientation & 0xff, 0x00, 0x00, 0x00, // value
    0x00, 0x00, 0x00, 0x00, // next IFD
  ]);
}

describe("Cross-browser createImageBitmap resize & EXIF rotation (T2784)", () => {
  it("parses EXIF orientation tags and swaps width/height on 90/270 degree rotations", () => {
    expect(parseJpegExifOrientation(buildMinimalExifJpeg(6))).toBe(6);
    expect(parseJpegExifOrientation(buildMinimalExifJpeg(8))).toBe(8);
    expect(parseJpegExifOrientation(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toBe(1);

    // 4032x3024 landscape sensor with EXIF orientation 6 (90 deg CW portrait) -> portrait <= 768
    const dims = computeExifResizeDimensions(4032, 3024, 6, MAX_IMAGE_SIDE);
    expect(dims.swapped).toBe(true);
    expect(dims.height).toBe(MAX_IMAGE_SIDE);
    expect(dims.width).toBe(576);
  });

  it("calls createImageBitmap with imageOrientation:'from-image', resizes, and releases bitmap/canvas", async () => {
    const closeSpy = vi.fn();
    const drawSpy = vi.fn();
    const createBitmapSpy = vi.fn(async () => ({
      width: 4000,
      height: 2000,
      close: closeSpy,
    }));

    const fakeCanvas = {
      width: 0,
      height: 0,
      getContext: () => ({
        drawImage: drawSpy,
        getImageData: (_x: number, _y: number, w: number, h: number) => ({
          data: new Uint8ClampedArray(w * h * 4),
        }),
      }),
    };

    const origBitmap = Object.getOwnPropertyDescriptor(globalThis, "createImageBitmap");
    const origDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
    Object.defineProperty(globalThis, "createImageBitmap", { configurable: true, value: createBitmapSpy });
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: { createElement: () => fakeCanvas },
    });
    cleanup.push(() => {
      if (origBitmap) Object.defineProperty(globalThis, "createImageBitmap", origBitmap);
      else Reflect.deleteProperty(globalThis, "createImageBitmap");
      if (origDoc) Object.defineProperty(globalThis, "document", origDoc);
      else Reflect.deleteProperty(globalThis, "document");
    });

    const file = new File([new Uint8Array([0xff, 0xd8])], "photo.jpg", { type: "image/jpeg" });
    const decoded = await decodeImage(file, 768);

    expect(createBitmapSpy).toHaveBeenCalledWith(file, { imageOrientation: "from-image" });
    expect(decoded.width).toBe(768);
    expect(decoded.height).toBe(384);
    expect(decoded.rgba.length).toBe(768 * 384 * 4);
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(fakeCanvas.width).toBe(0);
    expect(fakeCanvas.height).toBe(0);
  });

  it("rejects decompression-bomb images (> 100 MP) even when createImageBitmap succeeds", async () => {
    const closeSpy = vi.fn();
    const origBitmap = Object.getOwnPropertyDescriptor(globalThis, "createImageBitmap");
    const origDoc = Object.getOwnPropertyDescriptor(globalThis, "document");
    Object.defineProperty(globalThis, "createImageBitmap", {
      configurable: true,
      value: async () => ({ width: 20_000, height: 10_000, close: closeSpy }),
    });
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: { createElement: () => ({ width: 0, height: 0, getContext: () => null }) },
    });
    cleanup.push(() => {
      if (origBitmap) Object.defineProperty(globalThis, "createImageBitmap", origBitmap);
      else Reflect.deleteProperty(globalThis, "createImageBitmap");
      if (origDoc) Object.defineProperty(globalThis, "document", origDoc);
      else Reflect.deleteProperty(globalThis, "document");
    });

    const file = new File([new Uint8Array([1, 2])], "huge.png", { type: "image/png" });
    await expect(decodeImage(file)).rejects.toThrow("resolution too large");
    expect(closeSpy).toHaveBeenCalledTimes(1);
  });
});
