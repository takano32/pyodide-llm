/**
 * Contract tests for multimodal attachment UX (T922.3):
 * - multi-image queue add / reorder / delete / clear
 * - patch token budget estimation (matching Python engine/mmproj.py)
 * - JPEG EXIF orientation parsing & downscale dimensions
 * - invalid MIME & oversized file rejection and safe recovery
 */

import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadLocaleCatalog, t } from "../../src/page/i18n.ts";

// Minimal DOM mock so src/page/image.ts can be imported in Node.
class MockEl {
  hidden = true;
  value = "";
  files: unknown = null;
  textContent = "";
  innerHTML = "";
  className = "";
  onchange: unknown = null;
  onclick: unknown = null;
  children: MockEl[] = [];
  classList = {
    add() {},
    remove() {},
  };
  addEventListener() {}
  appendChild(child: MockEl) {
    this.children.push(child);
    return child;
  }
  replaceChildren(...nodes: MockEl[]) {
    this.children = [...nodes];
  }
}

for (const name of [
  "HTMLButtonElement",
  "HTMLElement",
  "HTMLInputElement",
  "HTMLProgressElement",
  "HTMLSelectElement",
  "HTMLTextAreaElement",
]) {
  (globalThis as Record<string, unknown>)[name] = MockEl;
}

const byId: Record<string, MockEl> = {};
(globalThis as Record<string, unknown>).document = {
  getElementById(id: string) {
    if (!byId[id]) byId[id] = new MockEl();
    return byId[id];
  },
  querySelector() {
    return null;
  },
  createElement() {
    return new MockEl();
  },
  addEventListener() {},
};

const {
  MAX_ATTACHMENTS,
  MAX_IMAGE_FILE_BYTES,
  addAttachmentFiles,
  clearImage,
  computeExifResizeDimensions,
  estimateImagePatchBudget,
  getLastAttachmentError,
  getPendingAttachments,
  moveAttachment,
  parseJpegExifOrientation,
  removeAttachmentAt,
  decodeImage,
  isHeicFile,
  mediaAsked,
  showVision,
  validateAttachmentFile,
} = await import("../../src/page/image.ts");

function makeMockFile(name: string, type: string, size: number): File {
  const f = new File([new Uint8Array(Math.min(size, 16))], name, { type });
  if (size > 16) {
    Object.defineProperty(f, "size", { value: size });
  }
  return f;
}

// 1. Patch budget matches Python engine/mmproj.py
const b768 = estimateImagePatchBudget(768, 768);
assert.equal(b768.resizedWidth, 768);
assert.equal(b768.resizedHeight, 768);
assert.equal(b768.gridH, 48);
assert.equal(b768.gridW, 48);
assert.equal(b768.tokens, 576);

const iphone = estimateImagePatchBudget(4032, 3024, { maxSize: 768 });
assert.equal(iphone.resizedWidth, 768);
assert.equal(iphone.resizedHeight, 576);
assert.equal(iphone.tokens, (768 / 32) * (576 / 32));

// 2. EXIF orientation parser & resize dimensions
const exif6 = new Uint8Array([
  0xff, 0xd8, // SOI
  0xff, 0xe1, 0x00, 0x22, // APP1 length 34
  0x45, 0x78, 0x69, 0x66, 0x00, 0x00, // Exif\0\0
  0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, // II, 42, IFD offset 8
  0x01, 0x00, // 1 entry
  0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, // Orientation = 6
  0x00, 0x00, 0x00, 0x00,
  0xff, 0xd9,
]);
assert.equal(parseJpegExifOrientation(exif6), 6);
assert.equal(parseJpegExifOrientation(new Uint8Array([0x89, 0x50, 0x4e, 0x47])), 1);

const dims = computeExifResizeDimensions(4032, 3024, 6, 768);
assert.equal(dims.swapped, true);
assert.equal(dims.height, 768);
assert.equal(dims.width, 576);

// 3. Multi-image add, reorder, delete, and clear (T922.1.3)
clearImage();
const f1 = makeMockFile("first.png", "image/png", 1024);
const f2 = makeMockFile("second.jpg", "image/jpeg", 2048);
const f3 = makeMockFile("third.webp", "image/webp", 3072);

const resAdd = addAttachmentFiles([f1, f2, f3]);
assert.equal(resAdd.added, 3);
assert.deepEqual(resAdd.errors, []);
assert.deepEqual(
  getPendingAttachments().map((f) => f.name),
  ["first.png", "second.jpg", "third.webp"],
);

moveAttachment(2, 0);
assert.deepEqual(
  getPendingAttachments().map((f) => f.name),
  ["third.webp", "first.png", "second.jpg"],
);

removeAttachmentAt(1);
assert.deepEqual(
  getPendingAttachments().map((f) => f.name),
  ["third.webp", "second.jpg"],
);

// 4. Unsupported format, oversized file, and max attachment limit rejection + recovery (T922.2.3)
assert.equal(validateAttachmentFile({ name: "doc.pdf", type: "application/pdf", size: 100 }).ok, false);
assert.equal(
  validateAttachmentFile({ name: "huge.png", type: "image/png", size: MAX_IMAGE_FILE_BYTES + 1 }).ok,
  false,
);

const badRes = addAttachmentFiles([
  makeMockFile("bad.exe", "application/octet-stream", 500),
  makeMockFile("huge.jpg", "image/jpeg", MAX_IMAGE_FILE_BYTES + 1024),
]);
assert.equal(badRes.added, 0);
assert.equal(badRes.errors.length, 2);
assert.ok(getLastAttachmentError().includes("Unsupported file format"));
// Existing valid attachments remain intact
assert.equal(getPendingAttachments().length, 2);

// Clear recovers cleanly
clearImage();
assert.equal(getPendingAttachments().length, 0);
assert.equal(getLastAttachmentError(), "");

// Max attachment ceiling enforced
const many = Array.from({ length: MAX_ATTACHMENTS + 2 }, (_, i) =>
  makeMockFile(`img${i}.png`, "image/png", 100),
);
const maxRes = addAttachmentFiles(many);
assert.equal(maxRes.added, MAX_ATTACHMENTS);
assert.equal(maxRes.errors.length, 1);

// 5. Required DOM hooks in index.html
const html = readFileSync("index.html", "utf-8");
for (const id of ["vision", "image-file", "image-budget", "image-error", "image-previews"]) {
  assert.ok(html.includes(`id="${id}"`), `Missing #${id} in index.html`);
}
assert.ok(html.includes('id="image-file"') && html.includes("multiple"), "#image-file must support multiple");


// 6. T1232: HEIC/HEIF detection + actionable conversion guidance
assert.equal(isHeicFile({ name: "IMG_0001.HEIC", type: "image/heic" }), true);
assert.equal(isHeicFile({ name: "photo.heif", type: "" }), true);
assert.equal(isHeicFile({ name: "photo.jpg", type: "image/jpeg" }), false);
const heicVal = validateAttachmentFile({ name: "IMG_0001.HEIC", type: "image/heic", size: 2_000_000 });
assert.equal(heicVal.ok, false);
if (!heicVal.ok) assert.ok(heicVal.error.includes("HEIC/HEIF") && heicVal.error.includes("JPEG or PNG"));

// 7. T1232: 12MP & 50MP EXIF-rotated photos downscale to <= 768px with bounded RGBA peak memory
for (const [w, h, orient] of [
  [4032, 3024, 6], // iPhone 12MP portrait EXIF 6
  [8160, 6120, 8], // Android 50MP portrait EXIF 8
  [8160, 6120, 3], // Android 50MP upside-down EXIF 3
] as const) {
  const d = computeExifResizeDimensions(w, h, orient, 768);
  assert.ok(d.width <= 768 && d.height <= 768, `exceeded 768px: ${d.width}x${d.height}`);
  const rgbaBytes = d.width * d.height * 4;
  assert.ok(rgbaBytes <= 768 * 768 * 4, `peak canvas buffer too large: ${rgbaBytes}`);
}

// 8. T1232: createImageBitmap fast path releases bitmap.close() and zeroes canvas backing store
let bitmapClosed = false;
let lastCanvas: { width: number; height: number } | null = null;
const origCreateElement = (globalThis as Record<string, unknown>).document as { createElement: (tag: string) => unknown };
const savedCreate = origCreateElement.createElement;
origCreateElement.createElement = (tag: string) => {
  if (tag === "canvas") {
    const c = {
      width: 0,
      height: 0,
      getContext() {
        return {
          drawImage() {},
          getImageData(_x: number, _y: number, cw: number, ch: number) {
            return { data: new Uint8ClampedArray(cw * ch * 4) };
          },
        };
      },
    };
    lastCanvas = c;
    return c;
  }
  return savedCreate(tag);
};
(globalThis as Record<string, unknown>).createImageBitmap = async () => ({
  width: 8160,
  height: 6120,
  close() {
    bitmapClosed = true;
  },
});
const decoded50mp = await decodeImage(makeMockFile("50mp.jpg", "image/jpeg", 4_000_000));
assert.equal(decoded50mp.width, 768);
assert.equal(decoded50mp.height, 576);
assert.equal(decoded50mp.rgba.byteLength, 768 * 576 * 4);
assert.equal(bitmapClosed, true, "bitmap.close() must be called to release mobile memory");
assert.ok(lastCanvas && lastCanvas.width === 0 && lastCanvas.height === 0, "canvas backing store must be zeroed");

// 9. T1232: >100MP decompression bomb rejected before canvas allocation
(globalThis as Record<string, unknown>).createImageBitmap = async () => ({
  width: 12000,
  height: 10000,
  close() {},
});
await assert.rejects(
  () => decodeImage(makeMockFile("bomb.png", "image/png", 1024)),
  /resolution too large/,
);
delete (globalThis as Record<string, unknown>).createImageBitmap;
origCreateElement.createElement = savedCreate;


// 10. T1234: text-only model hides #vision, clears pending attachments, and mediaAsked returns {}
clearImage();
addAttachmentFiles([makeMockFile("keep.png", "image/png", 512)]);
assert.equal(getPendingAttachments().length, 1);
const visionModel = { id: "v", name: "V", hf: { repo: "o/v", mmproj: "mmproj.gguf" } } as unknown as Parameters<typeof showVision>[0];
const textOnlyModel = { id: "t", name: "T", hf: { repo: "o/t" } } as unknown as Parameters<typeof showVision>[0];
showVision(visionModel);
assert.equal(byId["vision"]?.hidden, false);
assert.equal(getPendingAttachments().length, 1);
showVision(textOnlyModel);
assert.equal(byId["vision"]?.hidden, true);
assert.equal(getPendingAttachments().length, 0);
addAttachmentFiles([makeMockFile("ignored.png", "image/png", 512)]);
const emptyMedia = await mediaAsked(textOnlyModel);
assert.deepEqual(emptyMedia, {});
clearImage();


// 8. T2034: EN/JA image attachment i18n parity, keyboard-focusable input, and mobile CSS contract
await loadLocaleCatalog("ja");
const imageKeys = [
  "image.clearAllAria",
  "image.previewsAria",
  "image.budget",
  "image.moveEarlier",
  "image.moveLater",
  "image.remove",
  "image.fileCount",
  "image.maxAttachments",
] as const;
for (const key of imageKeys) {
  const enVal = t(key, { tokens: 576, mb: "2.3", name: "a.png", count: 2, names: "a.png, b.png", max: 4 }, "en");
  const jaVal = t(key, { tokens: 576, mb: "2.3", name: "a.png", count: 2, names: "a.png, b.png", max: 4 }, "ja");
  assert.ok(enVal.length > 0 && jaVal.length > 0, `Empty image i18n string for ${key}`);
  assert.notEqual(enVal, jaVal, `Untranslated Japanese image string for ${key}`);
  assert.ok(!enVal.includes("{") && !jaVal.includes("{"), `Uninterpolated image placeholder for ${key}`);
}
assert.ok(html.includes('id="image-file" class="transfer-file-input"'), "#image-file must use keyboard-focusable .transfer-file-input");
assert.ok(html.includes('data-i18n-aria="image.clearAllAria"'), "Missing data-i18n-aria on #image-clear");
assert.ok(html.includes('data-i18n-aria="image.previewsAria"'), "Missing data-i18n-aria on #image-previews");
const chatCss = readProductionChatCssBundle();
assert.ok(chatCss.includes(".image-btn:focus-within"), "Missing focus-within ring for .image-btn");
assert.ok(chatCss.includes(".image-thumb-actions button"), "Missing mobile touch sizing for .image-thumb-actions button");

console.log("multimodal-ux-check: ok");
