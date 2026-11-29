// src/page/image.ts (T284): optional image attachment bar above the composer for multimodal models (entries whose
// hf.mmproj names a vision tower GGUF, e.g. Ternary Bonsai 2 27B). Hidden for text-only models.
import { $ } from "./dom.ts";
import type { Model } from "./model.ts";
import type { ImageInput } from "../runtime/contracts/messages.ts";

const MAX_IMAGE_SIDE = 768;

const bar = $("vision");
const input = $("image-file") as HTMLInputElement;
const label = $("image-name");
const clear = $("image-clear") as HTMLButtonElement;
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

/** Show the image attachment bar only for models that declare an mmproj vision tower. */
export function showVision(current: Model) {
  const hasVision = Boolean("hf" in current && current.hf && "mmproj" in current.hf && current.hf.mmproj);
  bar.hidden = !hasVision;
  if (!hasVision) clearImage();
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

/** Decode and consume the currently attached image for the active multimodal model, or undefined if none. */
export async function imageAsked(current: Model): Promise<ImageInput | undefined> {
  const mmproj = "hf" in current && current.hf && "mmproj" in current.hf ? current.hf.mmproj : undefined;
  if (!pending || !mmproj) return undefined;
  const file = pending;
  clearImage();
  const { rgba, width, height } = await decodeImage(file);
  return { rgba, width, height, mmproj };
}
