// src/page/dom.ts (T355): the elements of the model page (src/pages/index.astro) that its script's parts share, and
// what is decided once about the markup as the script starts.

import { computePromptHeight } from "./mobile-ui.ts";

export const $ = (id: string): HTMLElement => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el;
};
export function $el<T extends HTMLElement>(id: string, kind: { new (): T }): T {
  const el = $(id);
  if (!(el instanceof kind)) throw new Error(`Element #${id} is not ${kind.name}`);
  return el;
}
export const chat = $("chat"), select = $el("model", HTMLSelectElement), prompt = $el("prompt", HTMLTextAreaElement);
export const run = $el("run", HTMLButtonElement), status = $("status"), statusText = $("status-text"), progress = $el("progress", HTMLProgressElement);
export const files = $el("files", HTMLInputElement);
export const cancelLoad = $("cancel-load");

// the text field is as tall as its text
export function fit() {
  prompt.style.height = "auto";
  const maxHeightPx = typeof window !== "undefined" && typeof window.getComputedStyle === "function" ? Number.parseFloat(window.getComputedStyle(prompt).maxHeight) : Number.NaN;
  const { heightPx, scrollable } = computePromptHeight(prompt.scrollHeight, maxHeightPx);
  prompt.style.height = `${heightPx}px`;
  prompt.style.overflowY = scrollable ? "auto" : "hidden";
}

// the ribbon or the corner, whichever the dice say
document.querySelector(Math.random() < 0.5 ? ".ribbon" : ".github-corner")?.removeAttribute("hidden");

// The intro is written twice; a phone has no room for both. Japanese for a browser set to Japanese, English for
// everyone else.
const intro = document.querySelector<HTMLElement>(".intro"); if (intro) intro.dataset.language = navigator.language.startsWith("ja") ? "ja" : "en";
