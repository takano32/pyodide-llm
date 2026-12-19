import { activeModelId } from "./store.ts";
// src/page/first.ts (T474, out of src/pages/index.astro's script, where tsc did not read it): the first load of the
// page, which index.astro names last, after every other part has run. A model chosen while this looks (the one kept
// gone, the repository of ?hf= looked at) has started the worker itself, and wins: the review of T116.
import { DEFAULT_INDEX_MODEL, loadModelEntryAsync } from "../models/catalog-index.ts";
import { parameters, weighed } from "./address.ts";
import { gpuFor, recalled, remember, threadsFor } from "./remembered.ts";
import { loads, model, opensWith } from "./model.ts";
import { stillKept } from "./list.ts";
import { show } from "./settings.ts";
import { loadingAwake, root, worker } from "./receiver.ts";
import { urlLooked } from "./choose.ts";
import type { ToWorker } from "../runtime/contracts/messages.ts";

const bootOpeningModel = async (): Promise<void> => {
  // T3155.2.1: Hydrate the opening catalog model's full recipe from the lazy recipes.json chunk.
  if (model.id !== "local") {
    const hydrated = await loadModelEntryAsync(model.id);
    if (hydrated && opensWith(hydrated)) {
      show(model);
    }
  }
  if (recalled !== undefined && model.id === recalled.id && !(await stillKept(model))) {
    const fallback = (await loadModelEntryAsync(DEFAULT_INDEX_MODEL.id)) ?? DEFAULT_INDEX_MODEL;
    if (opensWith(fallback)) {
      remember(undefined);
      show(model);
    }
  }
  // (T505.3: a repository of ?hf= is looked at for the file that is its model, where the URL names none)
  if (await urlLooked() && loads === 1) {
    loadingAwake.start();
    worker.postMessage({ type: "init", root, search: location.search, model: weighed(model), load: loads, threads: threadsFor(model), gpu: gpuFor(model) } satisfies ToWorker);
  }
};
// T3164.2.1: Start heavy recipe hydration (1.78 MB) and worker boot immediately when URL query params are set,
// otherwise yield until first user interaction or post-load settle so initial paint/TTI stays free of long tasks.
let openingBootStarted = false;
let openingBootTimer: ReturnType<typeof setTimeout> | undefined;
const startOpeningBoot = (): void => {
  if (openingBootStarted) return;
  openingBootStarted = true;
  if (openingBootTimer !== undefined) {
    clearTimeout(openingBootTimer);
    openingBootTimer = undefined;
  }
  void bootOpeningModel();
};
const scheduleOpeningBoot = (): void => {
  const hasQuery = parameters.get("model") !== null || parameters.get("hf") !== null || parameters.get("bench") !== null || parameters.get("checkpoint") !== null;
  if (hasQuery) {
    startOpeningBoot();
    return;
  }
  openingBootTimer = setTimeout(startOpeningBoot, 4000);
  if (typeof window !== "undefined") {
    window.addEventListener("pagehide", () => { if (openingBootTimer !== undefined) clearTimeout(openingBootTimer); }, { once: true });
  }
};
if (typeof window !== "undefined") {
  window.addEventListener("pointerdown", startOpeningBoot, { once: true, passive: true });
  window.addEventListener("keydown", startOpeningBoot, { once: true, passive: true });
  window.addEventListener("focusin", startOpeningBoot, { once: true, passive: true });
  if (typeof document !== "undefined" && document.readyState !== "complete") {
    window.addEventListener("load", scheduleOpeningBoot, { once: true });
  } else {
    scheduleOpeningBoot();
  }
} else {
  scheduleOpeningBoot();
}

activeModelId.value = model.id;
