import { errorMessage } from "../runtime/failure.ts";
import { buildCacheClearConfirmation, inspectStorage } from "./persistence.ts";
// src/page/list.ts (T355): the list of models in the select, and what this browser kept of them.
import { asksBefore } from "../models/memory.ts";
import { CATALOG_GROUPS, CATALOG_INDEX, loadCatalogEntriesAsync } from "../models/catalog-index.ts";
import type { Remote } from "../models/builders.ts";
import { $, select } from "./dom.ts";
import { fromUrl, weighed } from "./address.ts";
import { remember } from "./remembered.ts";
import { type Model, type Unlisted, model } from "./model.ts";
import { forget, keptModels, listPartials, opfsOpens, outdated, serves } from "../runtime/kept.ts";
import { OTHER, keptOf } from "./choosing.ts";
import { OTHER_REPOSITORY, keptWithBlocks } from "./repository.ts";
import { keptModelIds } from "./store.ts";

// What the worker kept of its conversions (src/runtime/kept.ts: the origin private file system, or the Cache API): the
// select says which models need no download any more, and About lists them with a way to delete them.
// (T367.3: linked into the page's own script. A store that cannot be listed is one that kept nothing.)
// (T380.2: one that cannot be listed says so on the console, and shows as before)
const listed = () => keptModels().catch((error): Awaited<ReturnType<typeof keptModels>> => {
  console.warn(`kept: what this browser kept could not be listed (${String(error)}): shown as nothing kept`);
  return [];
});
// T490: what was kept, deleted: whether it went. One that cannot be deleted says so on the console, and the list is
// drawn again as it is (an unhandled rejection left it as it was before the press)
const forgotten = (one: Parameters<typeof forget>[0]) => forget(one).then(() => true, (error) => {
  console.warn(`kept: ${one.name} could not be deleted (${String(error)}): it is still kept`);
  return false;
});
/** T643.5: the ids of the list's entries this browser kept as they would be loaded now (showKept() sets it): what
 * choose.ts reads, and not the select's words */
export let keptEntries: ReadonlySet<string> = new Set();
/** T525: whether this visit can probably keep a conversion (kept/opfs.ts's opfsOpens(); yes until it says): where
 * not, the memory warning counts a table of every layer's inputs that the worker would read from it (Gemma 4's) */
export let keepsHere = true;
void opfsOpens().then((opens) => { keepsHere = opens; });
// T508: two GGUFs of the same unlisted repository share manifest.name; show the GGUF file name beside it
export function keptLabel(one: { name: string; manifest: { id: string; name: string; repo?: string; revision?: string } }) {
  if (one.manifest.id === "local" && one.manifest.repo && one.manifest.revision) {
    const decoded = decodeURIComponent(one.name);
    const prefix = `${one.manifest.repo}@${one.manifest.revision}/`;
    if (decoded.startsWith(prefix)) {
      const file = decoded.slice(prefix.length).split(":")[0];
      if (file.toLowerCase().endsWith(".gguf")) return `${one.manifest.name} · ${file}`;
    }
  }
  return one.manifest.name;
}
export async function showKept() {
  let models = await listed();
  // T116: what an older converter kept is never used again, so it goes (the worker deletes it too when it looks)
  for (const one of models.filter((one) => outdated(one))) await forgotten(one);
  models = models.filter((one) => !outdated(one));
  // kept as it would be loaded now: under its bits (?bits=, or either the worker may choose), by this converter
  const catalogModels = models.length > 0 ? await loadCatalogEntriesAsync() : [];
  keptEntries = models.length > 0 ? keptOf(models, catalogModels.filter((entry): entry is Remote => !!entry.hf).map((entry) => weighed(entry))) : new Set();
  keptModelIds.value = keptEntries;
  if (keptEntries.size > 0) populateAllHfModelOptions();
  for (const option of select.querySelectorAll("option")) {
    const entry = catalogIndexById.get(option.value);
    if (entry?.group === "hf") {
      const desired = `${entry.name} — ${entry.note}${keptEntries.has(entry.id) ? " · kept in this browser" : ""}`;
      if (option.textContent !== desired) option.textContent = desired;
    }
  }
  const partials = await listPartials().catch((error): Awaited<ReturnType<typeof listPartials>> => {
    console.warn(`kept: partial conversions could not be listed (${String(error)}): shown as none`);
    return [];
  });
  const hasKept = models.length > 0 || partials.length > 0;
  $("kept").hidden = !hasKept;
  $("kept-clear-all").hidden = !hasKept;
  const totalBytes = models.reduce((sum, one) => sum + one.manifest.bytes, 0) +
    partials.reduce((sum, one) => sum + one.progress.bytes, 0);
  const estimate = await navigator.storage?.estimate?.().catch((error) => {
    console.warn(`storage.estimate() unavailable (${errorMessage(error)})`);
    return undefined;
  });
  const summary = hasKept ? await inspectStorage(totalBytes, navigator.storage, estimate) : undefined;
  $("kept-total").textContent = summary ? summary.label : "";
  $("kept-list").textContent = "";
  for (const one of models) {
    const label = keptLabel(one);
    const item = document.createElement("li");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "delete";
    remove.setAttribute("aria-label", `Delete ${label}`);
    remove.onclick = async () => {
      // (its review: where it is still kept, the model is not remembered as one kept no more. T649.5: nor where
      // the model open is the other entry of the same conversion, shares: either form's conversion is both's)
      if ((await forgotten(one)) && (("shares" in model ? model.shares : undefined) ?? [model.id]).includes(one.manifest.id)) {
        remember(model, false);
      }
      showKept();
    };
    item.append(`${label} (${(one.manifest.bytes / 1e6).toFixed(0)} MB) `, remove);
    $("kept-list").append(item);
  }
  for (const one of partials) {
    const pct = Math.min(99, Math.round((one.progress.done / one.progress.total) * 100));
    const item = document.createElement("li");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "delete";
    remove.setAttribute("aria-label", `Delete partial ${one.progress.name}`);
    remove.onclick = async () => {
      await forgotten({ name: one.name, where: one.where });
      showKept();
    };
    item.append(`${one.progress.name} (partial, ${pct}% · ${(one.progress.bytes / 1e6).toFixed(0)} MB) `, remove);
    $("kept-list").append(item);
  }
  void updateStorageBanner(false, undefined, estimate, hasKept);
}

/** T893.2.1: Remove all kept conversions and partial downloads from browser storage. */
export async function clearAllKept(): Promise<number> {
  const models = await listed();
  const partials = await listPartials().catch((error) => {
    console.warn(`listPartials() failed (${errorMessage(error)})`);
    return [];
  });
  let removed = 0;
  for (const one of models) {
    if (await forgotten(one)) {
      removed += 1;
      if ((("shares" in model ? model.shares : undefined) ?? [model.id]).includes(one.manifest.id)) {
        remember(model, false);
      }
    }
  }
  for (const one of partials) {
    if (await forgotten({ name: one.name, where: one.where })) removed += 1;
  }
  await showKept();
  return removed;
}

/** T1318: Remove only incomplete/temporary partial downloads and immediately refresh quota. */
export async function clearPartialKept(): Promise<number> {
  const partials = await listPartials().catch((error) => {
    console.warn(`listPartials() failed (${errorMessage(error)})`);
    return [];
  });
  let removed = 0;
  for (const one of partials) {
    if (await forgotten({ name: one.name, where: one.where })) removed += 1;
  }
  await showKept();
  return removed;
}

const LOW_SPACE_BYTES = 512 * 1024 * 1024;
let retryStorageHandler: (() => void) | undefined;

/** T893.2.2: Show inline OPFS/storage pressure banner with cache cleanup and retry actions. */
export async function updateStorageBanner(
  forceLowSpace = false,
  onRetry?: () => void,
  cachedEstimate?: StorageEstimate,
  hasKeptOverride?: boolean,
) {
  if (onRetry) retryStorageHandler = onRetry;
  const banner = $("storage-banner");
  const estimate = cachedEstimate ?? await navigator.storage?.estimate?.().catch((error) => {
    console.warn(`storage.estimate() unavailable (${errorMessage(error)})`);
    return undefined;
  });
  const quota = estimate?.quota ?? 0;
  const usage = estimate?.usage ?? 0;
  const free = quota > 0 ? Math.max(0, quota - usage) : undefined;
  const lowSpace = forceLowSpace || (free !== undefined && (free < LOW_SPACE_BYTES || usage / quota >= 0.9) && (hasKeptOverride ?? keptEntries.size > 0));
  banner.hidden = !lowSpace;
  if (!lowSpace) return;
  const freeMb = free !== undefined ? `${Math.round(free / 1e6)} MB` : "unknown";
  $("storage-banner-text").textContent = `ストレージ空き容量が不足しています（残り約 ${freeMb}）。不要な保存済みモデルを削除してから再試行してください。`;
}

$("kept-clear-all").onclick = async () => {
  const models = await listed();
  const partials = await listPartials().catch((error) => {
    console.warn(`listPartials() failed (${errorMessage(error)})`);
    return [];
  });
  const dialog = buildCacheClearConfirmation("all", {
    modelCount: models.length,
    tempCount: partials.length,
    modelBytes: models.reduce((sum, m) => sum + m.manifest.bytes, 0),
    tempBytes: partials.reduce((sum, p) => sum + p.progress.bytes, 0),
  });
  if (!globalThis.confirm?.(dialog.message)) return;
  await clearAllKept();
};
$("storage-banner-clear").onclick = async () => {
  await clearAllKept();
  $("storage-banner").hidden = true;
};
$("storage-banner-retry").onclick = () => {
  $("storage-banner").hidden = true;
  retryStorageHandler?.();
};
// T116: a remembered model that would be fetched anew starts unasked only because it was kept (remembered()): it
// must still be kept as it would be loaded now (its bits, this converter), or the default starts instead
export async function deleteKeptModel(entry: Remote | Unlisted): Promise<boolean> {
  const target = weighed(entry);
  const models = await listed();
  let deleted = false;
  for (const one of models) {
    if (!serves(one, target)) continue;
    if (await forgotten(one)) {
      deleted = true;
      if ((("shares" in model ? model.shares : undefined) ?? [model.id]).includes(one.manifest.id)) {
        remember(model, false);
      }
    }
  }
  await showKept();
  return deleted;
}
export async function stillKept(entry: Model) {
  if (!asksBefore(entry)) return true;
  const models = await listed();
  // (T643.1: a model of more than UNASKED_BYTES to fetch is one of Hugging Face: of the list, or of a repository nobody listed)
  const isDownloadable = (m: Model): m is Remote | Unlisted => asksBefore(m);
  if (!isDownloadable(entry)) return true;
  return models.some((one) => serves(one, weighed(entry)));
}

/** T505.4's review: a model of an address whose repository could not be listed, as this browser kept it (repository.ts's
 * keptWithBlocks()) */
export async function keptAsBlocks(entry: Unlisted) {
  return keptWithBlocks(entry, await listed());
}

const catalogIndexById = new Map(CATALOG_INDEX.models.map((entry) => [entry.id, entry]));

// T3164.2.2: Populate initial <select id="model"> with site/original/active options only (~15 nodes)
// and defer the remaining ~2,140 Hugging Face <option> elements until interaction or post-load settle
// so initial layout avoids measuring 2,154 option strings synchronously.
let hfGroupEl: HTMLOptGroupElement | null = null;
let otherOptionEl: HTMLOptionElement | null = null;
let allHfOptionsPopulated = false;
const initialHfIds = new Set<string>();

export function populateAllHfModelOptions(): void {
  if (allHfOptionsPopulated || !hfGroupEl) return;
  allHfOptionsPopulated = true;
  const frag = document.createDocumentFragment();
  for (const entry of CATALOG_INDEX.models) {
    if (entry.group !== "hf" || initialHfIds.has(entry.id)) continue;
    const suffix = keptEntries.has(entry.id) ? " · kept in this browser" : "";
    frag.append(new Option(`${entry.name} — ${entry.note}${suffix}`, entry.id));
  }
  if (otherOptionEl && otherOptionEl.parentNode === hfGroupEl) {
    hfGroupEl.insertBefore(frag, otherOptionEl);
  } else {
    hfGroupEl.append(frag);
  }
}

// three groups: what the site was built with, the unquantized originals, and what comes from Hugging Face
for (const [group, label] of Object.entries(CATALOG_GROUPS)) {
  const options = document.createElement("optgroup");
  options.label = label;
  if (group === "hf") {
    hfGroupEl = options;
    const activeEntry = catalogIndexById.get(model.id);
    if (activeEntry?.group === "hf") {
      initialHfIds.add(activeEntry.id);
      options.append(new Option(`${activeEntry.name} — ${activeEntry.note}`, activeEntry.id));
    }
    otherOptionEl = new Option(OTHER_REPOSITORY, OTHER);  // T88, T309
    options.append(otherOptionEl);
  } else {
    for (const { id, name, note } of CATALOG_INDEX.models) {
      if (entryGroupMatches(group, id)) {
        options.append(new Option(`${name} — ${note}`, id));
      }
    }
  }
  select.append(options);
}
function entryGroupMatches(group: string, id: string): boolean {
  return catalogIndexById.get(id)?.group === group;
}
select.addEventListener("pointerdown", populateAllHfModelOptions, { once: true, passive: true });
select.addEventListener("focus", populateAllHfModelOptions, { once: true });
select.addEventListener("keydown", populateAllHfModelOptions, { once: true, passive: true });
showKept();
if (fromUrl) {
  select.add(new Option(`${fromUrl.name} — ${fromUrl.note}`, "local"));
}
