// src/page/choose.ts (T355): choosing a model: the select, the files of the visitor's own disk, the sheet that asks
// for a repository of Hugging Face, the buttons of the intro. Each sets the select and ends in chooseSelected(), which
// asks what is to be asked and tells the worker (T643.10: what is decided is choosing.ts's, which Node imports).
import { asksBefore } from "../models.ts";
import { $el, $, cancelLoad, files, progress, run, select, statusText } from "./dom.ts";
import { FILE, fromUrl, hfEntry, weighed } from "./address.ts";
import { looked, unlisted, unnamed } from "./repository.ts";
import { addressOf } from "./parameters.ts";
import { gpuFor, threadsFor } from "./remembered.ts";
import { type Model, type Unlisted, chose, loads, model, opensWith } from "./model.ts";
import { keepsHere, keptAsBlocks, keptEntries, stillKept } from "./list.ts";
import { show } from "./settings.ts";
import { message, showStatus } from "./draw.ts";
import { loadingAwake, root, worker } from "./receiver.ts";
import { isLocalConverted, openHuggingFace, openLegacy } from "./folder.ts";
import { OTHER, type NetworkConnectionLike, askedFirst, chosenOf, sheetSays, shownForOther } from "./choosing.ts";
import type { ToWorker } from "../runtime/contracts/messages.ts";
import { errorMessage } from "../runtime/failure.ts";
import { offlineUncachedMessage } from "./offline.ts";
import { activeModelId, isOffline } from "./store.ts";

// A model of the visitor's own disk, from the folder button or dropped on the page (folder.ts makes it: what Hugging
// Face publishes, or a checkpoint of llama2.c's format and its tokenizer.bin).
let local: Model | undefined = fromUrl;
async function open(chosen: File[]) {
  if (isLocalConverted(chosen)) {
    let opened: Model;
    try {
      opened = await openHuggingFace(chosen);
    } catch (error) {
      message("model error", errorMessage(error));
      return;
    }
    return showLocal(opened);
  }
  let opened: Model | undefined;
  try {
    opened = await openLegacy(chosen, confirm);
    if (!opened) {
      return;
    }
  } catch (error) {
    message("model error", errorMessage(error));
    return;
  }
  showLocal(opened);
}
let repoLookupId = 0;
function showLocal(candidate: Model) {
  // (T470: not while an answer is written, which keeps the select from a choice: the repository's sheet stays open
  // beside it, and its address may come back after that began)
  if (select.disabled) return;
  const previousLocal = local;
  const previousOption = select.querySelector<HTMLOptionElement>('option[value="local"]');
  local = candidate;
  // the select shows what is running: one entry for the local model, replaced by the next one
  previousOption?.remove();
  select.add(new Option(`${candidate.name} — ${candidate.note}`, "local"));
  select.value = "local";
  if (!chooseModel(chosenOf("local", local), keptEntries.has("local"))) {
    local = previousLocal;
    select.querySelector('option[value="local"]')?.remove();
    if (previousOption) select.add(previousOption);
    select.value = model.id;
    showStatus();
    return;
  }
}
files.onchange = () => {
  const chosen = [...(files.files ?? [])];
  // so that the same files can be chosen again
  files.value = "";
  if (chosen.length) {
    open(chosen);
  }
};
document.ondragover = (event) => event.preventDefault();
document.ondrop = (event) => {
  event.preventDefault();
  if (!files.disabled && event.dataTransfer?.files.length) {
    open([...event.dataTransfer.files]);
  }
};

for (const button of document.querySelectorAll<HTMLButtonElement>(".intro .choose")) {
  button.onclick = () => {
    const modelId = button.dataset.model;
    if (!select.disabled && modelId && select.value !== modelId) {
      select.value = modelId;
      select.dispatchEvent(new Event("change", { bubbles: true }));
    }
  };
}

// The URL names the model the page has, however it was chosen (parameters.ts's addressOf(): a reload or a shared link
// opens that model and no other)
function nameInUrl(current: Model) {
  history.replaceState(null, "", addressOf(current, location.href));
}

// T88: the last entry of the Hugging Face group asks which repository, in a sheet like the settings'
const repositorySheet = $("repository");
repositorySheet.addEventListener("beforetoggle", (event) => {
  if ("newState" in event && event.newState !== "open") {
    return;
  }
  const anchor = (document.getElementById("model-picker-trigger") ?? select).getBoundingClientRect();
  repositorySheet.style.left = `${Math.max(16, Math.min(anchor.left, innerWidth - 336))}px`;
  repositorySheet.style.top = `${anchor.bottom + 8}px`;
  repositorySheet.style.maxHeight = `${innerHeight - anchor.bottom - 24}px`;
});
repositorySheet.addEventListener("toggle", (event) => {
  if ("newState" in event && event.newState === "open") {
    $el("repository-name", HTMLInputElement).focus();
  }
});
// T505.3: the third field names the file that is the model, a GGUF; empty, the repository is looked at for one. What
// the field takes is what an address takes (the browser says so of anything else, in its own words)
const fileField = $el("repository-file", HTMLInputElement);
fileField.pattern = FILE.source;
$el("repository-form", HTMLFormElement).onsubmit = async (event) => {
  event.preventDefault();
  const field = $el("repository-name", HTMLInputElement), revisionField = $el("repository-revision", HTMLInputElement);
  const says = sheetSays(field.value, revisionField.value, fileField.value);
  // T119: the message goes on the field that is wrong, and goes away as that field is edited (on the name alone,
  // a wrong revision put right left the name marked, and the form would not open)
  if (says.wrong) {
    const at = says.wrong === "name" ? field : revisionField, words = says.words;
    at.setCustomValidity(words);
    at.reportValidity();
    at.oninput = () => at.setCustomValidity("");
    return;
  }
  // (T470: as the intro's buttons, nothing while an answer is written: the sheet stays as it is, to be sent after it)
  if (select.disabled) return;
  repositorySheet.hidePopover();
  const lookup = ++repoLookupId, startedLoad = loads;
  statusText.textContent = `Looking at the files of ${says.repository}…`;
  let entry: Unlisted;
  try {
    entry = await looked(hfEntry(says.repository, says.revision, { file: says.file }));
  } catch (error) {
    if (lookup === repoLookupId && loads === startedLoad) showStatus();
    message("model error", errorMessage(error));  // (a repository with nothing this page opens)
    return;
  }
  if (lookup !== repoLookupId || loads !== startedLoad) return;
  // a large GGUF is asked for before it is fetched, as a large model of the list is: not one this browser kept
  if (asksBefore(entry) && await stillKept(entry)) {
    entry = { ...entry, download: 0 };
  }
  if (lookup !== repoLookupId || loads !== startedLoad) return;
  if (select.disabled) { showStatus(); return; }
  showLocal(entry);  // the change of model writes the URL (nameInUrl), so that the link can be shared
};

/** T505.3: the repository the URL names (?hf=) with no file of it is looked at before its load: one without
 * safetensors is opened by the best GGUF it has, and the URL says which from then on. Whether the page may go on to
 * load its model: not where the repository has nothing this page opens, which is said. (A model chosen while this
 * looked has started its own load, and wins.) T505.4: one that names a GGUF (&file=, which the URL says once a GGUF
 * was taken) is looked at too: whether its model is too large as int8 is said by the sizes of the repository's files,
 * and such a one keeps the GGUF's blocks (repository.ts's settled()). */
export async function urlLooked() {
  const named = unlisted(fromUrl);
  if (!named || model !== named || !(unnamed(named) || /\.gguf$/.test(named.hf.weights))) return true;
  let entry: Unlisted;
  try {
    // (T505.4's review: not listed, a GGUF is as this browser kept it: with its blocks, where it did so)
    entry = await looked(named, fetch, keptAsBlocks);
  } catch (error) {
    if (loads === 1) {
      message("model error", errorMessage(error));
      statusText.textContent = `Could not load ${named.name}`;
    }
    return false;
  }
  if (entry === named || !opensWith(entry)) return true;
  local = entry;
  const localOpt = select.querySelector('option[value="local"]'); if (localOpt) localOpt.textContent = `${entry.name} — ${entry.note}`;
  nameInUrl(entry);
  show(entry);
  return true;
}

/** The select's entry, chosen: the sheet for the last one of the Hugging Face group, the model for any other. Each way
 * of choosing (the select, the intro's buttons, the disk's files, the sheet) sets the select and calls this. */
function chooseSelected() {
  if (select.value === OTHER) {
    select.value = shownForOther(model, !!select.querySelector('option[value="local"]'));
    repositorySheet.showPopover();
    return;
  }
  chooseModel(chosenOf(select.value, local), keptEntries.has(select.value));
}
/** A model chosen (`kept`: the browser kept it, and nothing is fetched): asked for first where choosing.ts says so,
 * then the page's model, its address, its settings, and the worker's load. */
function chooseModel(chosen: Model, kept: boolean): boolean {
  if (isOffline.value && !kept && chosen.id !== "local") {
    message("model error", offlineUncachedMessage(chosen.name, keptEntries.size));
    statusText.textContent = `Offline — ${chosen.name} is not cached`;
    select.value = model.id;
    return false;
  }
  const rawConn = "connection" in navigator ? Reflect.get(navigator, "connection") : undefined;
  const connection: NetworkConnectionLike | undefined =
    rawConn && typeof rawConn === "object"
      ? {
          saveData: Reflect.get(rawConn, "saveData") === true,
          effectiveType: typeof Reflect.get(rawConn, "effectiveType") === "string" ? String(Reflect.get(rawConn, "effectiveType")) : undefined,
          type: typeof Reflect.get(rawConn, "type") === "string" ? String(Reflect.get(rawConn, "type")) : undefined,
        }
      : undefined;
  const asked = askedFirst(weighed(chosen), kept, navigator.deviceMemory, keepsHere, connection);
  if (asked && !confirm(asked)) {
    select.value = model.id;
    return false;
  }
  const load = chose(chosen);
  activeModelId.value = chosen.id;
  statusText.textContent = `Loading ${chosen.name}...`;
  nameInUrl(model);
  show(model);
  run.disabled = true;
  progress.hidden = true;
  cancelLoad.hidden = true;
  // the timings of the previous load
  $("load").classList.remove("measured");
  $el("load", HTMLDetailsElement).open = false;
  // search: this may reach the worker before init does, while the page looks at what is kept (T116)
  loadingAwake.start();
  worker.postMessage({ type: "load", root, search: location.search, model: weighed(model), load, threads: threadsFor(model), gpu: gpuFor(model) } satisfies ToWorker);
  return true;
}
select.onchange = chooseSelected;
