// src/page/model.ts (T378.5): the model the page has, and how far its load has come. The owner of that: the other
// parts of the page's script read these by the names they import (a static import of src/ is a live binding), and say
// what happened to the functions below; none of them sets one. Nothing of a page is read here (no element, no address,
// no storage): Node imports this file as it is (tests/contracts/page-parts-check.ts).
import { DEFAULT_MODEL } from "../models.ts";
import type { Generation, MODELS, Remote } from "../models.ts";
import type { Hf, OfTwoFiles, OfTwoUrls } from "../runtime/contracts/messages.ts";
import type { Options } from "../runtime/contracts/python.ts";
import { activeModelId, statusMessage } from "./store.ts";

// T643.1: the kinds of model the page may have. An entry of the list (of this site or of Hugging Face); one of a
// repository nobody listed, of ?hf= or of the sheet (address.ts's hfEntry(): what it will fetch is said once the
// repository was looked at); a visitor's folder of a Hugging Face model (folder.ts's openHuggingFace()); two files of
// the visitor's disk, a llama2.c checkpoint and its tokenizer.bin (openLegacy()); the same at two URLs (?checkpoint=
// &tokenizer=, address.ts). What one kind has, the others say they have not (?: undefined), so that each is read by the
// same names
type Unread = { file?: undefined; tokenizerFile?: undefined; url?: undefined };
// (T653: an entry of the list may have an address, a checkpoint of Hugging Face's)
type UnreadListed = Omit<Unread, "url">;
// what a model of a visitor's files or a link has besides the worker's kind of it
type Made = { note: string; options: Options; generation: Generation; prompt: string; placeholder: string; template?: string; group?: undefined;
  download?: undefined; conversion?: undefined; weights?: undefined; converted?: undefined; loaded?: undefined; wide?: undefined;
  japanese?: undefined; thinks?: undefined; pfml?: undefined };
// (T643.17: none of them is in the list's order, so none says whether it writes Japanese)
type Unsorted = { japanese?: undefined };
export type Unlisted = Omit<Remote, "download" | "hf" | "japanese"> & Unread & Unsorted & { download?: number; hf: { repo: string; revision: string; weights: string; config: string } };
export type Folder = Omit<Remote, "download" | "hf" | "japanese"> & Unread & Unsorted & { download?: undefined; hf: Omit<Hf, "repo" | "revision"> & { repo?: undefined; revision?: undefined; files: File[]; weights: string } };
export type Model = (typeof MODELS[number] & UnreadListed) | Unlisted | Folder | (OfTwoFiles & Made) | (OfTwoUrls & Made & { tokenizerFile?: undefined });
/** T553: what the reports of a fetch say so far: when the first came and its bytes, when the last came and its bytes,
 * when the bytes last grew (ms of the page's clock), and the speed in bytes a second (none before two reports). */
export type Arriving = { began: number; first: number; at: number; bytes: number; moved: number; speed?: number };
// A first visit starts with the default (T511.6); opening.ts says what this visit opens with instead.
export let model: Model = DEFAULT_MODEL;
activeModelId.value = model.id;
// The model can be changed while one is loading: the worker cancels that download and starts the new one.
// loads numbers them, and the worker's reports carry the number.
export let loads = 1;
export let ready = false;
export let longest = 256; // the context of the model, known once it is ready
// the format of one turn the conversion read from the model's own chat_template, when there was one
export let fromTemplate: string | undefined = undefined;
// the status line of a ready model: how it runs, and (T148) what the GPU takes of its prompts now
export let readyLine: { backend: string; threads: number; pyodide: string } | undefined = undefined;
export let gpuNote: string | undefined = undefined;
export let benchmarking = false;  // the rounds are running: the run button stays off (the worker is busy loading)
// T439: the worker runs on a slower path because a file of this page's build is gone from the site (it was deployed
// again while the page was open). Of the page and not of a model: it holds for the rest of the visit
export let outdated = false;
// T553: what the worker's reports of this load say of its fetch so far, for the time it has left (remaining.ts)
export let arriving: Arriving | undefined = undefined;

/** The model the page opens with (the URL's, the one remembered). Once a model was chosen that one stays: false. */
export function opensWith(entry: Model) {
  if (loads !== 1) return false;
  model = entry;
  activeModelId.value = entry.id;
  return true;
}
/** A model was chosen: nothing of the one before it holds any more. Its load's number. */
export function chose(entry: Model) {
  model = entry;
  activeModelId.value = entry.id;
  statusMessage.value = `Loading ${entry.name}...`;
  ready = false;
  benchmarking = false;  // the worker cancels the benchmark's round for the new model, and never reports it
  readyLine = gpuNote = undefined;  // T148: the status line waits for the new model's
  arriving = undefined;
  // T470: and its context and format are the new model's, known once it is ready (the settings' longest steps said
  // the one before's till then)
  longest = 256;
  fromTemplate = undefined;
  loads += 1;
  return loads;
}
/** The worker's ready: the model takes prompts, as long as its context, in its own format, and runs like this. */
export function becameReady({ seq_len, template, backend, threads, pyodide }: { seq_len: number; template?: unknown; backend: string; threads: number; pyodide: string }) {
  ready = true;
  longest = seq_len;
  fromTemplate = typeof template === "string" ? template : undefined;
  readyLine = { backend, threads, pyodide };
  arriving = undefined;
  statusMessage.value = `${model.name} ready`;
}
/** The worker's error: a round that failed ends the benchmark (the run button must not stay off: the review of T76),
 * and a model the worker loads again on the CPU (T156: its GPU stopped while it was on the GPU alone) is not ready. */
export function failed(reloading: boolean) {
  benchmarking = false;
  arriving = undefined;
  if (reloading) {
    ready = false;
    statusMessage.value = `Reloading ${model.name}...`;
  }
}
/** The worker's report of the bytes of this load that have arrived, as remaining.ts's advanced() makes it of the one before. */
export function arrived(next: Arriving) {
  arriving = next;
}
export function benchBegan() {
  benchmarking = true;
}
export function benchEnded() {
  benchmarking = false;
}
/** What the GPU takes of the prompts now, when the worker says (nothing said keeps what was). Whether it is news. */
export function gpuSaid(note?: string) {
  const news = Boolean(note) && note !== gpuNote;
  gpuNote = note ?? gpuNote;
  return news;
}
/** The threads in use, as an answer's end says (T223's review: the search may change the count remembered). */
export function threadsNow(count: number) {
  if (readyLine) readyLine.threads = count;
}
/** The worker's word that it went on without a file of its build that is gone (T439). No choice of model undoes it. */
export function siteUpdated() {
  outdated = true;
}
/** Whether a prompt may be sent: one sent during the benchmark would find no model ready. */
export const takesPrompts = () => ready && !benchmarking;

