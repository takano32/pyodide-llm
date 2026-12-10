// What a model takes once loaded, the dtype it is converted to, and what the page says of a device's memory.
import { PYTHON_BYTES } from "../runtime/built/facts/bytes.ts";
import { PYTHON_WEIGHTS } from "../runtime/built/facts/weights.ts";
import type { Entry } from "./builders.ts";
import type { Dtype } from "../runtime/contracts/form.ts";

// T643.1: what is read here of a model: an entry of the list, or a model the page made of a visitor's files or a link
// (src/page/model.ts's Model), whose kinds say no more of these than an entry's do
type Weighed = Pick<Entry, "name" | "options" | "weights" | "wide" | "needs"> & { bytes?: number; converted?: number; loaded?: number; table?: number; hf?: object; conversion?: { dtype?: Dtype } };

// T116, T643.6: what a model fetches from Hugging Face anew (`download`) past this many bytes is asked for before the
// page starts it: a choice says what will be fetched, and a model remembered from the last visit, or the large GGUF of
// a repository nobody listed, starts unasked only when this browser kept its conversion (src/page/list.ts's stillKept)
export const UNASKED_BYTES = 500e6;
/** Whether the page asks before it starts the model: the bytes it would fetch anew are past UNASKED_BYTES (none said,
 * none fetched). */
export const asksBefore = (entry: { download?: number }) => (entry.download ?? 0) > UNASKED_BYTES;

// T90: memory. A device that runs out of it kills the worker's WebAssembly memory, so the page warns before it
// loads a model that probably does not fit, and says what happened when it did not.
/** What the page takes besides the model: Pyodide, NumPy and the engine (the margin T90 asked for; the heap of
 * llm-jp-3 150M measures 112 MB above its 171 MB of weights, and the tab needs its own). */
export const PAGE_MEMORY = 300e6;
const megabytes = (bytes: number) => `${Math.round(bytes / 1e6).toLocaleString("en")} MB`;
/** The bytes of a model once loaded: `bytes` of a file of this site, or `loaded` of a conversion that says its size
 * itself (T364.3: one kept as its file has it, llama.cpp's blocks, whose size no ?bits= changes), or `converted`, the
 * bytes of a conversion's weights in its own dtype (`weights`: ternary for a ternary model, T230, four times that as
 * int8 where ?bits= asks for it; else int8). T643.17: the entry's words, not its note's (which says them for a visitor,
 * "int8 N MB", and tests/contracts/models-check.ts holds to them). undefined when none says (a file of the visitor's).
 * T525, keeps: whether this visit can keep a conversion where the worker reads a table of every layer's inputs from
 * (kept/opfs.ts's opfsOpens()); where it cannot, the memory holds that table too (`table`, which `loaded` leaves out) */
export function modelBytes(entry: Weighed, keeps = true): number | undefined {
  // a float16 original is widened to float32 when loaded, next to the file it came from: llm-jp-3 150M's 305 MB
  // file measures about 800 MB of heap (AGENTS.md), so three times the file is the honest estimate
  if (entry.bytes) return entry.options?.dtype === "float16" ? entry.bytes * 3 : entry.bytes;
  if (entry.loaded) return entry.loaded + (keeps ? 0 : entry.table ?? 0);
  const said = entry.converted, asked = entry.conversion?.dtype;
  if (!said) return undefined;
  if (entry.weights && (!asked || !["int8", "int6"].includes(asked))) return said;
  // (T634.2: a binary model's, as int8 that over BINARY_OF_EIGHT)
  const int8 = entry.weights === "ternary" ? said / TERNARY_OF_EIGHT : entry.weights === "binary" ? said / BINARY_OF_EIGHT : said;
  return asked === "int6" ? int8 * SIX_OF_EIGHT : int8;
}

// T98: a model converted in the page can keep its weights in six bits instead of eight: 24 bytes and a scale per
// group of 32 against 32 and a scale, 7/9 of the size, at +1 to +3.4% of perplexity (measured on eight models), and
// slower on one thread (the groups are widened as they are read). So it is taken where int8 does not fit.
// (T628.3: of Python's bytes of each, written by scripts/python_facts.py)
export const SIX_OF_EIGHT = PYTHON_BYTES.int6 / PYTHON_BYTES.int8;
// T230: a ternary model keeps its weights as they are, two bits each: 32 bytes and a scale per group of 128 (T533: a
// float16, 2 bytes), against int8's 128 bytes and four scales, with no loss at all (int8 is the same weights widened)
export const TERNARY_OF_EIGHT = PYTHON_BYTES.ternary / PYTHON_BYTES.int8;
// T634.2: a binary one, one bit each: 16 bytes and a float16 scale per group of 128
export const BINARY_OF_EIGHT = PYTHON_BYTES.binary / PYTHON_BYTES.int8;
/** T525: the bytes of so many weights as int8 (Python's bytes of a row of PYTHON_WEIGHTS of them: a byte each and a
 * scale of each group), for a table the list says by its shape (builders.ts's gemma4()) */
export const int8Bytes = (weights: number) => weights * PYTHON_BYTES.int8 / PYTHON_WEIGHTS;

// T133: Chromium's navigator.deviceMemory stops at 8: a device that says 8 has 8 GB or more, as many as it likes
export const DEVICE_MEMORY_CAP = 8;
/** The dtype a model of Hugging Face is converted to: the entry's own when it has one (the settings of a visitor's
 * files); else asked is ?bits= (or a setting), "8", "6" or anything else for
 * automatic, which is the entry's own `weights` where it names them (T230: "ternary", a ternary model's weights as
 * they are, smaller than six bits of them and exact), and else takes int6 where int8 would pass half of what the device says it has (deviceMemory, Chromium
 * only, and below its cap of 8: a device at the cap may have any more), and otherwise leaves the choice to the
 * worker (undefined): it knows the model's header once it converts, and with it what the forward pass needs, and
 * takes int6 where int8 would not fit a 32-bit memory and the browser has no 64-bit one (T115, T133).
 * undefined for a model that is not converted in the page. */
export function weightsFor(entry: Weighed, asked: string | null | undefined, deviceMemory: number | undefined): Dtype | undefined {
  if (!entry.hf) return undefined;
  // a visitor's own files may come with settings that say it ({"conversion": {"dtype": ...}}): they win (T119)
  if (entry.conversion?.dtype) return entry.conversion.dtype;
  if (asked === "6" || asked === "8") return `int${asked}`;
  if (entry.weights) return entry.weights;
  if (!deviceMemory || deviceMemory >= DEVICE_MEMORY_CAP) return undefined;
  const int8 = modelBytes({ ...entry, conversion: { ...entry.conversion, dtype: "int8" } });
  return int8 && int8 + PAGE_MEMORY > deviceMemory * 2 ** 30 / 2 ? "int6" : undefined;
}
/** Whether memoryWarning() keeps quiet (T643.21): a device that does not say its memory (nothing is guessed), a model
 * of unknown size, or a model that needs at most half of what the device says (all of it at the cap). */
export function fits(entry: Weighed, deviceMemory: number | undefined, keeps = true): boolean {
  const bytes = modelBytes(entry, keeps);
  if (!deviceMemory || !bytes) return true;
  return bytes + PAGE_MEMORY <= deviceMemory * 2 ** 30 / (deviceMemory >= DEVICE_MEMORY_CAP ? 1 : 2);
}
/** A sentence for a device that says it has less memory than twice what the model needs, or "". deviceMemory is
 * navigator.deviceMemory (GB; only Chromium tells, and at most 8): without it nothing is guessed. A device at the cap
 * has 8 GB or more, so it is warned only of a model that needs more than 8 GB (T133). T525 (the owner's choice of
 * 2026-11-26): keeps false, a visit that can keep nothing, counts what modelBytes() counts then, in the same words. */
export function memoryWarning(entry: Weighed, deviceMemory: number | undefined, keeps = true): string {
  const bytes = modelBytes(entry, keeps);
  if (fits(entry, deviceMemory, keeps) || !bytes || !deviceMemory) return "";
  const capped = deviceMemory >= DEVICE_MEMORY_CAP;
  return `${entry.name} needs about ${megabytes(bytes + PAGE_MEMORY)} of memory, and this device has ` +
    `${capped ? `${DEVICE_MEMORY_CAP} GB or more` : `${deviceMemory} GB`}: it may run out of memory.`;
}
/** T511.4: what the note of an entry of the list says of the devices it is for, by the page's own rules and not by
 * hand (the owner's choice of 2026-10-15): "desktop only" where a device that says 4 GB (a phone's) would be warned
 * by fits() (loaded, the model and PAGE_MEMORY pass 2 GiB: about 1.85 GB), and "Chrome and Firefox" where
 * what it loads passes 4 GiB, which only a 64-bit memory holds (Safari has none and refuses it). Safari would take
 * six bits there (weightsFor()), and six bits with what the forward pass keeps after them (the keys and values, the
 * corrections of relaxed SIMD) pass 4 GiB about where eight bits alone do; the list has no header to count it
 * exactly (footprint()). T289 (the owner's choice of 2026-11-26): "desktop only (needs N GB of memory)" where the
 * entry says it needs N (Ternary Bonsai 2 27B: about 8.6 GB with what the forward pass keeps, which no device that
 * says 8 is warned of). The words in the order the notes have them, after everything else. */
export function devicesOf(entry: Weighed) {
  const bytes = modelBytes(entry);
  // (T634.2: or an entry whose forward pass at the context passes it, its weights alone within: wide)
  const words: string[] = [];
  if (!fits(entry, 4)) words.push(entry.needs ? `desktop only (needs ${entry.needs} GB of memory)` : "desktop only");
  if (entry.wide || (bytes !== undefined && bytes > 2 ** 32)) words.push("Chrome and Firefox");
  return words;
}
/** What the page says when the worker ran out of memory (heap: the size of its WebAssembly memory then). */
export function memoryFailure(entry: Weighed, heap: number | undefined, detail: string | undefined): string {
  const bytes = modelBytes(entry);
  return `This device ran out of memory for ${entry.name}` +
    (bytes ? ` (it needs about ${megabytes(bytes + PAGE_MEMORY)})` : "") +
    (heap ? `; the page was using ${megabytes(heap)} when it happened` : "") +
    `. A smaller model may fit, or closing other tabs may help.` + (detail ? ` (${detail})` : "");
}

// T920.1: Unified 4 / 8 / 16 GB memory tiers & WebGPU maxBufferSize compatibility helper.
export const MEMORY_TIERS_GB = [4, 8, 16] as const;
export type MemoryTierGb = (typeof MEMORY_TIERS_GB)[number];
/** iPhone Safari WebGPU maxBufferSize ceiling (683 MiB). */
export const MOBILE_MAX_BUFFER_BYTES = 683 * 1024 * 1024;

/** Unified minimum device memory tier (4 / 8 / 16 GB) for a catalog entry. */
export function requiredMemoryGb(entry: Weighed, keeps = true): MemoryTierGb {
  if (entry.needs !== undefined) {
    if (entry.needs >= 16) return 16;
    if (entry.needs >= 8) return 8;
    return 4;
  }
  const bytes = modelBytes(entry, keeps);
  if (bytes === undefined) return 4;
  if (bytes + PAGE_MEMORY > 8 * 2 ** 30) return 16;
  if (!fits(entry, 4, keeps)) return 8;
  return 4;
}

/** Whether a model's weight footprint exceeds a WebGPU adapter's maxBufferSize. */
export function exceedsMaxBuffer(
  entry: Weighed,
  maxBufferSize: number | undefined,
  keeps = true,
): boolean {
  if (maxBufferSize === undefined || maxBufferSize <= 0) return false;
  const bytes = modelBytes(entry, keeps);
  return bytes !== undefined && bytes > maxBufferSize;
}
