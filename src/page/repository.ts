// src/page/repository.ts (T505.3): what the page makes of a repository of huggingface.co nobody has looked at, before
// the worker hears of it: which of its files is the model. Nothing of the page is read here (no element, no address):
// tests/contracts/repository-check.ts imports this file as it is, in Node, and tests/worker/worker-fetches-check.ts makes the models
// it hands the worker by these very functions.
//
// A repository with model.safetensors (or the index of its shards) is opened as it always was. One without is looked
// through for a GGUF, which holds a model whole (its configuration and vocabulary before its tensors): the best of
// those it has, or the one the visitor named (?hf=owner/name&file=name.gguf, the third field of the sheet).
// Which requests a conversion then makes, and in which order, is the conduct's to say (src/python/convert/conduct.py):
// what is decided here is the one name it is handed, hf.weights.
import type { Model, Unlisted } from "./model.ts";
import type { Dtype } from "../runtime/contracts/form.ts";
import { type Kept, serves } from "../runtime/kept.ts";
import { HfRepoEntrySchema, parseValue } from "../runtime/schemas.ts";
import { PYTHON_FAMILIES } from "../runtime/built/facts/families.ts";
import { PYTHON_BYTES } from "../runtime/built/facts/bytes.ts";
import { PYTHON_WEIGHTS } from "../runtime/built/facts/weights.ts";

/** T309: titles as the page lists them, "A, B or C" */
export function anyOf(titles: readonly string[]) {
  const rest = titles.slice(0, -1);
  return rest.length ? `${rest.join(", ")} or ${titles.at(-1)}` : titles.join("");
}
/** The model list's last entry, which opens a repository nobody listed (T88): the families it may be of are the
 * converter's (convert/families' FAMILIES, which scripts/python_facts.py writes for the page: T309, the owner, 2026-11-26) */
export const OTHER_REPOSITORY = `Other repository… — any ${anyOf(PYTHON_FAMILIES)}`;

/** The file the conversion of a repository asks for where nobody named one, and the index that stands for its shards. */
export const SAFETENSORS = "model.safetensors";
// what names a repository and its revision, in an address (?hf=, ?revision=) and in the sheet (T88)
export const REPOSITORY = /^(?=.{3,192}$)(?!\.+\/)[\w.-]+\/(?!\.+$)[\w.-]+$/, REVISION = /^(?=.{1,128}$)(?!\.+$)[\w.-]+$/;
const INDEX = `${SAFETENSORS}.index.json`;

// The quantizations a GGUF's name may say, the best to take first (the owner, 2026-10-13: quality first, Q8_0 where
// there is one, else Q6_K, Q5_K_M, Q4_K_M). Each row: the spellings of one, in capitals. Every one of them is widened
// and converted to int8 here, so what is gained by a smaller one is the fetch alone, and what is lost is what its
// quantization lost. The floats come after Q8_0: the same int8 at two to four times the fetch (and before them the two
// types a ternary model is published in whole, T235: the same weights again, at an eighth of the float's fetch). The rest follow by what
// they keep of a weight; the variants with larger embeddings (_L, _XL) after the plain one of the same bits.
// tests/contracts/repository-check.ts has the second copy of this order.
export const QUANTIZATIONS = [
  ["Q8_0"], ["PQ2_0"], ["PTQ1_0"], ["F16", "FP16"], ["BF16"], ["F32", "FP32"],
  ["Q6_K"], ["Q6_K_L"], ["Q6_K_XL"], ["Q5_K_M"], ["Q5_K_L"], ["Q5_K_XL"], ["Q4_K_M"],
  ["Q5_K_S"], ["Q5_K"], ["Q5_1"], ["Q5_0"],
  ["Q4_K_L"], ["Q4_K_XL"], ["Q4_K_S"], ["Q4_K"], ["Q4_1"], ["Q4_0"], ["IQ4_NL"], ["IQ4_XS"],
  ["Q3_K_L"], ["Q3_K_XL"], ["Q3_K_M"], ["Q3_K"], ["Q3_K_S"],
  ["IQ3_M"], ["IQ3_S"], ["IQ3_XS"], ["IQ3_XXS"],
  ["Q2_K_L"], ["Q2_K_XL"], ["Q2_K"], ["Q2_K_S"], ["IQ2_M"], ["IQ2_S"], ["IQ2_XS"], ["IQ2_XXS"], ["IQ1_M"], ["IQ1_S"],
];
// the place of a name in that order: by the quantization it says as a word of its own (Model-Q4_K_M.gguf,
// model.q4_k_m.gguf, ggml-model-f16.gguf; Q4_K is no word of Q4_K_M), whatever the case of its letters. A name that
// says none comes after them all.
const PLACES = new Map(QUANTIZATIONS.flatMap((spellings, place) => spellings.map((spelling): [string, number] => [spelling, place])));
const WORDS = new RegExp(`(?<![A-Z0-9])(${[...PLACES.keys()].sort((a, b) => b.length - a.length).join("|")})(?![A-Z0-9_])`, "g");
export function quantization(name: string) {
  const said = [...name.toUpperCase().matchAll(WORDS)].map(([, word]) => PLACES.get(word) ?? QUANTIZATIONS.length);
  // (the last of them: a model's own name may hold one, as the quantization follows it)
  return said.length ? said[said.length - 1] : QUANTIZATIONS.length;
}

/** How long the list of a repository is waited for. */
const LISTING_SECONDS = 10;
// T508.1: the pages of a repository's list asked for at most (a thousand entries each)
export const PAGES = 10;
export type Listed = { path: string; size?: number };
// A GGUF this page may open: one file that is a model. Not a part of a model split over several files
// (-00001-of-00003.gguf), not the projector of a model that reads images (mmproj), and not the importance matrix a
// quantization was made with (imatrix.gguf: a file named for it, and not a model whose name ends in it).
const opens = (path: string) => /\.gguf$/.test(path) && !/-\d{5}-of-\d{5}\.gguf$/.test(path) && !/mmproj/i.test(path) && !/^imatrix/i.test(path);
/** The GGUF to take of a repository's files: the first in the order of QUANTIZATIONS (of two of one place, the first
 * by its name), or undefined where it has none this page can read. T505.4: of a model too large for a page as int8
 * (tooWide()), the first in that order that fits one with llama.cpp's blocks kept (keptBytes()), where there is one. */
const SPLIT_GGUF_RE = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/i;

/** T841.2: if `path` is shard 1 of a split GGUF and all N shards exist in `files`, return the combined entry. */
export function splitGgufGroup(files: Listed[], path: string): Listed | undefined {
  const m = SPLIT_GGUF_RE.exec(path);
  if (!m || Number(m[2]) !== 1) return undefined;
  const prefix = m[1], total = Number(m[3]);
  if (total < 2 || /mmproj/i.test(path) || /^imatrix/i.test(path)) return undefined;
  const byPath = new Map(files.map((f) => [f.path, f]));
  let totalSize = 0, sized = true;
  for (let i = 1; i <= total; i++) {
    const shard = byPath.get(`${prefix}-${String(i).padStart(5, "0")}-of-${String(total).padStart(5, "0")}.gguf`);
    if (!shard) return undefined;
    if (typeof shard.size === "number") totalSize += shard.size;
    else sized = false;
  }
  return sized ? { path, size: totalSize } : { path };
}

export function bestGguf(files: Listed[]) {
  const single = files.filter(({ path }) => opens(path));
  const candidates = single.length > 0
    ? single
    : files.flatMap(({ path }) => { const group = splitGgufGroup(files, path); return group ? [group] : []; });
  const ranked = candidates.map((file) => ({ file, place: quantization(file.path) }));
  ranked.sort((a, b) => a.place - b.place || (a.file.path < b.file.path ? -1 : a.file.path > b.file.path ? 1 : 0));
  const fitting = tooWide(files) ? ranked.find(({ file }) => fitsKept(file)) : undefined;
  return (fitting ?? ranked[0])?.file;
}

// ---- T505.4: a GGUF too large for a page as int8, opened with llama.cpp's blocks kept as they are
// (conversion.blocks, as Underdog Saluki 27B's and the list's 14B GGUFs: the rows of the types the page has kernels of
// stay the file's bytes, the rest is widened to int8). Which, the page says before it fetches anything: from the sizes
// of the repository's files alone. The worker refuses a model that does not fit after all, in the words it has
// (weights.ts: "This model is too large for a web page ..."), once the file's head is read.
/** The most a page's memory holds: a 64-bit WebAssembly memory's maximum, 16 GiB (forward/memory.ts's pastWide(),
 * which tests/contracts/repository-check.ts holds this to) */
export const WIDE_BYTES = 16 * 2 ** 30;
/** What a model needs beside its weights, at most, as counted here (the worker counts it to the byte once it knows the
 * model): the keys and values of 4096 positions, as float16 on a 64-bit memory (Qwen2.5 14B's 48 layers: 0.8 GB;
 * 32B's 64: 1.1 GB), the activations and the rest. A model within this of WIDE_BYTES is held too large. */
export const BESIDE_WEIGHTS = 2 * 2 ** 30;
// The bytes a weight of the model takes in a file of each quantization, by which a file says how many weights the
// model has (the first of these a repository has, in this order): the types (F32, F16, BF16, Q8_0: 34 bytes for 32,
// Q6_K: 210 for 256), and llama.cpp's mixes as measured: the least of their files' (T505.4, the heads of bartowski's
// Qwen2.5 14B and 32B Instruct and unsloth's Qwen3.5 27B and Mistral Small 3.2 24B: docs/notes/t505.4-gguf-blocks-2026-11-27.md),
// which says the most weights (a model near the line is held too large: kept as blocks, it fits).
const BYTES_A_WEIGHT: Record<string, number> = {
  Q8_0: 34 / 32, F16: 2, BF16: 2, F32: 4, Q6_K: 210 / 256, Q5_K_M: 0.711, Q4_K_M: 0.606, Q4_K_S: 0.573, IQ4_XS: 0.540,
};
// A quantization whose files are mostly of the types the page keeps as blocks (Q2_K, Q4_K, IQ4_XS and the IQ1 to IQ3
// types: the blocks of jobs.ts's PACKED): the checkpoint of a conversion that keeps them, to the file's bytes (the
// rows of other types widened to int8: the Q6_K of a Q4_K_M, the Q3_K of a Q2_K, unsloth's Q4_K_XL's Q5_K and Q6_K).
// As measured on the same files: the most of them (a file held to fit does). A quantization not here is not taken for
// a model too large as int8: Q6_K, Q5_K and Q3_K have no kernel (their files are widened whole), and Q4_K, Q4_K_L,
// IQ3_S and Q2_K_S were not measured.
const KEPT: Record<string, number> = {
  Q4_K_M: 1.29, Q4_K_XL: 1.77, Q4_K_S: 1.30, IQ4_XS: 1.08, IQ3_M: 1.04, IQ3_XS: 1.04, IQ3_XXS: 1.17,
  Q2_K_L: 1.61, Q2_K_XL: 1.58, Q2_K: 1.63, IQ2_M: 1.22, IQ2_S: 1.04, IQ2_XS: 1.04, IQ2_XXS: 1.18, IQ1_M: 1.13, IQ1_S: 1.14,
};
/** The quantization a name says, by its spelling as QUANTIZATIONS has it first (FP16 is F16), or undefined */
const spelled = (name: string) => QUANTIZATIONS[quantization(name)]?.[0];
/** The weights of the model of a repository's files, about: from the first of them whose quantization says how many
 * bytes a weight takes, or undefined where none does */
export function weightsOf(files: Listed[]) {
  const sized = files.flatMap((file) => {
    const spell = spelled(file.path);
    const bpw = spell ? BYTES_A_WEIGHT[spell] : undefined;
    return opens(file.path) && typeof file.size === "number" && Number.isFinite(file.size) && bpw
      ? [{ path: file.path, size: file.size, bpw }]
      : [];
  });
  sized.sort((a, b) => quantization(a.path) - quantization(b.path));
  return sized.length ? sized[0].size / sized[0].bpw : undefined;
}
/** Whether the model of a repository's files is too large for a page as int8 (the bytes of its weights as the converter
 * writes them, PYTHON_BYTES's int8, with BESIDE_WEIGHTS, past WIDE_BYTES). Not where nothing says how many weights. */
export function tooWide(files: Listed[]) {
  const weights = weightsOf(files);
  return weights !== undefined && weights * PYTHON_BYTES.int8 / PYTHON_WEIGHTS + BESIDE_WEIGHTS > WIDE_BYTES;
}
/** The checkpoint of a GGUF with its blocks kept, about (KEPT), or undefined for one that is not kept so */
export const keptBytes = (file: Listed) => {
  const spell = spelled(file.path);
  const ratio = spell ? KEPT[spell] : undefined;
  return ratio && typeof file.size === "number" && Number.isFinite(file.size) ? file.size * ratio : undefined;
};
const fitsKept = (file: Listed) => {
  const bytes = keptBytes(file);
  return bytes !== undefined && bytes + BESIDE_WEIGHTS <= WIDE_BYTES;
};

type Entry = { name: string; note?: string; download?: number; hf: { repo?: string; revision?: string; weights?: string };
  conversion?: { dtype?: Dtype; blocks?: boolean } };
/** A model as one of a repository nobody listed, where it is one (and not a file of the disk, or of the list). */
function isUnlisted(entry: Model | undefined): entry is Unlisted {
  return Boolean(entry && entry.id === "local" && "hf" in entry && typeof entry.hf?.repo === "string");
}
export const unlisted = (entry: Model | undefined): Unlisted | undefined =>
  isUnlisted(entry) ? entry : undefined;
/** Whether a model is one nobody named a file of: its conversion asks for model.safetensors. */
export const unnamed = (entry: Entry) => entry.hf.weights === SAFETENSORS;
/** What the page says of a model of a repository beside its name: where it is from, the revision that is not main,
 * the file that is not model.safetensors. */
export const noteOf = (revision: string, file: string) => ["Hugging Face", ...(revision === "main" ? [] : [revision.slice(0, 12)]), ...(file === SAFETENSORS ? [] : [file])].join(" · ");

/** The model the worker is handed, of an entry as hfEntry() makes it and the files its repository has (the top of
 * it, at the entry's revision). With a file named, that file (found or not: a name the repository does not have is the
 * worker's to say, in the words of every file that is not there). With none: the safetensors where the repository has
 * them, as it always was; else its best GGUF; else the sentence a visitor reads.
 * A GGUF that is found says how much will be fetched (download): the page asks before it fetches a large one. */
export function settled<Of extends Entry>(entry: Of, files: Listed[]): Of {
  const top = files.filter(({ path }) => !path.includes("/"));
  if (unnamed(entry) && top.some(({ path }) => path === SAFETENSORS || path === INDEX)) return entry;
  const file = unnamed(entry) ? bestGguf(top) : top.find(({ path }) => path === entry.hf.weights);
  if (!file) {
    if (!unnamed(entry)) return entry;
    // (the owner's sentence, 2026-10-13: written whole)
    throw new Error(`${entry.hf.repo} has no model.safetensors and no GGUF file this page can read.`);
  }
  const fetched = /\.gguf$/.test(file.path) && Number.isFinite(file.size) ? { download: file.size } : {};
  // T505.4: a model too large as int8 keeps the blocks of its GGUF where it has them (the one taken, or named)
  const kept = /\.gguf$/.test(file.path) && keptBytes(file) !== undefined && tooWide(top) ? { conversion: { ...entry.conversion, dtype: "int8" as const, blocks: true } } : {};
  return { ...entry, ...fetched, ...kept, note: noteOf(entry.hf.revision ?? "main", file.path), hf: { ...entry.hf, weights: file.path } };
}

/** The files at the top of a repository at a revision, as huggingface.co lists them, or undefined where it does not say
 * (no such repository, a gated one, no line): the model is then opened as named, and whatever is wrong with it is said
 * by the worker, which meets the same answer. T508.1: a list of more than a page (1,000 entries) comes in pages, each
 * naming the next in its Link header (which huggingface.co lets a page read), up to PAGES of them. A list not had whole
 * (a later page that is no list, more pages than that, a next page elsewhere) is none: a part of it would have
 * settled() say a file is not there that a page not read has. */
export async function filesOf(repository: string, revision: string, fetching: typeof fetch = fetch): Promise<Listed[] | undefined> {
  try {
    // (it waits ten seconds at most, all the pages: a line that does not answer must not hold the model back, and the
    // same answer is then the worker's to meet)
    const signal = AbortSignal.timeout(LISTING_SECONDS * 1000), files: Listed[] = [];
    let url: string | null = `https://huggingface.co/api/models/${repository}/tree/${revision}`;
    for (let page = 0; url; page++) {
      if (page === PAGES || !url.startsWith("https://huggingface.co/")) return undefined;
      const res: Response = await fetching(url, { signal });
      const listed: unknown = res.ok ? await res.json() : undefined;
      if (!Array.isArray(listed)) return undefined;
      for (const one of listed) {
        const parsed = parseValue(HfRepoEntrySchema, one);
        if (parsed && parsed.type === "file") files.push({ path: parsed.path, size: parsed.size });
      }
      url = /<([^>]+)>;\s*rel="next"/.exec(res.headers.get("Link") ?? "")?.[1] ?? null;
    }
    return files;
  } catch (error) {
    console.warn(`repository: the files of ${repository} could not be listed (${String(error)}): opened as named`);
    return undefined;
  }
}
/** An entry of hfEntry(), looked at: settled() by the files of its repository, or, where they are not said, itself, or
 * what `without` makes of it (T505.4's review: choose.ts's urlLooked() passes keptWithBlocks(), for a revisit offline) */
export async function looked<Of extends Entry>(entry: Of, fetching: typeof fetch = fetch, without?: (entry: Of) => Promise<Of>): Promise<Of> {
  const { repo, revision } = entry.hf;
  const files = repo && revision ? await filesOf(repo, revision, fetching) : undefined;
  return files ? settled(entry, files) : without ? without(entry) : entry;
}
/** T505.4's review: a GGUF named by an address (&file=, which the URL says once a GGUF was taken) of a repository that
 * could not be listed (offline, or a line that does not answer) is as it was kept: with its blocks, where this browser
 * kept it so (the page cannot say that it is too large for int8 without the list, and such a conversion is kept under
 * another name than the same file widened: keptName()'s ":blocks"). One kept as it is named, or not kept, is as it is. */
export function keptWithBlocks(entry: Unlisted, kept: readonly Kept[]): Unlisted {
  if (!/\.gguf$/.test(entry.hf.weights) || kept.some((one) => serves(one, entry))) return entry;
  const blocks: Unlisted = { ...entry, conversion: { ...entry.conversion, dtype: "int8", blocks: true } };
  return kept.some((one) => serves(one, blocks)) ? blocks : entry;
}
