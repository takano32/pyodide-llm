// worker/convert.ts (T350): a Hugging Face model converted in here as it arrives (src/python/llama2_convert.py), and what
// a conversion made kept for the next visit and read back (kept.ts).
// T374.2.1: the conversion is conducted by Python (src/python/convert/conduct.py) and answered by conduct.ts: a model of
// huggingface.co from there, and (T374.2.2) a folder of the visitor's disk from its Files.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { pyodide, llm, pythonKernels, blockKernels } from "./runtime.ts";
import { switchesNow, activationsNow } from "./request.ts";
import { adopted } from "./loaded.ts";
import { since, took } from "./clock.ts";
import { pythonBuffer, automaticBits, weightsBuffer, checkpointSink, contextFitted, ownStops, runsPacked, tableInMemoryFromNow, blocksWidenedNow } from "./weights.ts";
import { gpuOnlyPossible, gpuOnlyGone, waitGpuOnlyEnding, weightsRoom, weightsDrained } from "./alone.ts";
import { conductOf, answered, fromHub, fromFolder } from "./conduct.ts";
import { HEADER_BYTES, headerInts } from "./sources.ts";
import { templatePackage, placePython } from "./pyodide.ts";
import { built } from "../built.ts";
import { named } from "../updated.ts";
// (the kept models' module as a type; it is imported when a conversion first needs it, in convert())
import type * as Kept from "../kept.ts";
import type { Keeper, Weights } from "./weights.ts";
import { told, errorMessage } from "../failure.ts";
import type { Hf, OfHuggingFace, Progress, Status } from "../contracts/messages.ts";
import type { Progress as Arriving } from "../contracts/conduct.ts";
import type { Bytes, Conduct, Conversion, ConverterWindow, Dict, Options, Proxy, Widened } from "../contracts/python.ts";

// T3137.2.1: multi-shard GGUF (`*-00001-of-0000N.gguf`) detection, ordering, and validation,
// matching `src/python/convert/gguf_split.py`.
const SPLIT_GGUF_RE = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/i;
export const MAX_GGUF_SPLIT_COUNT = 1024;

export type SplitGgufShard = {
  prefix: string;
  shardNo: number;
  splitCount: number;
  filename: string;
};

/** Parse a `*-00001-of-0000N.gguf` shard filename; returns `undefined` for non-split filenames. */
export function parseSplitGgufFilename(name: string): SplitGgufShard | undefined {
  if (!name || name.includes("\0") || name.includes("\r") || name.includes("\n")) {
    throw new Error(`Invalid GGUF filename: ${JSON.stringify(name)}.`);
  }
  const match = SPLIT_GGUF_RE.exec(name);
  if (!match) return undefined;
  const prefix = match[1];
  const shardNo = Number(match[2]);
  const splitCount = Number(match[3]);
  if (!prefix.trim()) {
    throw new Error(`Invalid split GGUF filename ${JSON.stringify(name)}: prefix is empty.`);
  }
  if (splitCount < 1 || splitCount > MAX_GGUF_SPLIT_COUNT) {
    throw new Error(
      `Invalid split GGUF filename ${JSON.stringify(name)}: shard count ${splitCount} must be in 1..${MAX_GGUF_SPLIT_COUNT}.`,
    );
  }
  if (shardNo < 1 || shardNo > splitCount) {
    throw new Error(
      `Invalid split GGUF filename ${JSON.stringify(name)}: shard number ${shardNo} is out of range for count ${splitCount}.`,
    );
  }
  return { prefix, shardNo, splitCount, filename: name };
}

/** Return the canonical ordered shard filenames implied by `name` when `splitCount >= 2`. */
export function expectedSplitGgufShards(name: string): string[] | undefined {
  const parsed = parseSplitGgufFilename(name);
  if (!parsed || parsed.splitCount < 2) return undefined;
  const countStr = String(parsed.splitCount).padStart(5, "0");
  const shards: string[] = [];
  for (let i = 1; i <= parsed.splitCount; i++) {
    shards.push(`${parsed.prefix}-${String(i).padStart(5, "0")}-of-${countStr}.gguf`);
  }
  return shards;
}

/** Validate that `filenames` form a complete, consistent split-GGUF shard sequence and return them in 1..N order. */
export function validateSplitGgufShards(filenames: readonly string[], requireOrder = false): string[] {
  if (filenames.length === 0) {
    throw new Error("Split GGUF shard filename list must not be empty.");
  }
  const parsedList: SplitGgufShard[] = [];
  for (const name of filenames) {
    const parsed = parseSplitGgufFilename(name);
    if (!parsed) {
      throw new Error(`Filename ${JSON.stringify(name)} does not match split GGUF pattern *-00001-of-0000N.gguf.`);
    }
    parsedList.push(parsed);
  }
  const expectedPrefix = parsedList[0].prefix;
  const expectedCount = parsedList[0].splitCount;
  const seen = new Map<number, string>();
  for (const item of parsedList) {
    if (item.prefix.toLowerCase() !== expectedPrefix.toLowerCase()) {
      throw new Error(
        `Mismatched split GGUF prefix: expected ${JSON.stringify(expectedPrefix)}, got ${JSON.stringify(item.prefix)} in ${JSON.stringify(item.filename)}.`,
      );
    }
    if (item.splitCount !== expectedCount) {
      throw new Error(
        `Mismatched split GGUF shard count in ${JSON.stringify(item.filename)}: expected ${expectedCount}, got ${item.splitCount}.`,
      );
    }
    const prior = seen.get(item.shardNo);
    if (prior !== undefined) {
      throw new Error(
        `Duplicate split GGUF shard number ${item.shardNo}: ${JSON.stringify(item.filename)} and ${JSON.stringify(prior)}.`,
      );
    }
    seen.set(item.shardNo, item.filename);
  }
  const missing: string[] = [];
  const countStr = String(expectedCount).padStart(5, "0");
  for (let i = 1; i <= expectedCount; i++) {
    if (!seen.has(i)) {
      missing.push(`${expectedPrefix}-${String(i).padStart(5, "0")}-of-${countStr}.gguf`);
    }
  }
  if (missing.length > 0) {
    throw new Error(`Missing split GGUF shard(s): ${missing.join(", ")}.`);
  }
  if (requireOrder) {
    for (let i = 0; i < parsedList.length; i++) {
      if (parsedList[i].shardNo !== i + 1) {
        const actual = parsedList.map((item) => item.shardNo).join(", ");
        throw new Error(`Out-of-order split GGUF shards: expected 1..${expectedCount}, got [${actual}].`);
      }
    }
  }
  const ordered: string[] = [];
  for (let i = 1; i <= expectedCount; i++) {
    const exact = seen.get(i);
    if (exact !== undefined) ordered.push(exact);
  }
  return ordered;
}

/** Detect, validate, and canonically order split GGUF shards before passing `hf` to `conductOf()`. */
export function resolveSplitGgufWeights(
  hf: Omit<Hf, "files">,
  files?: ReadonlyArray<{ name: string }>,
): { listed: Omit<Hf, "files">; shards?: string[] } {
  const byLowerName = files ? new Map(files.map((file) => [file.name.toLowerCase(), file.name])) : undefined;

  if (typeof hf.weights === "string") {
    const expected = expectedSplitGgufShards(hf.weights);
    if (!expected) {
      return { listed: hf };
    }
    if (byLowerName) {
      const matched: string[] = [];
      const missing: string[] = [];
      for (const shard of expected) {
        const found = byLowerName.get(shard.toLowerCase());
        if (found !== undefined) matched.push(found);
        else missing.push(shard);
      }
      if (missing.length > 0) {
        throw new Error(`Missing split GGUF shard(s): ${missing.join(", ")}.`);
      }
      return { listed: { ...hf, weights: matched[0] }, shards: matched };
    }
    return { listed: { ...hf, weights: expected[0] }, shards: expected };
  }

  if (files && hf.weights === undefined) {
    const splitFiles = files
      .map((file) => file.name)
      .filter((name) => !/mmproj/i.test(name) && !/^imatrix/i.test(name) && SPLIT_GGUF_RE.test(name));
    if (splitFiles.length > 0) {
      const ordered = validateSplitGgufShards(splitFiles, false);
      if (ordered.length >= 2) {
        return { listed: { ...hf, weights: ordered[0] }, shards: ordered };
      }
    }
  }

  return { listed: hf };
}

// T368.3: a model of huggingface.co, as what is kept reads it (kept.ts's Converted): its repository and revision
type Remote = OfHuggingFace & { hf: Hf & { repo: string; revision: string } };

// What this file alone holds (T378.3): the converter's window, imported when the first conversion comes (the function of that name below),
// and the models kept from earlier conversions (kept.ts, T99), imported then too
let llama2_convert: ConverterWindow | undefined, keptModule: typeof Kept | undefined;

// What a conversion made is kept for the next visit (kept.ts): in the origin private file system where there is one
// (T99), else in the Cache API. The original is twice as large, and fetching and converting it again on every visit
// would be no way to use a model. The page lists what is kept and deletes it.
// Returns what the page needs of it, or { miss } with why nothing kept could be used (for tests/browser/e2e.ts).
export type PrefetchedKept = {
  started: number;
  kept: Awaited<ReturnType<typeof Kept.openKept>>;
  skipping: { range?: [number, number] };
  parts?: AsyncIterator<Uint8Array<ArrayBuffer>>;
  firstPart?: Promise<IteratorResult<Uint8Array<ArrayBuffer>>>;
  vocabulary?: Promise<Uint8Array<ArrayBuffer>>;
  error?: unknown;
};

/** T396: open a kept conversion and start reading its first 8 MiB part + tokenizer in parallel with Pyodide startup. */
const isRemote = (model: OfHuggingFace): model is Remote => typeof model.hf.repo === "string";

export async function prefetchKept(model: OfHuggingFace): Promise<PrefetchedKept | undefined> {
  if (!isRemote(model)) return undefined;
  const started = performance.now();
  try {
    const keptMod = await loadKept();
    const kept = await keptMod.openKept(model);
    if (!kept) return { started, kept: undefined, skipping: {} };
    const skipping: { range?: [number, number] } = {};
    const parts = kept.parts(skipping)[Symbol.asyncIterator]();
    const firstPart = parts.next();
    const vocabulary = kept.tokenizer();
    firstPart.catch((error) => { console.warn(`kept: prefetch first part failed (${String(error)})`); });
    vocabulary.catch((error) => { console.warn(`kept: prefetch tokenizer failed (${String(error)})`); });
    return { started, kept, skipping, parts, firstPart, vocabulary };
  } catch (error) {
    return { started, kept: undefined, skipping: {}, error };
  }
}

async function loadConverted(model: Remote, signal: AbortSignal, id: number, prefetched?: PrefetchedKept) {
  let kept;
  const km = keptModule;
  if (!km) return { miss: "kept module not loaded" };
  if (prefetched) {
    if (prefetched.error) {
      return { miss: `could not open what is kept: ${errorMessage(prefetched.error)}` };
    }
    kept = prefetched.kept;
  } else {
    try {
      // under the bits asked for, or either the worker may choose (T115), by this converter (T116)
      kept = await km.openKept(model);
    } catch (error) {
      return { miss: `could not open what is kept: ${errorMessage(error)}` };
    }
  }
  if (!kept) {
    return { miss: "nothing kept for this model" };
  }
  const { manifest } = kept;
  const started = prefetched?.started ?? performance.now();
  // the first part holds the header, which the memory is chosen by (T115)
  // (T329.2.2: the stretch of a table of every layer's inputs that stays in the file is not read: skipping, once the
  // header says it)
  const skipping: { range?: [number, number] } = prefetched?.skipping ?? {};
  const parts = prefetched?.parts ?? kept.parts(skipping)[Symbol.asyncIterator]();
  // (T491: nor is a GPU's worker that went under a model on the GPU alone: the kept model is read again on the CPU, where
  // it was read as a kept file that could not be read, and converted again)
  const unreadable = (error: unknown) => {
    if (signal.aborted || gpuOnlyGone()) {
      throw error;
    }
    return { miss: `could not read what is kept: ${errorMessage(error)}` };  // evicted: convert again
  };
  let part;
  try {
    part = await (prefetched?.firstPart ?? parts.next());
  } catch (error) {
    await parts.return?.().catch((closeError) => { console.warn(`kept: could not close kept parts iterator (${told(closeError)})`); });
    return unreadable(error);
  }
  if (part.done || part.value.length < HEADER_BYTES) {
    if (!part.done) await parts.return?.().catch((closeError) => { console.warn(`kept: could not close kept parts iterator (${told(closeError)})`); });
    return { miss: "what is kept is empty" };
  }
  // (T326: at the context the load asks for: the header's seq_len set to it, before the memory is chosen by the header)
  // (T281: and to fewer where the memory holds no more, contextFitted(), which says why where a ?context= asked more)
  const read = km.contextRead(part.value, manifest, model), options = ownStops(manifest.options, model);
  km.contextSet(part.value, contextFitted(headerInts(part.value), manifest.bytes, options, km.contextOf(model),
    manifest.longest === undefined && read === km.BEFORE ? "what was kept before says not how long the model's own context is" : undefined));
  const weights = weightsBuffer(manifest.bytes, headerInts(part.value), options, undefined, kept.where === "opfs");
  if (weights.hole) skipping.range = weights.hole;
  let tokenizer;
  try {
    let offset = 0;
    let vocabulary: Uint8Array<ArrayBuffer>;
    try {
      let keptToldAt = 0;
      for (; !part.done; part = await parts.next()) {
        signal.throwIfAborted();
        weights.write(offset, part.value);
        await weightsRoom();  // (T156)
        offset += part.value.length;
        const now = performance.now();
        if (offset >= manifest.bytes || now - keptToldAt >= 100) {
          keptToldAt = now;
          postMessage({ type: "progress", load: id, received: offset, total: manifest.bytes } satisfies Progress);
        }
      }
      vocabulary = await (prefetched?.vocabulary ?? kept.tokenizer());
    } catch (error) {
      if (!part.done) await parts.return?.().catch((closeError) => { console.warn(`kept: could not close kept parts iterator (${told(closeError)})`); });
      return unreadable(error);
    }
    // T329.2.2: the table of every layer's inputs is read from the kept file from now on, at once: a handle of it (the
    // only one it can have: another tab of this site may hold it). Where there is none, the table is read into the
    // memory with the rest
    if (weights.hole) {
      const reader = await km.openRows(kept.name);
      if (!reader) {
        console.warn("kept: the kept model's file cannot be read from at once here (another tab of this site may have it open): its table of every layer's inputs is read into the memory");
        weights.destroy();
        await waitGpuOnlyEnding();
        tableInMemoryFromNow(model);
        return loadConverted(model, signal, id);
      }
      weights.attach(reader);
    }
    took("download", since(started));
    const constructStarted = performance.now();
    tokenizer = pythonBuffer(vocabulary.length);
    tokenizer.write(0, vocabulary);
    // template is for the page, not for the engine (see convert())
    const engineOptions = { ...manifest.options };
    delete engineOptions.template;
    await weightsDrained();  // (T156: a model on the GPU alone: every byte of its layers there)
    signal.throwIfAborted();
    adopted(weights.llama(tokenizer.buffer, { kernels: pythonKernels, disable: switchesNow(), ...engineOptions, ...model.options, ...(activationsNow() ? { activations: activationsNow() } : {}) }));
    took("construct", since(constructStarted));
    const template = manifest.options.template;
    return { template, keptIn: kept.where };
  } finally {
    weights.destroy();
    tokenizer?.buffer.destroy();
  }
}

// checkpoint: the weights (weightsBuffer), bytes long; tokenizer: a PyProxy of the converted tokenizer. Returns why
// nothing was kept, or undefined.
// T156, kept: the file of a model on the GPU alone, written as the conversion came (kept.ts's keeper)
// (T326: longest, the converter's Conversion.longest, kept beside it: the longest context it may be read at)
async function keepConverted(model: Remote, checkpoint: Weights, bytes: number, tokenizer: Bytes, options: Options, longest: number, signal: AbortSignal, kept?: Keeper) {
  const view = tokenizer.getBuffer("u8");
  let vocabulary: Uint8Array<ArrayBuffer>;
  try {
    vocabulary = view.data.slice();
  } finally {
    view.release();
  }
  const manifest = { id: model.id, name: model.name, repo: model.hf.repo, revision: model.hf.revision, bytes, options, saved: Date.now(), longest };
  // under the bits it was converted to, which the worker may have chosen (T115)
  const converted = { ...model, conversion: { ...model.conversion, dtype: options.dtype } };
  // T136: what this model was kept as before its source changed is never used again, and takes the room it needs
  const km = keptModule;
  if (!km) return "kept module not loaded";
  const replaced = await km.replaced(model).catch((error) => {
    console.warn(`kept: could not list replaced model copies (${told(error)}): leaving old copies in place`);
    return [];
  });
  for (const old of replaced) {
    await km.forget(old).catch((error) => {
      console.warn(`kept: could not delete replaced model copy (${told(error)}): old copy remains`);
    });
  }
  // slice() copies: the memory it comes from may grow (and so move) while an await waits
  if (checkpoint.direct) return kept ? kept.finish(manifest, vocabulary) : "the weights went to the GPU alone, and there is no file system here to keep them in as they came";
  // (T329.2.2: table of every layer's inputs; T137: mirrored OPFS conversion finished directly without rewriting)
  if (kept) return kept.finish(manifest, vocabulary);
  return km.keep(converted, manifest, (begin, end) => checkpoint.slice(begin, end), vocabulary, signal);
}

/** The converter's window (llama2_convert), fetched, placed and imported when a model is first converted: most
 * visitors never convert anything. (T367.2: its Python, a window and its parts, is one archive, converter.zip.)
 * templates: and jinja2 with it, for the model's chat template (T397), by a conversion; what only reads with the
 * converter's parts (a vocabulary, a kept model's blocks widened) does not ask for it. T640.14: waited for as NumPy is,
 * and where it does not come the conversion fails as a load without NumPy does (pyodide.ts's templatePackage()). */
export async function converter(signal?: AbortSignal, templates = false) {
  const archive = "converter.zip";
  // (the two at once, and both heard: the first to fail is what is said)
  await Promise.all([templates && templatePackage(pyodide),
                     !llama2_convert && placePython(pyodide, built(archive, signal).then((res) => res.arrayBuffer()), archive)]);
  llama2_convert ??= pyodide.pyimport("llama2_convert");
  return llama2_convert;
}

async function loadKept() {
  keptModule ??= await named(import.meta.url, () => import("../kept.ts"));
  return keptModule;
}

// T697: resolve an unpinned HF revision (e.g. "main") to its current 40-hex commit SHA so partial resume stays safe
async function resolveHubRevision(repo: string, revision: string, signal: AbortSignal): Promise<string | undefined> {
  try {
    const res = await fetch(`https://huggingface.co/api/models/${repo}/revision/${encodeURIComponent(revision)}`, { signal });
    if (!res.ok) return undefined;
    const data: unknown = await res.json();
    return typeof data === "object" && data !== null && "sha" in data && typeof data.sha === "string" ? data.sha : undefined;
  } catch (error) {
    if (signal.aborted) throw error;
    console.warn(`kept: could not resolve ${repo}@${revision} commit (${told(error)}): resume disabled for this run`);
    return undefined;
  }
}

export async function convert(model: OfHuggingFace, signal: AbortSignal, id: number, prefetched?: PrefetchedKept) {
  const remoteModel = isRemote(model) ? model : undefined;
  // T363.5: a model whose conversion keeps its GGUF's blocks as they are (conversion.blocks) runs on the kernels of
  // those, fetched here for it before anything of it is placed (the memory is chosen in the middle of the conversion).
  // A load that does not run on the int8 kernels gets the blocks widened, as a model without the word: another
  // conversion, kept under another name (kept.ts)
  blocksWidenedNow(Boolean(model.conversion?.blocks) && !runsPacked());
  if (model.conversion?.blocks) {
    if (runsPacked()) await blockKernels();
    else model = { ...model, conversion: { ...model.conversion, blocks: false } };
  }
  // (asked for when a conversion first needs it: a module of its own, _astro/kept.<hash>.js. T367.4: where it is not
  // there because the site was updated since this page was opened, that is what is said)
  const keptMod = await loadKept();
  void keptMod.pruneExpiredPartials?.().catch((error) => { console.warn(`kept: prune expired partials failed (${String(error)})`); });
  const kept = remoteModel ? await loadConverted(remoteModel, signal, id, prefetched) : undefined;
  if (kept && !kept.miss) {
    return { fromCache: true, keptIn: kept.keptIn, template: kept.template };
  }
  const keptMiss = kept?.miss;
  await converter(signal, true);
  const started = performance.now();
  // T156: a model that goes on the GPU alone is kept as it comes (nothing holds its weights whole afterwards): a file
  // opened for its int8 conversion (T232: or its ternary one, where the page asked for that) where it may (the choice
  // is the sink's, once the header is known), let go otherwise
  const keptDtype = model.conversion?.dtype ?? "int8";
  // (T329.2.2: and on the kernels of forward.ts, where a table of every layer's inputs stays in that file, which the
  // engine reads its rows from: whether the model has one is known once its header is)
  const mayKeep = Boolean(remoteModel) && (gpuOnlyPossible(keptDtype) || runsPacked());
  const keptModel = remoteModel ? { ...remoteModel, conversion: { ...remoteModel.conversion, dtype: keptDtype } } : undefined;
  // T697: for unpinned revisions (e.g. "main"), resolve the immutable commit SHA once so resume stays corruption-free
  const isPinned = (revision: string) => keptMod.isPinnedRevision?.(revision) ?? /^[0-9a-f]{40}$/i.test(revision);
  const pinnedRevision = keptModel && mayKeep
    ? (isPinned(keptModel.hf.revision)
      ? keptModel.hf.revision
      : await resolveHubRevision(keptModel.hf.repo, keptModel.hf.revision, signal))
    : undefined;
  const resumeRevision = pinnedRevision && isPinned(pinnedRevision) ? pinnedRevision : undefined;
  const partial = keptModel && mayKeep && resumeRevision ? await keptMod.openPartial?.(keptModel, resumeRevision)?.catch((error) => {
    console.warn(`kept: could not check partial conversion (${told(error)}): starting fresh`);
    return undefined;
  }) : undefined;
  // (T380.2: a file that could not be opened is said: the conversion goes on, and a model on the GPU alone is then not
  // kept; T521: and a table of every layer's inputs is held in the memory)
  let keep = mayKeep && keptModel ? await keptMod.keeper(keptModel, Boolean(partial)).catch((error) => {
    console.warn(`kept: no file to keep this model in as it comes (${told(error)}): it is not kept, and a model's table of every layer's inputs is held in the memory`);
    return undefined;
  }) : undefined;
  // (T326: at the context the load asks for, kept.ts's contextOf(): the one place it is chosen. T281: the sink sets the
  // header to fewer positions where the memory holds no more, weights.ts's contextFitted())
  const asked = keptMod.contextOf(model);
  const resumable = Boolean(keep && keptModel && resumeRevision);
  const into = checkpointSink(keep, model, asked, { resuming: Boolean(partial && keep), mirror: resumable }), { sink } = into;
  let keptAsItCame = false, pausedPartial = false;  // keep went to keepConverted or paused on partial failure
  let latestState: { step: number; begin: number; done: number; total: number } | undefined;
  let lastJournalAt = 0;
  const persistPartial = async () => {
    if (!keep || !keptModel || !latestState || !into.bytes || !resumeRevision) return;
    try {
      keep.flush();
    } catch (error) {
      console.warn(`kept: could not flush partial weights (${told(error)})`);
      return;
    }
    await keptMod.savePartial?.(keptModel, {
      id: model.id, name: model.name, dtype: keptDtype, bytes: into.bytes,
      step: latestState.step, begin: latestState.begin, done: latestState.done, total: latestState.total,
    }, resumeRevision).catch((error) => { console.warn(`kept: could not save partial progress (${told(error)})`); });
  };
  let steps: Conduct | undefined, conversion: Conversion | undefined, quantizeRows: Proxy | undefined, readers: Proxy | undefined, resumeProxy: Proxy | undefined, failed;
  // T403: whatever ends the conversion (its end, a file that is not there, the line, a refusal of the converter's, a
  // load cancelled at any moment), the one finally below lets go of the file opened to keep it in and of what the
  // converter holds. The file's handle is the only one its file can have: left open, the next conversion of the
  // model got none and was not kept.
  try {
    // T115: no bits asked for (weightsFor() in src/models.ts asks for six only where the device says it has too little
    // memory): int8 where its forward pass fits a 32-bit memory or the browser has a 64-bit one, six bits where neither
    // (T133), once the header is known
    // (T329.2.2: a table of every layer's inputs not counted where it will stay in the file kept as it comes)
    // (T281: the model's own context, conversion.longest, is the page's to say and not the converter's)
    const conversionAsked = { ...model.conversion };
    delete conversionAsked.longest;
    const converting = { ...conversionAsked, max_seq_len: asked, dtype: model.conversion?.dtype ?? ((header: Parameters<typeof automaticBits>[0], form: Parameters<typeof automaticBits>[1],
      sizes: Parameters<typeof automaticBits>[2]) => automaticBits(header, form, sizes, Boolean(keep))) };
    // T89: quantize() on the SIMD kernels, the same bytes six times faster (none with ?without=kernels); and the
    // readers of the types a file stores its tensors in, the same float32 several times faster: whichever of them has
    // a kernel, by the type's name (the converter's table of them says which. T123: bfloat16; T136: GGUF's Q8_0;
    // T273: the two ternary types, PQ2_0 and PTQ1_0)
    const onKernels = pythonKernels && !switchesNow().includes("kernels") ? pythonKernels : undefined;
    quantizeRows = onKernels ? llm.kernel_quantizer(onKernels) : undefined;
    readers = onKernels && llama2_convert ? llama2_convert.kernel_readers(onKernels) : undefined;
    if (partial && keep) {
      const { step, begin, done, total } = partial.progress;
      resumeProxy = pyodide.toPy({ step, begin, done, total });
    }
    const onState = keep && keptModel && resumeRevision ? (rawState: Dict<Record<string, number>>) => {
      let raw: Record<string, number>;
      try {
        raw = rawState.toJs({ dict_converter: Object.fromEntries });
      } finally {
        rawState.destroy();
      }
      const { step, begin, done, total } = raw;
      if (typeof step !== "number" || typeof begin !== "number" || typeof done !== "number" || typeof total !== "number") {
        throw new Error("Conversion resume state missing numeric step/begin/done/total fields.");
      }
      latestState = { step, begin, done, total };
      const now = performance.now();
      if (now - lastJournalAt >= 5000) {
        lastJournalAt = now;
        void persistPartial();
      }
    } : undefined;
    const make = { ...converting, sink, quantize_rows: quantizeRows, readers, ...(resumeProxy ? { resume: resumeProxy } : {}), ...(onState ? { on_state: onState, state_interval_s: 1.0 } : {}) };
    // T119: the page hears both how much has arrived (and how fast) and how much is converted. With the converted
    // share alone, a slow line looked like a slow conversion: the share moves as fast as the bytes arrive (8 MB/s
    // from Japan, T123), the conversion itself is about 500 MB/s
    let spent = 0, toldAt = 0, toldDone = false, size: number, arrived = 0, converted = 0, firstAt = 0, firstBytes = 0;
    const tell = (now = performance.now()) => {
      const doneEdge = converted >= 1 && !toldDone;
      if (!doneEdge && now - toldAt < 250) {
        return;
      }
      if (doneEdge) {
        toldDone = true;
      }
      toldAt = now;
      const perSecond = firstAt && now > firstAt + 1000 ? ((arrived - firstBytes) / (now - firstAt)) * 1000 : undefined;
      postMessage({ type: "progress", load: id, received: arrived, total: size, converted, perSecond } satisfies Progress);
    };
    const progress: Arriving = {
      of(total) {
        size = total;
      },
      arriving(received) {
        if (!firstAt) {
          [firstAt, firstBytes] = [performance.now(), received];
        }
        arrived = received;
        tell();
      },
      converting(feed) {
        // T84: the time Python spends converting, apart from the time spent waiting for the download
        const began = performance.now();
        converted = feed();
        spent += performance.now() - began;
        tell();
      },
    };
    // T374.2.1: Python conducts (src/python/convert/conduct.py), the worker answers (conduct.ts): from huggingface.co, or
    // (T374.2.2) from the Files of a folder of the visitor's disk, which the model has beside the names of its files
    const { files, ...listed } = model.hf;
    const { listed: prepared } = resolveSplitGgufWeights(listed, files);
    steps = conductOf(prepared, make);
    const hubOrFolder = remoteModel ? fromHub(remoteModel.hf, signal, progress) : files ? fromFolder(files, signal, progress) : (() => { throw new Error("missing local model files"); })();
    conversion = await answered(steps, hubOrFolder, signal);
    took("download", since(started));
    took("convert", spent / 1000);

    const constructStarted = performance.now();
    // every one of these proxies keeps its Python object alive: none may be left behind (the checkpoint went to
    // weights, through the sink)
    const proxies: [Dict<Options>, Bytes, Dict<Record<string, Widened>>] = [conversion.options, conversion.tokenizer, conversion.widened];
    let kept, template, widened, innerOk = false;
    try {
      const options = proxies[0].toJs({ dict_converter: Object.fromEntries });
      widened = proxies[2].toJs({ dict_converter: Object.fromEntries });
      // template is for the page (the format of one turn), not for the engine
      template = options.template;
      const engineOptions = { ...options };
      delete engineOptions.template;
      await weightsDrained();  // (T156)
      signal.throwIfAborted();
      // (T476: what the conversion's sink placed the weights in, which a conversion that came this far has: taken once)
      const placed = into.weights;
      if (!placed) throw new Error("conversion sink produced no weights");
      adopted(placed.llama(proxies[1], { kernels: pythonKernels, disable: switchesNow(), ...engineOptions, ...model.options, ...(activationsNow() ? { activations: activationsNow() } : {}) }));
      took("construct", since(constructStarted));
      // (the review of T156: a model not on the GPU alone is kept from its memory, as before (keep()): the file opened
      // for it as it came goes first. Its open handle refused keep()'s, and its drop() in the finally below removed what
      // keep() wrote: every conversion of a browser with a GPU adapter was kept no more, run 36344754761)
      const keepAsIs = Boolean(keep && (placed.direct || placed.hole || (resumable && options.dtype === keptDtype)));
      if (keep && !keepAsIs) {
        await keep.drop();
        keep = undefined;
      }
      if (remoteModel) {
        postMessage({ type: "status", load: id, text: `${remoteModel.name}: keeping the converted model...` } satisfies Status);
        keptAsItCame = keepAsIs;
        kept = await keepConverted(remoteModel, placed, into.bytes, proxies[1], options, conversion.longest, signal, keepAsIs ? keep : undefined);
      }
      innerOk = true;
    } finally {
      let proxyWrong;
      for (const proxy of proxies) {
        try {
          proxy.destroy();
        } catch (error) {
          proxyWrong ??= { error };
        }
      }
      if (proxyWrong && innerOk) {
        throw proxyWrong.error;
      }
    }
    return { fromCache: false, notKept: kept, keptMiss, template, widened };
  } catch (error) {
    failed = { error };
    const aborted = signal.aborted || (error instanceof Error && error.name === "AbortError");
    if (!aborted && keep && latestState && latestState.done > 0 && latestState.done < latestState.total) {
      await persistPartial();
      try {
        keep.pause();
        pausedPartial = true;
      } catch (pauseError) {
        console.warn(`kept: could not pause partial file (${told(pauseError)}): dropping partial handle`);
      }
    }
    throw error;
  } finally {
    // T407: every one of these, whatever the others throw (the file kept as it came, T156, where it was not the one
    // kept; the place of the weights: the engine keeps what it needs of the checkpoint alive, the rest goes with it,
    // and a feed that failed leaves no Python buffer of the model's size behind, T145; the conduct where it stands,
    // closed (it holds the conversion it was making), then its proxy; the conversion; the kernels' two). What the
    // conversion itself failed with is what is thrown, and never what letting go failed with after it (a cancelled
    // load stays one); after a conversion that ended well, the first of those failures is
    let wrong;
    for (const release of [() => (keptAsItCame || pausedPartial ? undefined : keep?.drop()), () => into.release(), () => steps?.return(), () => steps?.destroy(),
      () => conversion?.destroy(), () => quantizeRows?.destroy(), () => readers?.destroy(), () => resumeProxy?.destroy()]) {
      try {
        await release();
      } catch (error) {
        wrong ??= { error };
      }
    }
    if (wrong && !failed) {
      throw wrong.error;
    }
  }
}
import { fetchHead } from "./head.ts";
export const fetchHeadFromHub = fetchHead;
