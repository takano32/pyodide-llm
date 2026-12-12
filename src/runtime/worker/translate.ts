// worker/translate.ts (T648.4): the load of a translation model of this site (Firefox Translations', `make models`),
// which answers a text with its translation. Its model's file comes as a checkpoint of this site does (sources.ts's
// download(): parts of 8 MiB in parallel, kept in the Cache API, while Pyodide loads) into a bytearray of Python's, and
// its vocabularies whole; Python's engine/translating.py makes the translator of the bytes (engine/marian.py reads the
// model where it is, engine/translation.py translates, its affines on the SIMD kernel affine_q8), which answers by a
// Llama's names (contracts/python.ts's Answering): worker.ts's generate() runs it as it runs a Llama.
// The vocabularies are sentencepiece models, which the converter's Python reads: its archive is placed first
// (by convert.ts, as a conversion places it). The source's sentences are cut here, by the browser's
// Intl.Segmenter, as Firefox cuts a text before it translates; Python asks for them with every answer. T650: an entry
// that names its shortlist has it come as the model does (its progress unsaid) and handed to Python, which then
// writes the output layer's rows of the source's shortlist alone.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import type { OfTranslation, Sampled, Status, Translate } from "../contracts/messages.ts";
import type { Answering, Proxy } from "../contracts/python.ts";
import { onGpuAlone } from "./alone.ts";
import { since, took } from "./clock.ts";
import { converter } from "./convert.ts";
import { adopted } from "./loaded.ts";
import { root, switchesNow } from "./request.ts";
import { pyodide, pyodideAt, pythonKernels, runtimeReady } from "./runtime.ts";
import { download, tokenizerAt } from "./sources.ts";
import { pythonBuffer } from "./weights.ts";

const requireNonEmptyString = (value: string, label: string): string => {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error(`${label} must be a non-empty string.`);
  }
  return value;
};

const requireSafePathPart = (value: string, label: string): string => {
  const text = requireNonEmptyString(value, label);
  if (text.includes("..") || text.startsWith("/") || text.includes("\\") || text.includes("\0")) {
    throw new Error(`${label} contains unsafe path characters.`);
  }
  return text;
};

const requirePositiveInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireNonNegativeInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer, got ${String(value)}.`);
  }
  return value;
};

/** The sentences of a text in a language, every character of it in one of them (Intl.Segmenter's; where a browser has
 * none, the text is one) */
export function sentencesOf(language: string) {
  const tag = requireNonEmptyString(language, "language").trim();
  if (typeof Intl.Segmenter !== "function") {
    return (text: string) => {
      if (typeof text !== "string") throw new Error("sentencesOf input must be a string.");
      return text.length === 0 ? [] : [text];
    };
  }
  let segmenter: Intl.Segmenter;
  try {
    segmenter = new Intl.Segmenter(tag, { granularity: "sentence" });
  } catch (error) {
    throw new Error(`Invalid language tag for sentencesOf: ${JSON.stringify(language)} (${String(error)}).`);
  }
  return (text: string) => {
    if (typeof text !== "string") throw new Error("sentencesOf input must be a string.");
    return Array.from(segmenter.segment(text), ({ segment }) => segment);
  };
}

/** A translation model loaded and adopted as the model loaded now; what its ready says besides (no GPU: "") */
export async function translated(model: OfTranslation, signal: AbortSignal, id: number) {
  if (!signal || typeof signal.throwIfAborted !== "function") {
    throw new Error("translated requires a valid AbortSignal.");
  }
  signal.throwIfAborted();
  requireNonNegativeInt(id, "load id");
  if (!model || !model.translation) {
    throw new Error("translated requires a translation model descriptor.");
  }
  const modelName = requireNonEmptyString(model.name, "model.name");
  const modelBytes = requirePositiveInt(model.bytes, "model.bytes");
  const { folder, model: file, source, target, from, to, shortlist } = model.translation;
  const safeFolder = requireSafePathPart(folder, "translation.folder");
  const safeFile = requireSafePathPart(file, "translation.model");
  const safeSource = requireSafePathPart(source, "translation.source");
  const safeTarget = requireSafePathPart(target, "translation.target");
  const fromLang = requireNonEmptyString(from, "translation.from");
  const toLang = requireNonEmptyString(to, "translation.to");
  if (shortlist) {
    requireSafePathPart(shortlist.file, "translation.shortlist.file");
    requirePositiveInt(shortlist.bytes, "translation.shortlist.bytes");
  }

  postMessage({ type: "status", load: id, text: `Downloading ${modelName}...` } satisfies Status);
  const started = performance.now();
  const checkpoint = download({ checkpoint: `translations/${safeFolder}/${safeFile}`, bytes: modelBytes }, signal, id);
  const listed =
    shortlist &&
    download({ checkpoint: `translations/${safeFolder}/${shortlist.file}`, bytes: shortlist.bytes }, signal, id, false);
  const vocabulary = (name: string) =>
    tokenizerAt(new URL(`models/translations/${safeFolder}/${name}`, root), name, signal);
  const vocabularies = Promise.all([vocabulary(safeSource), safeSource === safeTarget ? undefined : vocabulary(safeTarget)]);
  vocabularies.catch(() => {});
  let weights: ReturnType<typeof pythonBuffer>;
  try {
    await runtimeReady();
    signal.throwIfAborted();
    await converter(signal);
    signal.throwIfAborted();
    weights = pythonBuffer(modelBytes);
  } catch (error) {
    checkpoint.stop(error);
    listed?.stop(error);
    throw error;
  }
  const proxies: Proxy[] = [weights.buffer];
  let primaryFailed = false;
  try {
    await checkpoint.into(weights.write);
    const lex = shortlist && pythonBuffer(shortlist.bytes);
    if (lex) {
      proxies.push(lex.buffer);
      if (listed) await listed.into(lex.write);
    }
    const [sourceBytes, targetBytes] = await vocabularies;
    signal.throwIfAborted();
    if (!sourceBytes || sourceBytes.byteLength === 0) {
      throw new Error(`Empty source vocabulary for ${modelName} (${safeSource}).`);
    }
    if (targetBytes !== undefined && targetBytes.byteLength === 0) {
      throw new Error(`Empty target vocabulary for ${modelName} (${safeTarget}).`);
    }
    took("download", checkpoint.seconds ?? since(started));
    const made = performance.now();
    // (the vocabularies as bytearrays of Python's: one for both where the model has one)
    const bytearray = (bytes: ArrayBuffer) => {
      const placed = pythonBuffer(bytes.byteLength);
      placed.write(0, new Uint8Array(bytes));
      proxies.push(placed.buffer);
      return placed.buffer;
    };
    const words = bytearray(sourceBytes);
    const others = targetBytes ? bytearray(targetBytes) : words;
    const translatingMod = pyodide.pyimport("engine.translating");
    proxies.push(translatingMod);
    const llama = translatingMod.translation.callKwargs(weights.buffer, words, others, toLang, {
      kernels: pythonKernels,
      disable: switchesNow(),
      sentences: sentencesOf(fromLang),
      ...(lex && { shortlist: lex.buffer }),
    });
    try {
      adopted({ llama });
    } catch (error) {
      llama.destroy();
      throw error;
    }
    took("construct", since(made));
  } catch (error) {
    primaryFailed = true;
    checkpoint.stop(error);
    listed?.stop(error); // (the shortlist's download stops with the model's that failed)
    throw error;
  } finally {
    let cleanupError: unknown = null;
    for (let i = proxies.length - 1; i >= 0; i--) {
      try {
        proxies[i].destroy();
      } catch (error) {
        if (cleanupError === null) cleanupError = error;
      }
    }
    if (!primaryFailed && cleanupError !== null) throw cleanupError;
  }
  return { overlapped: pyodideAt > started, gpu: "" };
}

/** T669: a PLaMo 3 Translate's translation of a text as the page asks for it (engine/document.py's page_translation():
 * a chunk at a time, each a run of its own, so an answer's steps, echo and thought are not the page's to say; the
 * sampling settings are). A model on the GPU alone is said to be (its DRY's try is left out). A generator of Python's,
 * which worker.ts's generate() runs. */
export function translating(model: Answering, text: string, translate: Translate, settings: Sampled & { echo?: boolean }) {
  if (!model) {
    throw new Error("translating requires a loaded model.");
  }
  if (typeof text !== "string") {
    throw new Error("translating requires a string text.");
  }
  if (!translate || typeof translate !== "object") {
    throw new Error("translating requires translation options.");
  }
  requireNonEmptyString(translate.target, "translate.target");
  if (!settings || typeof settings !== "object") {
    throw new Error("translating requires sampling settings.");
  }
  const { steps: _steps, echo: _echo, thinking: _thinking, ...sampling } = settings;
  const document = pyodide.pyimport("engine.document");
  try {
    return document.page_translation.callKwargs(model, text, { ...sampling, ...translate, alone: onGpuAlone() });
  } finally {
    document.destroy();
  }
}
