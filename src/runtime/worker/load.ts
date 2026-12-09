// worker/load.ts (T350): the load of a model, whichever kind it is, up to the ready it reports, with the software
// threads and the GPU's report that follow it.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { pyodide, pythonKernels, pyodideAt, benchPage, runtimeReady, forwardReady, forwardModule, jsKernels, blockKernels } from "./runtime.ts";
import { threadsRequest, switchesNow, activationsNow } from "./request.ts";
import { llama, engineNow, adopted, letGo } from "./loaded.ts";
import { since, took, secondsSoFar, loadStarted } from "./clock.ts";
import { pythonBuffer, weightsBuffer, loadBegan, runsPacked, rowsReady } from "./weights.ts";
import { weightsDrained, gpuOnlyReady, gpuOnlyGaveUp } from "./alone.ts";
import { weightsBytes } from "./pool.ts";
import { sourceOf, headerInts } from "./sources.ts";
import type { SourceKind } from "./sources.ts";
import { convert, converter, prefetchKept } from "./convert.ts";
import { translated } from "./translate.ts";
import { lastLine, told, errorMessage } from "../failure.ts";
import { selectBootPath } from "../pyodide-optional.ts";
import { checkpointDtype } from "../checkpoint-dtype.ts";
import { checkTokenizerBin } from "../tokenizer-bin.ts";
import { canBootNativeLlama } from "../native-llama.ts";
import type { BootDecision, ModelSourceKind } from "../pyodide-optional.ts";
import type { Options } from "../contracts/python.ts";
import type { GpuChose, GpuSaid, Listed, OfHuggingFace, OfThisSite, OfTwoFiles, OfTwoUrls, Ready, Status, Threads, ThreadsCompared } from "../contracts/messages.ts";

// The legacy format carries no metadata, but its header fixes the size of a float32, a float16 and an int8 file.
// A file that is none of them is refused before it is read, and so is a tokenizer.bin of another vocabulary.
function localOptions(model: OfThisSite | OfTwoFiles | OfTwoUrls, vocabulary: Uint8Array, head: Uint8Array): Options {
  // T872.1: validate header/size dtype and tokenizer.bin in pure TypeScript without Pyodide
  const ints = headerInts(head);
  if (model.bytes == null) throw new Error("missing model byte size");
  const dtype = checkpointDtype(ints, model.bytes, model.options ?? {});
  checkTokenizerBin(vocabulary, ints);
  return { ...model.options, dtype };
}

// T806.3: classify the active model source into a Pyodide-optional boot decision
let lastBootDecision: BootDecision | undefined;

export function classifyModelSource(model: Listed, opfsCached = false): ModelSourceKind {
  if (opfsCached) return "opfs-cached";
  if (model.hf) {
    const ggufWeight = typeof model.hf.weights === "string" && model.hf.weights.toLowerCase().endsWith(".gguf");
    const ggufFile = Boolean(model.hf.files?.some((file) => file.name.toLowerCase().endsWith(".gguf")));
    if (model.conversion?.blocks || ggufWeight || ggufFile) return "gguf-direct";
    return "hf-safetensors";
  }
  return "site-binary";
}

export const bootDecisionNow = () => lastBootDecision;

export async function load(model: Listed, signal: AbortSignal, id: number): Promise<void> {
  signal.throwIfAborted();
  loadStarted();  // (T460)
  lastBootDecision = selectBootPath(classifyModelSource(model));
  // (T156: the adapter before any weights are placed, and the GPU's worker of a model on the GPU alone let go before it
  // was built: weights.ts)
  await loadBegan(model);
  // let go of the previous model first, so that two never have to fit in memory (loaded.ts)
  await letGo(signal);
  // T641.4: a model of Hugging Face is converted, every other kind's checkpoint is read as it is (its kind: sources.ts's
  // SOURCES, which says what follows its ready); either says what its ready says besides. T648.4: a translation model
  // is none of them, and is read by translate.ts
  let kind: SourceKind | undefined, said;
  try {
    said = model.translation ? await translated(model, signal, id)
      : model.hf ? await converted(model, signal, id) : await checkpointLoaded(model, (kind = sourceOf(model)), signal, id);
  } catch (error) {
    // T491 (the owner, 2026-11-26): the GPU's worker of a model on the GPU alone went before its engine was built (it
    // did not start, or took nothing for 60 s): the load gave up as soon as that was known, and the model is loaded
    // again on the CPU, from what this one kept or cached where it can (a kept conversion, the Cache API's parts)
    if (signal.aborted || !gpuOnlyGaveUp(model)) {
      await letGo();
      throw error;
    }
    return load(model, signal, id);
  }
  const abortIfCancelled = async () => {
    if (!signal.aborted) return;
    await letGo();
    signal.throwIfAborted();
  };
  const gpuOk = await gpuOnlyReady(model, id, engineNow());
  await abortIfCancelled();
  if (!gpuOk) return load(model, signal, id);  // T156: the GPU failed on it alone
  // T329.2.2: its table was not all kept as it came (only a conversion keeps a table as it comes: always true for the others)
  if (!rowsReady(model)) return load(model, signal, id);
  await startThreads(model);
  await abortIfCancelled();
  const loaded = llama;
  if (!loaded) throw new Error("model not loaded");
  postMessage({
    type: "ready", load: id, pyodide: pyodide?.version, backend: loaded.backend, seq_len: loaded.seq_len,
    seconds: secondsSoFar(), heap: heapBytes(), threads: threadsNow(), gpu: watchGpu(id), ...said,
  } satisfies Ready);
  kind?.ready?.();
}

// A model of Hugging Face, converted in the worker (convert.ts), which adopts the model it builds
async function converted(model: OfHuggingFace, signal: AbortSignal, id: number) {
  postMessage({ type: "status", load: id, text: `${model.name}: ${model.hf.repo ? "fetching from Hugging Face and converting" : "converting"}...` } satisfies Status);
  // T396: open kept conversion + start reading first 8 MiB part and tokenizer in parallel with Pyodide startup
  const started = performance.now();
  const prefetchedPromise = prefetchKept(model);
  await runtimeReady();
  signal.throwIfAborted();
  const prefetched = await prefetchedPromise;
  signal.throwIfAborted();
  if (prefetched?.kept?.where === "opfs") lastBootDecision = selectBootPath(classifyModelSource(model, true));
  const result = await convert(model, signal, id, prefetched);
  if (result.fromCache && result.keptIn === "opfs") lastBootDecision = selectBootPath("opfs-cached");
  return { ...result, ...(result.fromCache ? { overlapped: pyodideAt > started } : {}) };
}

// A llama2.c checkpoint and its tokenizer.bin, of whichever kind (sources.ts's SOURCES), read into the place of its
// weights and adopted as the model loaded now
async function checkpointLoaded(model: OfThisSite | OfTwoFiles | OfTwoUrls, kind: SourceKind, signal: AbortSignal, id: number) {
  postMessage({ type: "status", load: id, text: `${kind.verb} ${model.name}...` } satisfies Status);
  const downloadStarted = performance.now();
  const { checkpoint, tokenizer: tokenizerBytes, header } = await kind.opened(signal, id);
  tokenizerBytes.catch(() => {});
  let options, weights, useNative = false;
  try {
    // T872.2.1/T883.1.1: validate header, dtype, and tokenizer.bin in pure TS before waiting on Pyodide
    const head = await header();  // the checkpoint's header (T115)
    const vocabulary0 = new Uint8Array(await tokenizerBytes);
    options = kind.options ?? localOptions(model, vocabulary0, head);
    signal.throwIfAborted();
    useNative = canBootNativeLlama(options) && !activationsNow() && !switchesNow().includes("kernels");
    await (useNative ? forwardReady() : runtimeReady());
    signal.throwIfAborted();
    // T363.5: a checkpoint whose options give rows the kinds of llama.cpp's blocks (a visitor's file with its settings)
    // runs on the kernels of those, fetched for it; where NumPy computes, the readers of the blocks are the converter's
    if (forwardModule?.takesBlocks(options?.kinds)) await (runsPacked() ? blockKernels() : converter(signal));
    if (model.bytes == null) throw new Error("missing model byte size");
    if (useNative && (!jsKernels || switchesNow().includes("kernels"))) {
      useNative = false;
      await runtimeReady();
      signal.throwIfAborted();
    }
    weights = weightsBuffer(model.bytes, headerInts(head), options);
    if (useNative && !weights.llamaNative) {
      useNative = false;
      await runtimeReady();
      signal.throwIfAborted();
    }
  } catch (error) {
    // T129 (3): a load that ends before its weights have a place (the runtime never came, the file is none the engine
    // takes, the memory said no) fetches no more of the model, as a part that failed for good stops the others. What
    // was queued for the memory goes with the download
    checkpoint.stop?.(error);
    throw error;
  }
  let tokenizer;
  try {
    await checkpoint.into(weights.write);
    const vocabulary = new Uint8Array(await tokenizerBytes);
    await weightsDrained();  // (T156: a model on the GPU alone: every byte of its layers there)
    signal.throwIfAborted();
    // what the source itself measured: the bytes, without the wait for Pyodide that into() may have spent
    took("download", checkpoint.seconds ?? since(downloadStarted));

    // from here to the end nothing waits, so no other message gets in between
    const constructStarted = performance.now();
    try {
      if (useNative && weights.llamaNative) {
        adopted(weights.llamaNative(vocabulary, options));
      } else {
        tokenizer = pythonBuffer(vocabulary.length);
        tokenizer.write(0, vocabulary);
        adopted(weights.llama(tokenizer.buffer, { kernels: pythonKernels, disable: switchesNow(), ...options, ...(activationsNow() ? { activations: activationsNow() } : {}) }));
      }
    } catch (err) {
      if (!kind.misread) {
        throw err;
      }
      throw new Error(kind.misread(lastLine(errorMessage(err))));
    }
    took("construct", since(constructStarted));
  } finally {
    weights.destroy();
    tokenizer?.buffer.destroy();
  }
  return { overlapped: checkpoint.overlapped === true && pyodideAt > downloadStarted };
}

// The number of threads of the model just loaded (stage 2): ?threads=N fixes it; a count the page remembers for
// this device and model is used (and checked now and then); else forward.ts finds it while generating, from the
// number of logical cores, and the page is told the answer to remember. The software threads of the starting count
// are started and warmed here, before the model is ready.
// T661: where ?threads=N is not reached, the console is told why (a run of T84 wrote on one thread where ?threads=4
// asked, and nothing said why). Nothing is said of the count a search finds: that is no failure
async function startThreads(model: Listed) {
  const engine = engineNow();
  const { fixed = 0, remembered = 0, hint = 1 } = threadsRequest ?? {};
  if (!engine?.findThreads) {
    // (no engine of forward.ts's: the NumPy engine computes the model, or a translation model's kernels, on one thread)
    if (fixed > 1) console.warn(`threads: ?threads=${fixed} was not reached (${model.translation ? "a translation model runs on one thread" : "NumPy computes this model"}): one thread`);
    return 1;
  }
  try {
    if (fixed) {
      const count = await engine.setThreads(fixed);
      if (count < fixed) console.warn(`threads: ?threads=${fixed} was not reached (${engine.threadsShort ?? "the engine said no reason"}): ${count} thread${count === 1 ? "" : "s"}`);
      return count;
    }
    return await engine.findThreads({ from: hint, remembered,
      chose: (count) => postMessage({ type: "threads", model: model.id, count, from: remembered ? "remembered" : "hint", hint } satisfies Threads),
      compared: (verdict) => postMessage({ type: "threads-compared", model: model.id, ...verdict } satisfies ThreadsCompared) });
  } catch (error) {
    // (T380.2: said. The model is ready all the same, on one thread)
    console.warn(`threads: the software threads did not start (${told(error)}): one thread`);
    engine.stopThreads?.();
    return 1;
  }
}
export const threadsNow = () => engineNow()?.threads ?? 1;

// T135, T148: what the status line says of the GPU as the model is ready (nothing waits for the GPU: the model runs on
// the CPU until the GPU is ready, and the prompts go where they are faster from then on, forward.ts). Once the layers
// are on the GPU, or it is known that they will not be, the page is told { type: "gpu", note, ... } (what the GPU
// chose, and how long it took: the page shows it and remembers the shaders for the next visit). A load let go of
// meanwhile says it too; the page drops what is not of its latest load.
// (T368.3: the message is cast, not held: tsc reads what is spread in or not as every key being there or not, each by itself)
function watchGpu(id: number) {
  const engine = engineNow();
  if (!engine) return "prompts on the CPU (the NumPy engine runs this model)";
  // (the words of an engine without a GPU's side are the engine's: forward/reasons.ts, which this file cannot read)
  if (!engine.gpu) return `prompts on the CPU (${benchPage ? "the benchmark times the CPU" : engine.gpuWhyNot})`;
  engine.gpu.then((note) => engineNow() === engine && postMessage({ type: "gpu", load: id, note, ...(engine.gpuReady ?? {}) } as GpuChose | GpuSaid));
  return engine.gpuStatus ?? "prompts on the GPU";
}

/** The size of Pyodide's WebAssembly memory, which only grows; undefined before Pyodide is there. */
export function heapBytes() {
  const python = pyodide?._module?.HEAPU8?.length;
  // T93: the weights and the forward pass have a memory of their own, outside Pyodide's
  const weights = weightsBytes();
  return python === undefined ? (weights > 0 ? weights : undefined) : python + weights;
}
