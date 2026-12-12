// contracts/python.ts (T368.3): what the model's worker has of Pyodide and of the site's Python. Types alone: nothing
// of this file is in what a browser gets (it is read with `import type`).
//
// Pyodide is loaded at run time, the latest release (policy 2: src/runtime/worker/pyodide.ts resolves the version), so
// no version of it is written anywhere, and none is here: these are the few members the worker calls, as it calls
// them, and not Pyodide's own declarations (npm's pyodide is what the tools run, and is in no bundle). A member the
// worker comes to call is added here.
// What Python hands JavaScript is a proxy: it keeps its Python object alive until destroy() (AGENTS.md: a proxy left
// behind held a model's weights). The engine's and the converter's windows (src/python/llm.py,
// llama2_convert.py) and the conduct (convert/conduct.py) are read through such proxies, by the names below.
//
// The other end is Python, which no compiler reads with this: tests/contracts/contracts-check.ts holds every name of
// EngineWindow, ConverterWindow and ConductModule to a name of that module's file, and the members of Llama to
// src/python/engine/. The values (what a call takes and gives) are held by what runs the worker on the real Python:
// tests/smoke.ts, tests/worker/worker-fetches-check.ts, the browsers.
import type { Stats } from "./messages.ts";
import type { Dtype, Form } from "./form.ts";
import type { Tensors } from "./plan.ts";
import type { Request } from "./conduct.ts";

/** Pyodide `PyProxy` handle; callers must invoke `destroy()` to release the pinned Python object. */
export type Proxy = { destroy(): void };

/** Zero-copy view into Python buffer memory (`getBuffer("u8")`); invalidated on WASM growth and must be `release()`d. */
export type View = { data: Uint8Array<ArrayBuffer>; release(): void };

/** Proxy for a Python byte-buffer object (`bytes`, `bytearray`, or NumPy `uint8` array). */
export type Bytes = Proxy & { getBuffer(type: "u8"): View };

/** Proxy for a Python `dict` convertible to a plain JS object `T` via `Object.fromEntries`. */
export type Dict<T> = Proxy & { toJs(options: { dict_converter: typeof Object.fromEntries }): T };

/** Proxy for a Python `list` or `tuple` convertible to a JS array `T`. */
export type List<T> = Proxy & { toJs(options?: { depth: number }): T };

/** Proxy for a Python generator yielding `Given` values, accepting `Sent` via `next()`, and closing via `return()`. */
export type Generator<Given, Sent = undefined> = Proxy & { next(sent?: Sent): { done?: boolean; value: Given }; return(): unknown };

/** Model initialization/conversion options bag combining `Form` fields, optional `dtype`/`template`, and Python pass-through keys. */
export type Options = Partial<Form> & { dtype?: Dtype; template?: string } & Record<string, unknown>;

/** Proxy for `engine/model.py`'s `Llama` instance; callers must `release()` (if present) and `destroy()` on unload. */
export type Llama = Proxy & {
  // the engine's word of how it runs ("NumPy", "int8, relaxed SIMD"...)
  backend: string;
  seq_len: number;
  bos: number;
  // generate(prompt, **settings): a piece of text a step (engine/generation.py)
  generate: { callKwargs(prompt: string, settings: object): Generator<string> };
  // the stats of the last generation, once its generator is closed
  stats: Dict<Stats>;
  tokenizer: { encode(text: string): List<number[]> };
  // what an engine outside Python holds (forward.ts's, its threads, the GPU's worker): a promise where there is a
  // GPU's worker to wait for; no such method where NumPy runs the model
  release?(): Promise<unknown> | undefined;
};

/** Common runtime interface shared by loaded inference engines (`Llama` and `engine/translating.py`'s `Translation`). */
export type Answering = Pick<Llama, "backend" | "seq_len" | "generate" | "stats" | "release" | "destroy">;

/** Proxy for `src/python/engine/translating.py` exposing Firefox Translations model construction. */
export type TranslatingModule = Proxy & {
  translation: { callKwargs(model: Bytes, source: Bytes, target: Bytes, language: string, options: { kernels?: string; disable?: string[]; sentences?: (text: string) => string[]; shortlist?: Bytes }): Answering };
};

/** Structured progress/control event tuple emitted by `engine/document.py`'s `page_translation()`. */
export type Translated = ["chunk", number, number] | ["withdrawn", number] | ["cut", string];

/** Proxy for `src/python/engine/document.py` streaming chunked document translation. */
export type DocumentModule = Proxy & {
  page_translation: { callKwargs(model: Answering, text: string, asked: object): Generator<string | List<Translated>> };
};

/** Proxy for `src/python/engine/mmproj.py` providing multimodal image/video preprocessing and generation. */
export type VisionModule = Proxy & {
  prepare_vision_inputs(rgba: Bytes, width: number, height: number, mmproj: Bytes): Dict<Record<string, unknown>>;
  generate_with_embeddings: { callKwargs(model: Answering, prompt: string, embeddings: Bytes, numTokens: number, projectionDim: number, settings: object): Generator<string> };
  generate_with_image: { callKwargs(model: Answering, prompt: string, rgba: Bytes, width: number, height: number, mmproj: Bytes, settings: object): Generator<string> };
  generate_with_video: { callKwargs(model: Answering, prompt: string, frames: Bytes[], width: number, height: number, mmproj: Bytes, settings: object): Generator<string> };
};

/** Proxy for `src/python/llm.py`, the worker's entry point for model construction and checkpoint tensor layout queries. */
export type EngineWindow = Proxy & {
  // Llama(checkpoint, tokenizer, **options): checkpoint is None where the weights are outside Python (external=)
  Llama: { callKwargs(checkpoint: Bytes | null, tokenizer: Bytes, options: Options & { external?: unknown; kernels?: string; disable?: string[] }): Llama };
  // T89: the quantizer on the SIMD kernels (a callable the converter takes as quantize_rows)
  kernel_quantizer(kernels: string): Proxy;
  OUTLIER_CHANNELS: number;
  external_tensors(header: readonly number[], dtype: Dtype, form?: Partial<Form> & Record<string, unknown>): Dict<Tensors>;
  // T363.5: how many weights of a checkpoint's matrices its dtype itself packs, where its form gives rows kinds of their own
  dtype_weights(header: readonly number[], dtype: Dtype, form?: Partial<Form> & Record<string, unknown>): number;
  // the dtype of a legacy file of so many bytes, by its header and its form; ValueError where it is none
  checkpoint_dtype(header: readonly number[], size: number, form?: Partial<Form> & Record<string, unknown>): Dtype;
};

/** Proxy for `src/python/llama2_convert.py` exposing SIMD kernel readers for quantized checkpoint conversion. */
export type ConverterWindow = Proxy & {
  // T273: the readers of the stored types that have a kernel, by the type's name
  kernel_readers(kernels: string): Proxy;
};

/** Proxy for `convert/conversion.py`'s `Conversion` result carrying emitted options, tokenizer bytes, widening stats, and `longest` context. */
export type Conversion = Proxy & { options: Dict<Options>; tokenizer: Bytes; widened: Dict<Record<string, Widened>>; longest: number };

/** Execution backend that widened a quantized tensor type during conversion (`"kernel"` SIMD or `"NumPy"` fallback). */
export type Widened = "kernel" | "NumPy";

/** Proxy for `src/python/convert/conduct.py` creating the conversion request generator. */
export type ConductModule = Proxy & { conduct: Proxy & { callKwargs(hf: Proxy, make: object): Conduct } };

/** Generator proxy yielded by `ConductModule.conduct`, emitting `Request` tuples until `"done"` or `"missing"`. */
export type Conduct = Generator<List<Request>, unknown>;

/** Streaming checkpoint writer passed to Python `Writer(sink=)`: `open()` initializes header/form before sequential `write()` chunks. */
export type Sink = {
  open(bytes: number, header: List<number[]>, dtype: Dtype, form: Dict<Partial<Form> & Record<string, unknown>>): void;
  write(offset: number, array: Bytes): void;
};

/** Minimal subset of the runtime Pyodide instance API invoked by the model worker. */
export type Pyodide = {
  version: string;
  pyimport(name: "llm"): EngineWindow;
  pyimport(name: "llama2_convert"): ConverterWindow;
  pyimport(name: "convert.conduct"): ConductModule;
  pyimport(name: "engine.translating"): TranslatingModule;
  pyimport(name: "engine.document"): DocumentModule;
  pyimport(name: "engine.mmproj"): VisionModule;
  globals: { get(name: "bytearray"): (size: number) => Bytes };
  toPy(value: unknown): Proxy;
  runPython(code: string): unknown;
  // (an archive's bytes: a Node Buffer is refused)
  unpackArchive(bytes: ArrayBuffer, format: "zip"): void;
  loadPackage(name: string, options?: { checkIntegrity?: boolean; messageCallback?: (message: string) => void }): Promise<unknown>;
  FS: { writeFile(path: string, data: Uint8Array): void };
  // Emscripten's module: its memory, which only grows
  _module?: { HEAPU8?: { length: number } };
};

/** Loader module shape for `pyodide.mjs` providing `loadPyodide()`. */
export type PyodideModule = { loadPyodide(): Promise<Pyodide> };
