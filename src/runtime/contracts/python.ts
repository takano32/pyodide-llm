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

// what keeps a Python object alive until it is let go of
export type Proxy = { destroy(): void };
// Python's bytes as JavaScript sees them in place (getBuffer("u8")): a view that dies when Pyodide's memory grows,
// so it is taken anew for every use and released
export type View = { data: Uint8Array<ArrayBuffer>; release(): void };
// a bytearray, a bytes, a NumPy array of bytes
export type Bytes = Proxy & { getBuffer(type: "u8"): View };
// a dict, read as an object; a list or a tuple, read as an array
export type Dict<T> = Proxy & { toJs(options: { dict_converter: typeof Object.fromEntries }): T };
export type List<T> = Proxy & { toJs(options?: { depth: number }): T };

// A generator of Python's as JavaScript has it: next(sent) is send(sent); return() closes it (its finally runs)
export type Generator<Given, Sent = undefined> = Proxy & { next(sent?: Sent): { done?: boolean; value: Given }; return(): unknown };

// what an engine is made with besides its files, and what a conversion says of the model it made (its options): the
// form (contracts/form.ts), the dtype, and whatever else the two Pythons hand one another by name (the tokenizer's
// kind, the stop tokens, RoPE's scaling...), which JavaScript carries and does not read. template: a conversion's,
// for the page (the format of one turn), taken out before the engine gets the rest
export type Options = Partial<Form> & { dtype?: Dtype; template?: string } & Record<string, unknown>;

// Python's Llama (src/python/engine/model.py) of the model that is loaded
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

// T648.4: what the worker reads of the model loaded now, whichever engine answers: Python's Llama, or a translator of
// Firefox Translations (src/python/engine/translating.py's Translation, which has these names and no more)
export type Answering = Pick<Llama, "backend" | "seq_len" | "generate" | "stats" | "release" | "destroy">;

// src/python/engine/translating.py: translation(model, source, target, language, **options), a translator of a model's
// bytes and its vocabularies' (sentencepiece models), into language (its BCP 47 code); sentences: the source's sentences
// of a text (the worker's Intl.Segmenter)
export type TranslatingModule = Proxy & {
  translation: { callKwargs(model: Bytes, source: Bytes, target: Bytes, language: string, options: { kernels?: string; disable?: string[]; sentences?: (text: string) => string[]; shortlist?: Bytes }): Answering };
};

// T669: src/python/engine/document.py: page_translation(model, text, **asked), a PLaMo 3 Translate's translation of a
// text a chunk at a time: a piece of text, or what goes on besides as a tuple (its first, the kind: "chunk" index
// count, "withdrawn" characters, "cut" reason)
export type Translated = ["chunk", number, number] | ["withdrawn", number] | ["cut", string];
export type DocumentModule = Proxy & {
  page_translation: { callKwargs(model: Answering, text: string, asked: object): Generator<string | List<Translated>> };
};

// T284/T887.2: src/python/engine/mmproj.py: prepare_vision_inputs, generate_with_embeddings, generate_with_image
export type VisionModule = Proxy & {
  prepare_vision_inputs(rgba: Bytes, width: number, height: number, mmproj: Bytes): Dict<Record<string, unknown>>;
  generate_with_embeddings: { callKwargs(model: Answering, prompt: string, embeddings: Bytes, numTokens: number, projectionDim: number, settings: object): Generator<string> };
  generate_with_image: { callKwargs(model: Answering, prompt: string, rgba: Bytes, width: number, height: number, mmproj: Bytes, settings: object): Generator<string> };
  generate_with_video: { callKwargs(model: Answering, prompt: string, frames: Bytes[], width: number, height: number, mmproj: Bytes, settings: object): Generator<string> };
};

// src/python/llm.py, the engine's window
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

// src/python/llama2_convert.py, the converter's window
export type ConverterWindow = Proxy & {
  // T273: the readers of the stored types that have a kernel, by the type's name
  kernel_readers(kernels: string): Proxy;
};

// What a conversion ends with (convert/conversion.py's Conversion): the checkpoint went to the sink as it came
// (T385: widened, how each stored type that has a kernel's reader was read: "kernel" or "NumPy")
// (T326: longest, the longest context the checkpoint may be read at with its header's seq_len set to it, kept.ts's contextRead())
export type Conversion = Proxy & { options: Dict<Options>; tokenizer: Bytes; widened: Dict<Record<string, Widened>>; longest: number };
export type Widened = "kernel" | "NumPy";

// src/python/convert/conduct.py: conduct(hf, **make), a generator of requests (contracts/conduct.ts), each a tuple
export type ConductModule = Proxy & { conduct: Proxy & { callKwargs(hf: Proxy, make: object): Conduct } };
export type Conduct = Generator<List<Request>, unknown>;

// Where the converter writes a checkpoint (convert/checkpoint.py's Writer, sink=): open() once the size is known (and
// again where another tokenizer is tried), then write() for every piece. header: the 7 ints; form: FORM as a dict, with
// the family's own options of the engine (T334.3's review: a Gemma 2's score_softcap, which the worker asks first)
export type Sink = {
  open(bytes: number, header: List<number[]>, dtype: Dtype, form: Dict<Partial<Form> & Record<string, unknown>>): void;
  write(offset: number, array: Bytes): void;
};

// Pyodide, as far as the worker calls it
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
// pyodide.mjs, as the loader imports it
export type PyodideModule = { loadPyodide(): Promise<Pyodide> };
