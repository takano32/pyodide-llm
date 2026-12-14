// contracts/messages.ts (T368.2): what a page and the model's worker (src/runtime/worker.ts) say to one another. Types
// alone: nothing of this file is in what a browser gets (it is read with `import type`).
//
// Two pages talk to that worker: the model page (src/page/, and the script of src/pages/index.astro, which sends the
// first load) and /benchmark/'s model section (src/benchmark/model.ts). The other workers of /benchmark/ have their own
// words (one question, one answer: src/benchmark/section.ts's ask()), which are not here.
//
// ToWorker: what a page sends. FromWorker: what the worker reports. Of the reports, only ready, bench, paths, done and
// error end a piece of the worker's work (T172): worker.ts's head says which comes when.
// load: a number the page counts up. A newer load cancels the one going on, and what the worker reports about a load
// carries its number, so that the page can tell a late report of a cancelled one. A report that never carries one says
// `load?: undefined`.
//
// Both sides are TypeScript and are held to these by tsc: the page's by ModelWorker, below, the worker's (T368.3) by
// what its receiver takes (MessageEvent<ToWorker>) and by `satisfies` at every postMessage().
// tests/worker/worker-modules-check.ts still holds the kinds and the keys the worker posts and reads to these types: it says
// a key that is in the type and written nowhere, and a postMessage() without its `satisfies`, which tsc does not.
import type { Dtype } from "./form.ts";
import type { Options } from "./python.ts";
import type { PYTHON_OVERRIDES } from "../built/facts/overrides.ts";

/** Discriminated union of model sources accepted by the worker, distinguished by `hf`, `file`, `url`, and `translation`. */
export type Listed = OfThisSite | OfTwoFiles | OfTwoUrls | OfHuggingFace | OfTranslation;
// what every kind has: an id (an item's of the list; "local" for one the page made), its name, and what its engine
// is made with (for a model that is converted, over what its conversion says: an item's options win)
type Named = { id: string; name: string; options?: Options };

/** Site-hosted model stored in sharded parts under `models/` with total `bytes` and `tokenizer` filename. */
export type OfThisSite = Named & { checkpoint: string; tokenizer: string; bytes: number; options: Options; hf?: undefined; file?: undefined; url?: undefined; translation?: undefined };

/** Local user-selected llama2.c checkpoint `file` and `tokenizerFile` read directly from disk. */
export type OfTwoFiles = Named & { file: File; tokenizerFile: File; bytes: number; hf?: undefined; url?: undefined; translation?: undefined };

/** Remote checkpoint and tokenizer URL pair (`?checkpoint=&tokenizer=`) with optional server-reported `bytes`. */
export type OfTwoUrls = Named & { url: { checkpoint: string; tokenizer: string }; bytes?: number; tokenizer?: undefined; hf?: undefined; file?: undefined; translation?: undefined };

/** Multimodal vision projector (`mmproj`) artifact descriptor from Hugging Face (`bytes > 0`). */
export type Mmproj = { repo: string; revision: string; file: string; bytes: number };

/** Single RGBA image frame transferred to the worker with dimensions and target `mmproj` descriptor. */
export type ImageInput = { rgba: Uint8ClampedArray | Uint8Array; width: number; height: number; mmproj: Mmproj };

/** Sequence of RGBA video frames transferred to the worker with optional `maxFrames` sampling cap. */
export type VideoInput = { frames: Array<Uint8ClampedArray | Uint8Array>; width: number; height: number; mmproj: Mmproj; maxFrames?: number };

/** Hugging Face repository or local folder descriptor consumed by `convert/conduct.py`. */
export type Hf = {
  repo?: string;
  revision?: string;
  weights?: string;
  config?: string;
  tokenizer?: string;
  vocabulary?: { repo: string; revision: string; config?: string; tokenizer?: string; overrides?: ConfigOverrides };
  mmproj?: Mmproj;
  files?: File[];
};
// (the values of the kinds of OVERRIDES: a whole number above 0, a number above 0, a token's id or ids)
type Overridden = { count: number; number: number; tokens: number | number[]; boolean: boolean };

/** Typed config overrides restricted to the keys and value kinds declared in `PYTHON_OVERRIDES`. */
export type ConfigOverrides = { -readonly [Key in keyof typeof PYTHON_OVERRIDES]?: Overridden[(typeof PYTHON_OVERRIDES)[Key]] };

/** Hugging Face or local-folder model source converted in-worker with optional `conversion` settings and cache `shares`. */
export type OfHuggingFace = Named & { hf: Hf; conversion?: { dtype?: Dtype; max_seq_len?: number; blocks?: boolean; longest?: number }; shares?: string[]; file?: undefined; url?: undefined; translation?: undefined };

/** Site-hosted Firefox Translations model bundle (sharded `model`, source/target SentencePiece vocabularies, BCP 47 codes, optional `shortlist`). */
export type Translation = { folder: string; model: string; source: string; target: string; from: string; to: string; shortlist?: { file: string; bytes: number } };

/** Model entry referencing a `Translation` bundle and its total byte length. */
export type OfTranslation = Named & { translation: Translation; bytes: number; hf?: undefined; file?: undefined; url?: undefined };

/** Thread-count request hints passed on load: explicit `fixed` override, `remembered` count, and logical-core `hint`. */
export type ThreadsAsked = { fixed?: number; remembered?: number; hint?: number };

/** Measured CPU throughput from `/benchmark/` used to decide whether CPU beats GPU-only execution. */
export type CpuSpeed = { GBps?: number; threads?: number; promptGMACs?: number; ternary?: TernaryTimes };

/** Relative speedup ratios of ternary SIMD kernels versus int8 kernels for single-token and prompt tiles. */
export type TernaryTimes = { token?: number; prompt?: number };

/** Decayed prompt and generated-token usage counters guiding GPU-vs-CPU routing heuristics. */
export type Usage = { prompt: number; written: number };

/** Cached verdict that CPU outperformed GPU-only execution for a device `key` and `cpu` measurement. */
export type Alone = { key: string; cpu: CpuSpeed };

/** Persisted GPU shader choices and optional CPU-faster `alone` verdict stored per model on the page. */
export type GpuRemembered = { key?: string; matrices?: string; attention?: string; tokens?: string; tokenAttention?: string; alone?: Alone };

/** GPU tuning context passed with a load request (`remembered` choices, `cpu` speed, and `usage` profile). */
export type GpuAsked = { remembered?: GpuRemembered; cpu?: CpuSpeed; usage?: Usage };

/** Common payload for `"init"` and `"load"` messages carrying the target `model`, URL `search`, monotonically increasing `load` id, and tuning hints. */
export type Asked = { root?: string; search: string; model: Listed; load: number; threads?: ThreadsAsked; gpu?: GpuAsked; ahead?: string[][] };

/** Generation sampling parameters forwarded verbatim to Python `Sampling` / `generate()` (`steps: 0` fills context). */
export type Sampled = {
  steps?: number;
  temperature?: number;
  topp?: number;
  repetition_penalty?: number;
  seed?: number;
  top_k?: number;
  min_p?: number;
  presence_penalty?: number;
  // T520: the budget of a thought, in tokens (generate()'s thinking: 0 or none, no budget)
  thinking?: number;
  // T959: extended sampling controls (frequency_penalty, logit_bias, stop strings, Mirostat v2, XTC)
  frequency_penalty?: number;
  mirostat_mode?: number;
  mirostat_tau?: number;
  mirostat_eta?: number;
  xtc_probability?: number;
  xtc_threshold?: number;
  stop?: string[];
  logit_bias?: Record<string, number>;
};

/** Chunked PLaMo 3 translation request options (`target` language or `"auto"`, optional `form`, `context`, and `[term, translation]` `glossary`). */
export type Translate = { target: string; form?: string; context?: string; glossary?: [string, string][] };

/** Single `?bench=1` comparison round specifying disabled feature switches (`without`) and optional `skip` reason. */
export type Round = { name: string; without: string[]; skip?: string };

/** Decoded mono Float32 PCM audio clip transferred to the worker with `sampleRate` (Hz), `duration` (s), and display `name`. */
export type AudioInput = { pcm: Float32Array; sampleRate: number; duration: number; name: string };

/** Discriminated union of all command messages sent from the page to `src/runtime/worker.ts`. */
export type ToWorker =
  // the first load of a worker, and every load after it
  | ({ type: "init" } & Asked)
  | ({ type: "load" } & Asked)
  // (load: neither is of a load; the worker's receiver reads data.load of whatever failed)
  // (T669: translate, the prompt is a text to translate with PFML3, a chunk at a time)
  | ({ type: "generate"; load?: undefined; prompt: string; echo: boolean; translate?: Translate; image?: ImageInput; video?: VideoInput; audio?: AudioInput } & Sampled)
  | { type: "stop"; load?: undefined }
  | { type: "cancel"; load?: undefined }
  | { type: "bench"; model: Listed; load: number; rounds: Round[]; prompt: string; steps: number }
  // T184: the model page's own path, timed: prompts of counts tokens, and sampled tokens written
  | { type: "paths"; load: number; prompt: string; counts: number[]; sampled: number };

/** Phase durations in seconds for a model load (`pyodide` once per session; `download`, `construct`, optional `convert` per load). */
export type LoadSeconds = { pyodide: number; download: number; construct: number; convert?: number };

/** Generation telemetry returned by `engine/generation.py` upon closing a generation stream. */
export type Stats = {
  tokens: number;
  seconds: number;
  tokens_per_second: number;
  sampled: number;
  prompt_tokens: number;
  prompt_seconds: number;
  prompt_tokens_per_second: number;
  first_token_seconds: number;
  // T520: the tokens of the answer's thought (null: none; T614: the engine's None, which reaches the page as undefined),
  // and whether its budget closed it
  thought: number | null | undefined;
  thought_cut: boolean;
  // T669: of a translation (engine/document.py's): its chunks, the translations taken back and translated again, the
  // pieces cut
  chunks?: number;
  retries?: number;
  cut?: number;
  // T910: prefix KV cache tokens reused across multi-turn prompts
  prefix_reused_tokens?: number;
};

/** Result row for one `?bench=1` round, either measured throughput or a `skip` reason. */
export type BenchRow =
  | { name: string; without: string[]; skip?: undefined; tokens: number; speed: number; backend: string; seconds: number }
  | { name: string; without: string[]; skip: string };

/** Timed throughput cell (`speed`, `low`/`high` bounds, or `skip`/`same` annotation) for one execution path. */
export type PathCell = { speed?: number; low?: number; high?: number; gpuTokens?: number; unsteady?: boolean; skip?: string; same?: string };

/** Comparison row of CPU, GPU, and chosen execution speeds for a given `tokens` workload. */
export type PathRow = { what?: string; tokens: number; chosen?: PathCell; cpu: PathCell; gpu: PathCell };

/** Audit trail explaining how the thread count for a timed path run was chosen (`remembered`, `searched`, `alone`, or `stopped`). */
export type PathThreads = { alone?: string; unfinished?: number; remembered?: boolean; searched?: [number, number, number][]; stopped?: boolean };

/** Transient status message emitted during loading or timing; carries `load` when scoped to a specific load. */
export type Status = { type: "status"; load?: number; text: string };

/** Download/conversion progress update for `load` (`received`/`total` bytes, optional `converted` ratio and `perSecond` rate). */
export type Progress = { type: "progress"; load: number; received: number; total: number; converted?: number; perSecond?: number };

/** Terminal load-completion message carrying backend info, `seq_len`, timing, memory/thread/GPU status, and conversion metadata. */
export type Ready = {
  type: "ready";
  load: number;
  pyodide?: string;
  backend: string;
  seq_len: number;
  seconds: LoadSeconds;
  heap: number | undefined;
  threads: number;
  gpu: string;
  overlapped?: boolean;
  fromCache?: boolean;
  keptIn?: string;
  notKept?: string;
  keptMiss?: string;
  template?: string;
  // T385: of a conversion, how each stored type that has a kernel's reader was read ("kernel" or "NumPy": tests/browser/e2e.ts)
  widened?: Record<string, "kernel" | "NumPy">;
};

/** Streamed decoded text fragment emitted during active generation. */
export type Token = { type: "token"; load?: undefined; text: string };

/** Translation progress event marking start of chunk `index` (0-based) out of `count` total chunks. */
export type Chunk = { type: "chunk"; load?: undefined; index: number; count: number };

/** Translation rollback event instructing the page to erase the last `characters` Unicode code points. */
export type Withdrawn = { type: "withdrawn"; load?: undefined; characters: number };

/** Translation truncation marker emitted when `engine/document.py` cuts output at a boundary. */
export type CutHere = { type: "cut"; load?: undefined };

/** Terminal generation-completion message combining `Stats` with active `threads` and GPU token counts. */
export type Done = { type: "done"; load?: undefined; threads: number; gpuTokens: number; gpuSampled: number; gpu: string | undefined } & Stats;

/** Terminal `?bench=1` result message carrying all completed/skipped `BenchRow` entries. */
export type Bench = { type: "bench"; load: number; rows: BenchRow[]; pyodide?: string };

/** Terminal path-timing report carrying either `error` or measured CPU/GPU `rows`, thread selection, and GPU diagnostics. */
export type Paths = {
  type: "paths";
  load: number;
  error?: string;
  threads?: number;
  how?: PathThreads;
  perCount?: ({ threads: number } & PathCell)[];
  gpu?: { seconds?: number; matrices?: string; attention?: string; why?: string; lost?: string };
  status?: string;
  rows?: PathRow[];
};

/** Terminal error report for a load or generation; `reloading: true` signals automatic CPU fallback reload. */
export type Failed = {
  type: "error";
  load: number | undefined;
  message: string;
  reloading?: boolean;
  stack?: string;
  weights?: number;
  pyodide?: boolean;
  memory?: boolean;
  heap?: number;
};

/** Notification of the selected worker thread `count` for `model` and whether it came from `"remembered"` or `"hint"`. */
export type Threads = { type: "threads"; load?: undefined; model: string; count: number; from: "remembered" | "hint"; hint: number };

/** Telemetry event comparing two candidate thread counts (`best` vs `candidate`) during adaptive thread search. */
export type ThreadsCompared = {
  type: "threads-compared";
  load?: undefined;
  model: string;
  best: number;
  candidate: number;
  bestMs: number;
  candidateMs: number;
  faster: boolean;
  whileGpu: boolean;
  tokens: number;
};

/** Notification that the GPU worker initialized successfully with its chosen shader forms and device `key`. */
export type GpuChose = {
  type: "gpu";
  load: number;
  note: string;
  matrices: string;
  attention: string;
  key: string;
  remembered: boolean;
  seconds: number;
  tokens?: string;
  tokenAttention?: string;
  tablePieces?: number;
};

/** Notification that the GPU worker declined or fell back to CPU, carrying the user-facing status `note`. */
export type GpuSaid = { type: "gpu"; load: number; note: string; matrices?: undefined };

/** Notification carrying a newly measured `Alone` verdict that CPU is faster than GPU-only execution. */
export type GpuAlone = { type: "gpu-alone"; load: number; alone: Alone };

/** One-shot visit notification that a build asset returned 404 and the worker fell back to a slower path (T439). */
export type Updated = { type: "updated"; load?: undefined };

/** Discriminated union of all messages posted by `src/runtime/worker.ts` back to the page. */
export type FromWorker = Status | Progress | Ready | Token | Chunk | Withdrawn | CutHere | Done | Bench | Paths | Failed | Threads | ThreadsCompared | GpuChose | GpuSaid | GpuAlone | Updated;

/** Strongly typed `Worker` facade constraining `postMessage` to `ToWorker` and `onmessage` to `FromWorker`. */
export type ModelWorker = Omit<Worker, "postMessage" | "onmessage"> & {
  postMessage(message: ToWorker): void;
  onmessage: ((event: MessageEvent<FromWorker>) => void) | null;
};
