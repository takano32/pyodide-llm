// forward/gpusidehelpers.ts (T739): types and formatting helpers split from forward/gpuside.ts.
import type { CachePlace, FromGpu, ToGpu, Tried } from "../contracts/gpu/protocol.ts";
import type { GpuChose } from "../contracts/messages.ts";

/** T456: the side the benchmark puts every block of a prompt and every step on, or null: the page's choice */
export type Side = "cpu" | "gpu" | null;

// the CPU's side: the memory and its views made anew, the cache of the keys and values as it is now and grown, and what
// the CPU does for a block
export type CpuSide = {
  memory: WebAssembly.Memory;
  views(): void;
  grow(pos: number): void;
  embed(tokens: number[], pos0: number, rows?: number, stride?: number): void;
  // T334.1: a Gemma 4's rows of the table of every layer's inputs of tokens, where perLayer says
  layersInputs(tokens: number[]): void;
  fromStaging(pos: number, count: number): void;
  stagingFinite(count: number): boolean;
  run(tokens: number[], pos0: number, needLogits: boolean): void;
  // T244: whether a token at pos reads keys or values of the CPU's that were no finite numbers (a float16 cache's)
  unfiniteBy(pos: number): boolean;
  // T545: whether a block at pos goes on from the state of the layers that keep one, and that state taken from what the
  // GPU's worker left of a block (next: the position that comes after it)
  follows(pos: number): boolean;
  stateToStaging(): void;
  stateFromStaging(next: number | null, taken?: boolean): void;
  // T261.4.2: where each attending layer's keys and values are now (a block, or a ring: a step's go up from there)
  places(): CachePlace[];
  readonly H: Uint16Array; readonly capacity: number;
};
// The GPU's worker as this side has it: a Worker (gpu.ts's), or what posts and listens as one
export type GpuWorker = { postMessage(message: ToGpu): void; onmessage: ((event: MessageEvent<FromGpu>) => void) | null; onerror: ((event: ErrorEvent) => void) | null; terminate?(): void };
// what the GPU chose as it started, as the page is shown it and keeps it
export type Chosen = Omit<GpuChose, "type" | "load" | "note">;
// ids as Python hands them (a PyProxy of a list, which toJs() copies) or as JavaScript does; none: an empty list
export type Listed = (Iterable<number> & { toJs?(): number[] }) | null | undefined;
// (the control area's words and the GPU's worker are read where the GPU is on and nowhere else: ctl! and gpuWorker! below)

// T135: the GPU's worker says something at least this often while it puts a model on the GPU: after every step, each
// of which it gives up itself after 180 s (gpu.ts's STEP_MS, T147: SwiftShader compiles a shader in up to 90 s). A
// worker quiet for longer than that is one the browser ended
export const GPU_QUIET_MS = 200000;
// T147: the forms a device timed as the GPU's worker started, as the console says them (digits: of their ms)
export function triedSaid(forms: Tried[], digits: number) {
  return forms.map((f) => `${f.name} ${f.none ?? (f.remembered ? "remembered" : f.ms ? `${f.ms.toFixed(digits)} ms` : "untimed")}`).join("; ");
}


