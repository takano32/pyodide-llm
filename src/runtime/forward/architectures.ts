// forward/architectures.ts (T375.5, T1703): what an architecture's name says of a model's memory before the model is loaded,
// as one table. A module of src/runtime/forward.ts.
//
// The engine reads no architecture's name (T375.2): Python's plan says the facts of the model it is made for. But what a
// model will take is asked before there is a plan, of its header and its form alone (forward/memory.ts's footprint(),
// forward/alone.ts: the worker as a conversion begins, /benchmark/, the tools), where no Python runs yet. T628.1: so the
// facts that size a model are Python's (src/python/engine/layout.py's LAYOUTS), written into src/runtime/built/facts/architectures.ts
// before anything runs (scripts/python_facts.py: `make kernels`, a build's and the development server's start), and read here;
// tests/contracts/plan-keys-check.ts still holds every line to what Python's plans of that architecture say.
//
// A line says only what the form does not: which layers keep a state is the form's (its "linear", its "convolution":
// the kinds of forward/kinds.ts read them), and a bias or a norm of the heads weighs nothing here.
//   positions  the file has a learned table of positions (a row a position, no matrix), which a packed file leaves out
//   gate       the layers that attend gate their output (the row wg; T342: head_gate, a value a head): a value more
//              a token's frame
//   headGate   (T344) that gate is head_gate's, a value a head (a Spark-X2.5's): its matrix is a row a head on the GPU
//   rope       RoPE turns q and k: a float32 file has its two tables (else Python makes them, of zeros, at any dtype)
//   gatedFfn   the FFN is gated (three matrices); else GPT-2's (two)
//   layerNorm  the norms are LayerNorms; else RMSNorms
//   activation the FFN's activation (T261): a SiLU's, or a GELU's (GPT-2's one matrix's output, a Gemma's gate), or
//              (T342) the exact GELU's (a Spark-X2.5's gate)
//   local      some layers may be local ones (T261: a window of the last positions, RoPE tables of their own)
import { PYTHON_ARCHITECTURES } from "../built/facts/architectures.ts";
import type { Arch } from "../contracts/form.ts";
import type { Activation } from "../contracts/plan.ts";

export type Architecture = {
  positions: boolean;
  gate: boolean;
  headGate: boolean;
  rope: boolean;
  gatedFfn: boolean;
  layerNorm: boolean;
  activation: Activation;
  local: boolean;
};

export const ARCHITECTURES: Record<Arch, Architecture> = PYTHON_ARCHITECTURES;

const ARCHITECTURE_MAP: ReadonlyMap<string, Architecture> = new Map(Object.entries(ARCHITECTURES));
for (const entry of ARCHITECTURE_MAP.values()) {
  Object.freeze(entry);
}
Object.freeze(ARCHITECTURES);

const LLAMA = ARCHITECTURES.llama;

/** Type guard checking whether `arch` is a known architecture key in `ARCHITECTURES`. */
export function isKnownArchitecture(arch: unknown): arch is Arch {
  return typeof arch === "string" && ARCHITECTURE_MAP.has(arch);
}

/** Returns the immutable list of all known architecture names. */
export function knownArchitectures(): readonly string[] {
  return Object.freeze([...ARCHITECTURE_MAP.keys()]);
}

/** Strict lookup returning the architecture entry or throwing a `Error` for unknown/malformed names. */
export function requireArchitecture(arch: unknown): Architecture {
  if (typeof arch !== "string" || arch.length === 0) {
    throw new Error(
      `Unknown architecture: ${String(arch)}. Expected one of: ${[...ARCHITECTURE_MAP.keys()].join(", ")}.`,
    );
  }
  const found = ARCHITECTURE_MAP.get(arch);
  if (found === undefined) {
    throw new Error(
      `Unknown architecture: ${JSON.stringify(arch)}. Expected one of: ${[...ARCHITECTURE_MAP.keys()].join(", ")}.`,
    );
  }
  return found;
}

/** An architecture's line. A name that is none of the table's is sized as a Llama, as it always was: Python refuses it
 * by its own words once the model is built (layout_of()), and those are the words a visitor is to read. */
export const architectureOf = (arch: string): Architecture =>
  typeof arch === "string" ? (ARCHITECTURE_MAP.get(arch) ?? LLAMA) : LLAMA;
