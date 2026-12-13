// forward/sizes.ts (T375.5): what sizes a model's memory, as one value, made of a plan or of a header and a form. A
// module of src/runtime/forward.ts.
//
// The engine sizes a token's frame and its layers' states as it is made of Python's plan; footprint() (memory.ts) says
// the same before the model is loaded, of the header and the form alone. Both ask the kinds of layers (kinds.ts's
// table: frame(), state()) with a Sizes, and differ only in where it comes from:
//   sizesOfPlan()  says again what the plan says (nothing is worked out a second time, T375.2)
//   sizesOfForm()  works it out as Python does: which layer is of which kind and each kind's widths are the kinds' own
//                  (layers(), widths()), the gate is the architecture's line (architectures.ts)
// tests/contracts/plan-keys-check.ts holds the two together for Python's plans: the same Sizes either way.
import type { Moe, Stateful } from "../contracts/form.ts";
import type { Plan, Widths } from "../contracts/plan.ts";
import { architectureOf } from "./architectures.ts";
import type { Kinds } from "./kinds.ts";
import type { Header } from "./memory.ts";

// dim, hidden (the FFN's inside: T331, of the widest layer's), heads, kvHeads (T641.6), seqLen: the header's. kinds: every layer's kind, by its name. widths: the
// plan's (contracts/plan.ts). gate: the layers that attend gate their output; headGate (T344): by a value a head (a
// Spark-X2.5's head_gate), not a value a value of it (a Qwen3.5's wg). numbers: of the kinds that keep a state,
// each under its kind's name (the form's "linear" and "convolution", which the plan carries by the same names)
export type Sizes = {
  dim: number;
  hidden: number;
  heads: number;
  kvHeads: number;
  seqLen: number;
  kinds: string[];
  widths: Widths;
  gate: boolean;
  headGate: boolean;
  numbers: Stateful;
};
// what a form says of a model's sizes besides its header (contracts/form.ts's Form has each)
// (T331: and the layers of wide heads, of an FFN twice as wide)
export type Formed = {
  arch?: string;
  head_dim?: number;
  wide?: { layers: number[]; head_dim: number; kv_heads?: number; k_eq_v?: boolean } | null;
  double?: number[] | null;
  moe?: Moe | null;
} & Stateful;

// the kind of a layer that no other kind says is its own: it attends over every position before it
const ATTENTION = "attention";

function assertPositiveInt(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive safe integer, got ${value}`);
  }
  return value;
}

function assertNonNegativeInt(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${name} must be a non-negative safe integer, got ${value}`);
  }
  return value;
}

function validateOptionalMoeDims(moe: Moe | null | undefined): { expertDim: number; sharedDim: number } {
  if (!moe) return { expertDim: 0, sharedDim: 0 };
  const expertDim = moe.expert_dim === undefined ? 0 : assertNonNegativeInt(moe.expert_dim, "moe.expert_dim");
  const sharedDim = moe.shared_dim === undefined ? 0 : assertNonNegativeInt(moe.shared_dim, "moe.shared_dim");
  return { expertDim, sharedDim };
}

export const sizesOfPlan = (plan: Plan): Sizes => {
  const dim = assertPositiveInt(plan.dim, "plan.dim");
  const hiddenDim = assertNonNegativeInt(plan.hidden_dim, "plan.hidden_dim");
  const heads = assertPositiveInt(plan.n_heads, "plan.n_heads");
  const kvHeads = assertNonNegativeInt(plan.n_kv_heads, "plan.n_kv_heads");
  const seqLen = assertNonNegativeInt(plan.seq_len, "plan.seq_len");
  if (!Array.isArray(plan.layers)) {
    throw new Error("plan.layers must be an array");
  }
  const { expertDim, sharedDim } = validateOptionalMoeDims(plan.moe);
  const hidden = Math.max(plan.layers.some(({ double }) => double) ? 2 * hiddenDim : hiddenDim, expertDim, sharedDim);
  return {
    dim,
    hidden,
    heads,
    kvHeads,
    seqLen,
    kinds: plan.layers.map(({ kind }) => kind),
    widths: plan.widths,
    gate: Boolean(plan.tensors.wg ?? plan.tensors.head_gate),
    headGate: Boolean(plan.tensors.head_gate),
    numbers: { convolution: plan.convolution, linear: plan.linear },
  };
};

/** the kinds of the table a model has layers of, in the table's order (the order they are made in, and so of what they
 * take of the memory), each with the number of its layers */
export const kindsHad = (sizes: Sizes, kinds: Kinds) =>
  Object.keys(kinds)
    .map((kind) => ({ kind, count: sizes.kinds.filter((had) => had === kind).length }))
    .filter(({ count }) => count);

export function sizesOfForm(header: Header, form: Formed, kinds: Kinds): Sizes {
  if (!Array.isArray(header) || header.length < 7) {
    throw new Error(`header must contain at least 7 entries, got ${Array.isArray(header) ? header.length : 0}`);
  }
  const dim = assertPositiveInt(header[0], "header.dim");
  const inside = assertNonNegativeInt(header[1], "header.hidden");
  const layers = assertNonNegativeInt(header[2], "header.layers");
  const heads = assertPositiveInt(header[3], "header.heads");
  const kvHeads = assertNonNegativeInt(header[4], "header.kvHeads");
  const seqLen = assertNonNegativeInt(header[6], "header.seqLen");

  if (form.head_dim !== undefined && (!Number.isFinite(form.head_dim) || form.head_dim < 0)) {
    throw new Error(`form.head_dim must be a finite non-negative number, got ${form.head_dim}`);
  }
  if (form.wide) {
    assertPositiveInt(form.wide.head_dim, "form.wide.head_dim");
    if (form.wide.kv_heads !== undefined) {
      assertNonNegativeInt(form.wide.kv_heads, "form.wide.kv_heads");
    }
  }
  const { expertDim, sharedDim } = validateOptionalMoeDims(form.moe);

  // (T331: of the widest heads and the widest FFN, where the form says some layers' are wider)
  const narrowHead = form.head_dim || dim / heads,
    headSize = Math.max(narrowHead, form.wide?.head_dim ?? 0),
    q = heads * headSize;
  const kv = form.wide
    ? Math.max(kvHeads * narrowHead, (form.wide.kv_heads ?? kvHeads) * form.wide.head_dim)
    : kvHeads * narrowHead;
  const hidden = Math.max(form.double?.length ? 2 * inside : inside, expertDim, sharedDim);
  // every layer is of the first kind that says so of this form, and attends where none does
  const said = Object.entries(kinds).flatMap(([name, kind]): [string, boolean[]][] => {
    const own = kind.layers?.(form, layers);
    return own ? [[name, own]] : [];
  });
  const widths: Widths = Object.assign(
    { q, kv, linear: null, rotated: [] },
    ...Object.values(kinds).map((kind) => kind.widths?.(form) ?? {}),
  );
  const arch = architectureOf(form.arch ?? "llama");
  const sizes: Sizes = {
    dim,
    hidden,
    heads,
    kvHeads,
    seqLen,
    kinds: Array.from({ length: layers }, (_, l) => said.find(([, own]) => own[l])?.[0] ?? ATTENTION),
    widths,
    gate: arch.gate,
    headGate: arch.headGate,
    numbers: form,
  };
  // T237: the widths of what the model's matrices read, each of which a rotated basis has signs for: the residual
  // stream, the attention's output, the FFN's inside, and what a kind's own matrices read (its frame says)
  const read = kindsHad(sizes, kinds).flatMap(({ kind }) => kinds[kind].frame(sizes).widest ?? []);
  widths.rotated = [...new Set([dim, q, hidden, ...read])].sort((a, b) => a - b);
  return sizes;
}

export { ATTENTION };
