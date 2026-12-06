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
import { architectureOf } from "./architectures.ts";
import type { Kinds } from "./kinds.ts";
import type { Header } from "./memory.ts";
import type { Moe, Stateful } from "../contracts/form.ts";
import type { Plan, Widths } from "../contracts/plan.ts";

// dim, hidden (the FFN's inside: T331, of the widest layer's), heads, kvHeads (T641.6), seqLen: the header's. kinds: every layer's kind, by its name. widths: the
// plan's (contracts/plan.ts). gate: the layers that attend gate their output; headGate (T344): by a value a head (a
// Spark-X2.5's head_gate), not a value a value of it (a Qwen3.5's wg). numbers: of the kinds that keep a state,
// each under its kind's name (the form's "linear" and "convolution", which the plan carries by the same names)
export type Sizes = { dim: number; hidden: number; heads: number; kvHeads: number; seqLen: number; kinds: string[]; widths: Widths; gate: boolean; headGate: boolean;
  numbers: Stateful };
// what a form says of a model's sizes besides its header (contracts/form.ts's Form has each)
// (T331: and the layers of wide heads, of an FFN twice as wide)
export type Formed = { arch?: string; head_dim?: number; wide?: { layers: number[]; head_dim: number; kv_heads?: number; k_eq_v?: boolean } | null; double?: number[] | null; moe?: Moe | null } & Stateful;

// the kind of a layer that no other kind says is its own: it attends over every position before it
const ATTENTION = "attention";

export const sizesOfPlan = (plan: Plan): Sizes => ({ dim: plan.dim, hidden: Math.max(plan.layers.some(({ double }) => double) ? 2 * plan.hidden_dim : plan.hidden_dim, plan.moe?.expert_dim ?? 0, plan.moe?.shared_dim ?? 0),
  heads: plan.n_heads, kvHeads: plan.n_kv_heads, seqLen: plan.seq_len,
  kinds: plan.layers.map(({ kind }) => kind), widths: plan.widths, gate: Boolean(plan.tensors.wg ?? plan.tensors.head_gate), headGate: Boolean(plan.tensors.head_gate),
  numbers: plan });

/** the kinds of the table a model has layers of, in the table's order (the order they are made in, and so of what they
 * take of the memory), each with the number of its layers */
export const kindsHad = (sizes: Sizes, kinds: Kinds) =>
  Object.keys(kinds).map((kind) => ({ kind, count: sizes.kinds.filter((had) => had === kind).length })).filter(({ count }) => count);

export function sizesOfForm(header: Header, form: Formed, kinds: Kinds): Sizes {
  const [dim, inside, layers, heads, kvHeads, , seqLen] = header;
  // (T331: of the widest heads and the widest FFN, where the form says some layers' are wider)
  const narrowHead = form.head_dim || dim / heads, headSize = Math.max(narrowHead, form.wide?.head_dim ?? 0), q = heads * headSize;
  const kv = form.wide ? Math.max(kvHeads * narrowHead, (form.wide.kv_heads ?? kvHeads) * form.wide.head_dim) : kvHeads * narrowHead;
  const hidden = Math.max(form.double?.length ? 2 * inside : inside, form.moe?.expert_dim ?? 0, form.moe?.shared_dim ?? 0);
  // every layer is of the first kind that says so of this form, and attends where none does
  const said = Object.entries(kinds).flatMap(([name, kind]): [string, boolean[]][] => {
    const own = kind.layers?.(form, layers);
    return own ? [[name, own]] : [];
  });
  const widths: Widths = Object.assign({ q, kv, linear: null, rotated: [] }, ...Object.values(kinds).map((kind) => kind.widths?.(form) ?? {}));
  const sizes: Sizes = { dim, hidden, heads, kvHeads, seqLen, kinds: Array.from({ length: layers }, (_, l) => said.find(([, own]) => own[l])?.[0] ?? ATTENTION),
    widths, gate: architectureOf(form.arch ?? "llama").gate, headGate: architectureOf(form.arch ?? "llama").headGate, numbers: form };
  // T237: the widths of what the model's matrices read, each of which a rotated basis has signs for: the residual
  // stream, the attention's output, the FFN's inside, and what a kind's own matrices read (its frame says)
  const read = kindsHad(sizes, kinds).flatMap(({ kind }) => kinds[kind].frame(sizes).widest ?? []);
  widths.rotated = [...new Set([dim, q, hidden, ...read])].sort((a, b) => a - b);
  return sizes;
}

export { ATTENTION };
