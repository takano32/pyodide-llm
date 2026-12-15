// benchmark/madeup.ts (T375.2): the made-up model /benchmark/'s CPU section runs, and its plan. A module of
// src/runtime/benchmark/sections.ts, with nothing of a worker in it, so that a test reads it too.
//
// A model of Llama 3.2 1B's width (dim 2048, FFN 8192, 32 heads of 64, 8 of them for keys and values) with two layers
// and a vocabulary of 32000: 211 MB of int8 weights and their scales, which is what a token reads, whatever the
// numbers in them.
//
// The plan is what Python makes for a model (src/python/engine/plan.py's forward_plan()). The section runs without
// Pyodide, so T628.5: scripts/python_facts.py makes it at build time, of the header there (scripts/python_facts.py's MADEUP), and
// writes it into src/runtime/built/facts/madeup.ts (the classifier under the embedding's name alone, the RoPE tables'
// bytes in base64). What the section chooses for itself is laid over it here: kv_start, its context (Python's plan
// grows the keys and values from 256). tests/contracts/plan-keys-check.ts still holds it to the plan Python makes.
import { PYTHON_MADEUP } from "../built/facts/madeup.ts";
import type { Plan, Tensor } from "../contracts/plan.ts";

const [dim, hidden, layers, heads, kvHeads, vocab, seqLen] = PYTHON_MADEUP.header;
export const SHAPE = { dim, hidden, layers, heads, kvHeads, vocab, seqLen };
export const GROUP = PYTHON_MADEUP.plan.tensors.wq.group;
export const MADEUP_ARCH = PYTHON_MADEUP.plan.arch;

export type MadeName = keyof typeof PYTHON_MADEUP.plan.tensors;
type MadeUp = Omit<Plan, "tensors"> & { tensors: Record<MadeName, Tensor> };
export type Model = ReturnType<typeof madeUpModel>;

const bytesOf = (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

export function madeUpModel() {
  const { derived, tensors, widths, outliers, unturned, layers: planLayers, ...plain } = PYTHON_MADEUP.plan;
  const mutableTensors: Record<MadeName, Tensor> = {
    token_embedding_table: { ...tensors.token_embedding_table, shape: [...tensors.token_embedding_table.shape] },
    rms_att_weight: { ...tensors.rms_att_weight, shape: [...tensors.rms_att_weight.shape] },
    wq: { ...tensors.wq, shape: [...tensors.wq.shape] },
    wk: { ...tensors.wk, shape: [...tensors.wk.shape] },
    wv: { ...tensors.wv, shape: [...tensors.wv.shape] },
    wo: { ...tensors.wo, shape: [...tensors.wo.shape] },
    rms_ffn_weight: { ...tensors.rms_ffn_weight, shape: [...tensors.rms_ffn_weight.shape] },
    w1: { ...tensors.w1, shape: [...tensors.w1.shape] },
    w2: { ...tensors.w2, shape: [...tensors.w2.shape] },
    w3: { ...tensors.w3, shape: [...tensors.w3.shape] },
    rms_final_weight: { ...tensors.rms_final_weight, shape: [...tensors.rms_final_weight.shape] },
  };
  const plan = {
    ...plain,
    kv_start: seqLen,
    tensors: mutableTensors,
    widths: { ...widths, rotated: [...widths.rotated] },
    outliers: [...outliers],
    unturned: [...unturned],
    layers: planLayers.map((layer) => ({ ...layer })),
    derived: { freq_cis_real: bytesOf(derived.freq_cis_real), freq_cis_imag: bytesOf(derived.freq_cis_imag) },
  } satisfies MadeUp;
  return { plan, size: PYTHON_MADEUP.size, header: [...PYTHON_MADEUP.header] };
}

/** T1454: Validate structural invariants of the Python-fact-synced made-up benchmark model. */
export function validateMadeUpModel(model: Model): string[] {
  const errors: string[] = [];
  if (model.header.length !== 7 || model.header.some((v) => !Number.isInteger(v) || v <= 0)) {
    errors.push(`invalid header: ${JSON.stringify(model.header)}`);
  }
  const [hDim, , , hHeads, hKvHeads, , hSeqLen] = model.header;
  if (hHeads > 0 && hDim % hHeads !== 0) errors.push(`dim (${hDim}) not divisible by heads (${hHeads})`);
  if (hKvHeads > 0 && hHeads % hKvHeads !== 0) errors.push(`heads (${hHeads}) not divisible by kvHeads (${hKvHeads})`);
  if (!Number.isInteger(model.size) || model.size <= 0) errors.push(`invalid checkpoint size: ${model.size}`);
  if (model.plan.kv_start !== hSeqLen) errors.push(`kv_start (${model.plan.kv_start}) !== seqLen (${hSeqLen})`);
  const { freq_cis_real: real, freq_cis_imag: imag } = model.plan.derived;
  if (!real || !imag || real.byteLength <= 0 || real.byteLength !== imag.byteLength) {
    errors.push("RoPE derived tables missing or mismatched byte lengths");
  }
  for (const [name, tensor] of Object.entries(model.plan.tensors)) {
    if (tensor.offset < 0 || tensor.offset >= model.size) {
      errors.push(`tensor ${name} out of checkpoint bounds (offset ${tensor.offset} >= ${model.size})`);
    }
    if (typeof tensor.scales === "number" && (tensor.scales < 0 || tensor.scales >= model.size)) {
      errors.push(`tensor ${name} scales out of checkpoint bounds (${tensor.scales} >= ${model.size})`);
    }
  }
  return errors;
}
