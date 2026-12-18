// src/runtime/forward/engine-descriptor.ts (T1321):
// Pure descriptor builders for the model's GPU Shape and Placed tensor map,
// extracted from forward/engine.ts so lifecycle wiring stays compact and testable.

import { STACKED_VECTORS } from "./engine-types.ts";
import { stackPlacesOf } from "./aloneplan.ts";
import type { Placed, Shape } from "./gpufit.ts";
import type { Core, Kind } from "./kinds.ts";
import type { Sizes } from "./sizes.ts";
import type { LayerKind, Plan, TensorName, Tensors } from "../contracts/plan.ts";

type LayerFact = Plan["layers"][number];
type Matrix = NonNullable<ReturnType<Core["matrix"]>>;

export interface DescriptorInput {
  plan: Plan;
  facts: LayerFact[];
  sizes: Sizes;
  had: { kind: string; count: number }[];
  kinds: Record<string, Kind>;
  parts: Record<string, { clear?: () => void; staging?: { bytes: number; put(at: number): void; take(at: number): void } }>;
  T: Tensors;
  base: number;
  dim: number;
  hidden: number;
  layers: number;
  heads: number;
  kvHeads: number;
  headSize: number;
  kvDim: number;
  qDim: number;
  vocab: number;
  seqLen: number;
  D: number;
  halfKV: boolean;
  eps: number;
  layerNorm: boolean;
  parallel: boolean;
  rotated: number;
  softcap: number;
  attending: number;
  stateBytes: number;
  perLayered: { width: number } | null;
  floats: Core["floats"];
  matrix: Core["matrix"];
  embedding: NonNullable<Tensors["token_embedding_table"]>;
  wq: Matrix | null;
  wk: Matrix | null;
  wv: Matrix | null;
  wo: Matrix | null;
  w1: Matrix | null;
  w2: Matrix | null;
  w3: Matrix | null;
  wcls: Matrix | null;
  attW: number;
  ffnW: number;
  attB: number;
  ffnB: number;
  finalW: number;
  finalB: number;
  bo: number;
  b1: number;
  b2: number;
  bq: number;
  bk: number;
  bv: number;
  qNorm: number;
  kNorm: number;
  signs: Record<number, number> | null;
  cosTable: number;
  sinTable: number;
  positions: number;
  channels: number[];
  attPost: number;
  ffnPost: number;
  layerScale: number;
}

export function buildGpuModelDescriptor(input: DescriptorInput): { shape: Shape; weights: Placed } {
  const {
    plan, facts, sizes, had, kinds, parts, T, base,
    dim, hidden, layers, heads, kvHeads, headSize, kvDim, qDim, vocab, seqLen, D,
    halfKV, eps, layerNorm, parallel, rotated, softcap, attending, stateBytes, perLayered,
    floats, matrix, embedding, wq, wk, wv, wo, w1, w2, w3, wcls,
    attW, ffnW, attB, ffnB, finalW, finalB, bo, b1, b2, bq, bk, bv, qNorm, kNorm,
    signs, cosTable, sinTable, positions, channels, attPost, ffnPost, layerScale,
  } = input;

  const shape: Shape = {
    dim, hidden, layers, heads, kvHeads, headSize, kvDim, qDim, vocab, seqLen, D, halfKV, eps,
    rotary: plan.rotary, kvStart: plan.kv_start,
    turning: facts.some(({ rope }) => rope), layerNorm, gatedFfn: plan.gated_ffn, activation: plan.activation,
    local: facts.some(({ window, local }) => window > 0 || local), parallel,
    gpuKinds: had.flatMap(({ kind }) => {
      const gpu = kinds[kind].gpu;
      const isLayerKind = (k: string): k is LayerKind => k in kinds;
      return gpu && isLayerKind(kind) ? [{ kind, names: gpu.names, unfit: gpu.unfit?.(sizes) ?? null, plan: gpu.plan?.(sizes) ?? {} }] : [];
    }),
    stateful: had.some(({ kind }) => parts[kind].clear && (!parts[kind].staging || !kinds[kind].gpu)),
    rotated, sharedClassifier: plan.shared_classifier,
    kinds: facts.map(({ kind }) => kind),
    places: facts.map(({ place }) => place),
    attending, stateBytes,
    windows: facts.map(({ window }) => window),
    locals: facts.flatMap(({ local }, l) => (local ? [l] : [])),
    extras: Boolean(floats("rms_att_sub_weight") || floats("rms_ffn_sub_weight")),
    moe: plan.moe ?? null,
    sparseAttn: plan.sparse_attn ?? null,
    gatedResidual: plan.gated_residual ?? null,
    ngramPle: plan.ngram_ple ?? null,
    layerShapes: facts.map(({ head, kv_heads, wide, stack, kept, reads, double, rope, rotary }) => ({
      head, kvHeads: kv_heads ?? kvHeads, wide, stack, kept, reads, double,
      turned: !rope ? 0 : rotary > 0 && rotary < head ? rotary : head,
    })),
    valueNorm: Boolean(plan.value_norm),
    softcap: softcap || 0,
    perLayer: perLayered ? { width: perLayered.width } : null,
    stackPlaces: stackPlacesOf(facts, Boolean(perLayered)),
    counts: {
      ...Object.fromEntries(Object.entries(T).flatMap(([name, t]) =>
        (t && (t.shape.length === 3 || STACKED_VECTORS.some((v) => v === name)) ? [[name, t.shape[0]] as const] : []))),
      ...(perLayered ? { per_layer_projection: 1 } : {}),
    },
    scoreSoftcap: Number(plan.score_softcap || 0),
  };

  const weights: Placed = {
    base, embedding, wq, wk, wv, wo, w1, w2, w3, wcls,
    attW, ffnW, attB, ffnB, finalW, finalB, bo, b1, b2, bq, bk, bv, qNorm, kNorm, signs,
    codebooks: T.codebooks ? base + T.codebooks.offset : 0,
    cosTable, sinTable, positions, channels, attPost, ffnPost,
    localCos: floats("local_cis_real"), localSin: floats("local_cis_imag"),
    layerScale,
    moeRouterBias: floats("moe_router_bias"),
    moeB1: floats("moe_b1"),
    moeB2: floats("moe_b2"),
    moeB3: floats("moe_b3"),
    moeSharedGate: floats("moe_shared_gate"),
    sized: {
      matrices: Object.fromEntries(
        (["wq_wide", "wk_wide", "wv_wide", "wo_wide", "per_layer_projection", "ple_gate", "ple_proj", "w1_double", "w2_double", "w3_double"] satisfies TensorName[])
          .flatMap((name) => { const m = matrix(name); return m ? [[name, m] as const] : []; }),
      ),
      qNormWide: floats("q_norm_wide"), kNormWide: floats("k_norm_wide"),
      perLayerNorm: floats("per_layer_norm"), plePost: floats("ple_post"),
    },
    own: {
      matrices: Object.fromEntries(
        had.flatMap(({ kind }) => kinds[kind].gpu?.matrices ?? [])
          .flatMap((name) => { const m = matrix(name); return m ? [[name, m] as const] : []; }),
      ),
      vectors: Object.fromEntries(
        had.flatMap(({ kind }) => Object.entries(kinds[kind].gpu?.vectors?.(sizes) ?? {}))
          .flatMap(([name, [tensor, size]]) => (floats(tensor) ? [[name, { at: floats(tensor), size }] as const] : [])),
      ),
    },
  };

  return { shape, weights };
}
