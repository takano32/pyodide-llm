// src/runtime/worker/extensions.ts (T873.1, T873.2): Restores next-gen architecture metadata
// (Sparse MoE, Sparse Attention, Gated Residuals, N-gram PLE, Ergo) in the worker and wires
// OPFS Reader handles to NgramPleReader / ExpertLruCache via forwardModule with clean release on letGo().
import type { ExpertIndexEntry, ExpertLruCache, ExpertReader } from "../forward/expert-cache.ts";
import type { NgramPleOptions, NgramPleReader, PleRowReader } from "../forward/ngram-ple.ts";
import type { GatedResidual, Moe, NgramPle, SparseAttn } from "../contracts/form.ts";
import type { Options } from "../contracts/python.ts";
import type { Room } from "../forward/kinds.ts";
import type { Reader } from "../kept.ts";

export type ActiveExtensions = {
  moe: Moe | null;
  sparseAttn: SparseAttn | null;
  gatedResidual: GatedResidual | null;
  ngramPle: NgramPle | null;
  ergo: boolean;
};

type PleCtor = new (opts: NgramPleOptions) => NgramPleReader;
type ExpertCtor = new (opts: {
  room: Room;
  reader: ExpertReader;
  experts: number;
  entries: readonly ExpertIndexEntry[];
  maxSlots: number;
}) => ExpertLruCache;

let activeMeta: ActiveExtensions = { moe: null, sparseAttn: null, gatedResidual: null, ngramPle: null, ergo: false };
let activePleReader: NgramPleReader | null = null;
let activeExpertCache: ExpertLruCache | null = null;
const ownedReaders: Reader[] = [];

/** T873.1: Extract next-gen architecture extension metadata from model/checkpoint options. */
export function detectArchitectureExtensions(options?: Options): ActiveExtensions {
  const moe = options?.moe ?? null;
  const sparseAttn = options?.sparse_attn ?? null;
  const gatedResidual = options?.gated_residual ?? null;
  const ngramPle = options?.ngram_ple ?? null;
  const ergo = Boolean(moe && (moe.router === "sigmoid" || moe.expert_norm || (moe.dense_layers && moe.dense_layers.length > 0)));
  activeMeta = { moe, sparseAttn, gatedResidual, ngramPle, ergo };
  return activeMeta;
}

export const extensionsNow = () => activeMeta;
export const pleReaderNow = () => activePleReader;
export const expertCacheNow = () => activeExpertCache;

/** T873.2.1: Wrap an OPFS Reader into a synchronous ExpertReader writing directly into Wasm linear memory. */
export function opfsExpertReader(reader: Reader, memory: WebAssembly.Memory): ExpertReader {
  let scratch = new Uint8Array(0);
  return (offset: number, bytes: number, to: number) => {
    if (scratch.length < bytes) scratch = new Uint8Array(bytes);
    const into = scratch.subarray(0, bytes);
    if (reader.read(into, offset) !== bytes) {
      throw new Error(`OPFS expert read short: wanted ${bytes} bytes at offset ${offset}.`);
    }
    new Uint8Array(memory.buffer, to, bytes).set(into);
  };
}

/** T873.2.1: Wrap an OPFS Reader into a synchronous PleRowReader for NgramPleReader. */
export function opfsPleRowReader(reader: Reader): PleRowReader {
  return (offset: number, bytes: number, dst: Uint8Array) => {
    const view = dst.subarray(0, bytes);
    if (reader.read(view, offset) !== bytes) {
      throw new Error(`OPFS PLE row read short: wanted ${bytes} bytes at offset ${offset}.`);
    }
  };
}

/** T873.2.1: Attach an OPFS-backed N-gram PLE table reader for the active model. */
export function attachOpfsPle(
  reader: Reader,
  ple: NgramPle,
  opts: { baseOffset?: number; cacheRows?: number; PleClass?: PleCtor } = {},
): NgramPleReader {
  const Ctor = opts.PleClass;
  if (!Ctor) throw new Error("forwardModule is not loaded: cannot construct NgramPleReader.");
  ownedReaders.push(reader);
  activePleReader = new Ctor({
    n: ple.n,
    buckets: ple.buckets,
    dim: ple.dim,
    targetLayer: ple.target_layer,
    quant: ple.quant,
    baseOffset: opts.baseOffset,
    cacheRows: opts.cacheRows,
    readRow: opfsPleRowReader(reader),
  });
  return activePleReader;
}

/** T873.2.1: Attach an OPFS-backed Sparse MoE ExpertLruCache for the active model. */
export function attachOpfsExperts(
  reader: Reader,
  memory: WebAssembly.Memory,
  room: Room,
  moe: Moe,
  entries: readonly ExpertIndexEntry[],
  maxSlots: number,
  ExpertClass?: ExpertCtor,
): ExpertLruCache {
  const Ctor = ExpertClass;
  if (!Ctor) throw new Error("forwardModule is not loaded: cannot construct ExpertLruCache.");
  ownedReaders.push(reader);
  activeExpertCache = new Ctor({
    room,
    reader: opfsExpertReader(reader, memory),
    experts: moe.experts,
    entries,
    maxSlots,
  });
  return activeExpertCache;
}

/** T873.2.2: Release all OPFS extension handles, LRU caches, and metadata on letGo() or load cancel. */

export type MoeOffloadPlan = {
  offload: boolean;
  maxSlots: number;
  budgetBytes: number;
};

let activeMoePlan: MoeOffloadPlan | null = null;
export const moeOffloadPlanNow = () => activeMoePlan;

/** T885.2.1: Decide whether a Sparse MoE checkpoint should offload experts to OPFS and compute recommended LRU slots. */
export function planMoeOffload(opts: {
  checkpointBytes: number;
  deviceMemoryGiB?: number;
  moe: Moe;
  layers: number;
  slotBytes: number;
  recommendSlots?: (p: { budgetBytes: number; slotBytes: number; totalExperts: number; topK: number }) => number;
}): MoeOffloadPlan {
  const gib = typeof opts.deviceMemoryGiB === "number" && opts.deviceMemoryGiB > 0 ? opts.deviceMemoryGiB : 4;
  const memBytes = gib * 1024 * 1024 * 1024;
  const offload = opts.checkpointBytes > memBytes * 0.45;
  const totalExperts = Math.max(opts.moe.experts, opts.layers * opts.moe.experts);
  const slotBytes = Math.max(1, opts.slotBytes);
  const budgetBytes = Math.max(slotBytes * opts.moe.top_k, Math.floor(memBytes * 0.25));
  const maxSlots = opts.recommendSlots
    ? opts.recommendSlots({ budgetBytes, slotBytes, totalExperts, topK: opts.moe.top_k })
    : Math.min(totalExperts, Math.max(opts.moe.top_k, Math.floor(budgetBytes / slotBytes)));
  const plan: MoeOffloadPlan = { offload, maxSlots, budgetBytes };
  activeMoePlan = plan;
  return plan;
}

export async function releaseExtensions(): Promise<void> {
  const readers = ownedReaders.splice(0, ownedReaders.length);
  activePleReader = null;
  activeExpertCache = null;
  activeMoePlan = null;
  activeMeta = { moe: null, sparseAttn: null, gatedResidual: null, ngramPle: null, ergo: false };
  for (const reader of readers) {
    await reader.close();
  }
}
