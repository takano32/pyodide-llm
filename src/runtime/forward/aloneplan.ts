// forward/aloneplan.ts (T740): GPU-only weight routing and plan construction split from forward/alone.ts.
import type { Force, Matrix, Opened, Remembered, Table, ToGpu } from "../contracts/gpu/protocol.ts";
import type { LayerKind, Tensor, TensorName, Tensors } from "../contracts/plan.ts";
import { packingOf } from "../jobs.ts";
import type { GpuForm, Hole } from "./alone.ts";
import { FFN_MATRICES, gpuHoles, gpuPacking, LAYER_MATRICES, placer } from "./alone.ts";
import { LAYER_KINDS } from "./kinds.ts";
import type { Header } from "./memory.ts";
import { REASONS } from "./reasons.ts";
import { ATTENTION, sizesOfForm } from "./sizes.ts";

export const FLOW_BYTES_DEFAULT = 64 * 2 ** 20;
export const FLOW_BYTES_MID = 32 * 2 ** 20;
export const FLOW_BYTES_MOBILE = 16 * 2 ** 20;
const FLOW_STALL_MS = 60000,
  FLOW_FROZEN_MS = 10000;

function nonNegativeFinite(value: number | undefined): number {
  return value !== undefined && Number.isFinite(value) && value > 0 ? value : 0;
}

function assertNonNegativeInt(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${name} must be a non-negative safe integer, got ${value}`);
  }
}

function assertPositiveInt(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive safe integer, got ${value}`);
  }
}

/** T1343: Tighten in-flight CPU->GPU staging buffer budget on memory-constrained mobile devices. */
export function gpuOnlyFlowBytes(deviceMemoryGb?: number): number {
  if (deviceMemoryGb !== undefined && Number.isFinite(deviceMemoryGb) && deviceMemoryGb > 0) {
    if (deviceMemoryGb <= 4) return FLOW_BYTES_MOBILE;
    if (deviceMemoryGb <= 8) return FLOW_BYTES_MID;
  }
  return FLOW_BYTES_DEFAULT;
}

export interface GpuOnlyRamSavings {
  cpuFullPeakBytes: number;
  gpuOnlyPeakBytes: number;
  stagingWindowBytes: number;
  savedBytes: number;
  reductionPercent: number;
}

/** T1343: Quantify CPU peak RAM savings of GPU-only placement + bounded staging window. */
export function measureGpuOnlyPeakRamSavings(input: {
  checkpointBytes: number;
  gpuOffloadedBytes: number;
  apartTableBytes?: number;
  deviceMemoryGb?: number;
}): GpuOnlyRamSavings {
  const checkpoint = nonNegativeFinite(input.checkpointBytes);
  const offloaded = Math.min(checkpoint, nonNegativeFinite(input.gpuOffloadedBytes));
  const apart = Math.min(checkpoint - offloaded, nonNegativeFinite(input.apartTableBytes));
  const stagingWindowBytes = gpuOnlyFlowBytes(input.deviceMemoryGb);
  const cpuFullPeakBytes = checkpoint;
  const gpuOnlyPeakBytes = checkpoint - offloaded - apart + stagingWindowBytes;
  const savedBytes = Math.max(0, cpuFullPeakBytes - gpuOnlyPeakBytes);
  const reductionPercent = cpuFullPeakBytes > 0 ? Math.round((savedBytes / cpuFullPeakBytes) * 1000) / 10 : 0;
  return { cpuFullPeakBytes, gpuOnlyPeakBytes, stagingWindowBytes, savedBytes, reductionPercent };
}
/** T3175.1: Hybrid CPU/RAM FFN offload plan (mirrors `src/python/engine/cpu_ffn_plan.py`). */
export interface CpuFfnPlan {
  totalLayers: number;
  cpuFfnCount: number;
  cpuFfnLayers: number[];
  totalGpuBytes: number;
  ffnTotalBytes: number;
  offloadedFfnBytes: number;
  gpuVramBytes: number;
  cpuRamBytes: number;
  vramSavedBytes: number;
  vramReductionPercent: number;
  fitsVram: boolean;
  needsWasm64: boolean;
  recommendedRamGb: number;
}

const WASM32_SAFE_RAM_BYTES = Math.floor(3.5 * 2 ** 30);
const GIB = 2 ** 30;
const FFN_MATRIX_SET = new Set<TensorName>(FFN_MATRICES);

/** T3175.1: Plan trailing FFN layers to offload to CPU/Wasm64 RAM so WebGPU VRAM fits `vramBudgetBytes`. */
export function planCpuFfnOffload(input: {
  totalLayers: number;
  totalGpuBytes: number;
  ffnBytesPerLayer: number | readonly number[];
  vramBudgetBytes: number;
  cpuFfnLayers?: number | "auto";
  stagingBytes?: number;
}): CpuFfnPlan {
  const { totalLayers, totalGpuBytes, ffnBytesPerLayer, vramBudgetBytes } = input;
  const stagingBytes = input.stagingBytes ?? FLOW_BYTES_DEFAULT;
  const mode = input.cpuFfnLayers ?? "auto";
  assertNonNegativeInt(totalLayers, "totalLayers");
  if (!Number.isFinite(totalGpuBytes) || totalGpuBytes < 0) throw new Error(`totalGpuBytes must be >= 0, got ${totalGpuBytes}`);
  if (!Number.isFinite(vramBudgetBytes) || vramBudgetBytes < 0) throw new Error(`vramBudgetBytes must be >= 0, got ${vramBudgetBytes}`);
  if (!Number.isFinite(stagingBytes) || stagingBytes < 0) throw new Error(`stagingBytes must be >= 0, got ${stagingBytes}`);

  let perLayer: number[];
  if (typeof ffnBytesPerLayer === "number") {
    if (!Number.isFinite(ffnBytesPerLayer) || ffnBytesPerLayer < 0) {
      throw new Error(`ffnBytesPerLayer must be >= 0, got ${ffnBytesPerLayer}`);
    }
    perLayer = Array.from({ length: totalLayers }, () => ffnBytesPerLayer);
  } else {
    if (ffnBytesPerLayer.length !== totalLayers) {
      throw new Error(`ffnBytesPerLayer length (${ffnBytesPerLayer.length}) must match totalLayers (${totalLayers})`);
    }
    perLayer = ffnBytesPerLayer.map((v) => {
      if (!Number.isFinite(v) || v < 0) throw new Error(`ffnBytesPerLayer entry must be >= 0, got ${v}`);
      return v;
    });
  }

  const ffnTotalBytes = perLayer.reduce((a, b) => a + b, 0);
  let count = 0;
  let offloaded = 0;
  if (mode === "auto") {
    while (count < totalLayers && totalGpuBytes - offloaded > vramBudgetBytes) {
      offloaded += perLayer[totalLayers - 1 - count];
      count++;
    }
  } else {
    count = Math.max(0, Math.min(totalLayers, Math.trunc(mode)));
    for (let l = totalLayers - count; l < totalLayers; l++) offloaded += perLayer[l];
  }

  const cpuFfnLayers = count > 0 ? Array.from({ length: count }, (_, i) => totalLayers - count + i) : [];
  const vramSavedBytes = Math.min(totalGpuBytes, offloaded);
  const gpuVramBytes = Math.max(0, totalGpuBytes - vramSavedBytes);
  const cpuRamBytes = count > 0 ? offloaded + stagingBytes : 0;
  const vramReductionPercent = totalGpuBytes > 0 ? Math.round((vramSavedBytes / totalGpuBytes) * 1000) / 10 : 0;
  const recommendedRamGb = cpuRamBytes > 10 * GIB ? 32 : cpuRamBytes > 4 * GIB ? 16 : 8;
  return {
    totalLayers,
    cpuFfnCount: count,
    cpuFfnLayers,
    totalGpuBytes,
    ffnTotalBytes,
    offloadedFfnBytes: offloaded,
    gpuVramBytes,
    cpuRamBytes,
    vramSavedBytes,
    vramReductionPercent,
    fitsVram: gpuVramBytes <= vramBudgetBytes,
    needsWasm64: cpuRamBytes > WASM32_SAFE_RAM_BYTES,
    recommendedRamGb,
  };
}

export type GpuOnlyWeights = ReturnType<typeof gpuOnlyWeights>;

/** T156: the weights of a model on the GPU alone. worker: the GPU's worker (gpu.ts, told to open with gpuOnlyPlan()),
 * tensors: llm.external_tensors(), size: the checkpoint's bytes. Returns { holes, place, stored, flow,
 * write(offset, bytes), room(), drained() }: write() puts the bytes outside the holes into memory at base +
 * place(offset), and posts those in them to the worker (a copy each); room() resolves once the worker is no more than
 * FLOW_BYTES behind, drained() once it has all of them; stored is what memory holds (the checkpoint less the holes).
 * gone(said) (T377): the worker takes no more (the bytes for it are dropped from then on); T491: lost() says why, and
 * room() and drained() throw it from then on, as they do where the worker took nothing for FLOW_STALL_MS. */
// T334.3: apart, a stretch of the checkpoint neither in the memory nor on the GPU (a Gemma 4's table of every layer's
// inputs, which stays where the model is kept as it comes: perlayer.ts's tableHole()), or null: its bytes go nowhere
// here, and place() leaves it out as it leaves the GPU's holes out
export function gpuOnlyWeights({
  memory,
  base,
  size,
  tensors,
  worker,
  apart = null,
  flowBytes = FLOW_BYTES_DEFAULT,
  cpuFfnLayers,
}: {
  memory: WebAssembly.Memory;
  base: number;
  size: number;
  tensors: Tensors;
  worker: { postMessage(message: ToGpu, transfer: Transferable[]): void };
  apart?: Hole | null;
  flowBytes?: number;
  cpuFfnLayers?: readonly number[];
}) {
  assertNonNegativeInt(base, "base");
  assertNonNegativeInt(size, "size");
  assertPositiveInt(flowBytes, "flowBytes");
  if (apart !== null) {
    assertNonNegativeInt(apart[0], "apart[0]");
    assertNonNegativeInt(apart[1], "apart[1]");
    if (apart[1] < apart[0]) {
      throw new Error(`apart range is inverted: [${apart[0]}, ${apart[1]}]`);
    }
  }
  const holes = gpuHoles(tensors, cpuFfnLayers),
    all = apart ? [...holes, apart].sort((a, b) => a[0] - b[0]) : holes,
    place = placer(all);
  const holeBytes = all.reduce((sum, [start, end]) => sum + (end - start), 0);
  const stored = size - holeBytes;
  if (stored < 0) {
    throw new Error(`hole bytes (${holeBytes}) exceed checkpoint size (${size})`);
  }
  const flow = new SharedArrayBuffer(8),
    taken = new BigInt64Array(flow);
  const wakeResolvers = new Set<() => void>();
  let sent = 0n,
    peakInFlight = 0n,
    lost: string | undefined;
  const gone = (why: string) => {
    lost ??= why;
    Atomics.notify(taken, 0);
    for (const wake of wakeResolvers) wake();
    wakeResolvers.clear();
  };
  const wait = async (ahead: bigint) => {
    let seen = Atomics.load(taken, 0),
      moved = performance.now();
    while (!lost && sent - seen > ahead) {
      const asked = performance.now();
      if (Atomics.waitAsync) {
        await Atomics.waitAsync(taken, 0, seen, 1000).value;
      } else {
        await new Promise<void>((resolve) => {
          let done = false;
          const finish = () => {
            if (done) return;
            done = true;
            clearTimeout(timer);
            wakeResolvers.delete(finish);
            resolve();
          };
          const timer = setTimeout(finish, 10);
          wakeResolvers.add(finish);
        });
      }
      const now = Atomics.load(taken, 0),
        at = performance.now();
      if (now !== seen) [seen, moved] = [now, at];
      // (T491's review: a wait that took far longer than the second it asked for is the page frozen (a tab in the
      // background, a sleeping phone), with the GPU's worker: no word of the worker's silence, and the load goes on)
      else if (at - asked > FLOW_FROZEN_MS) moved = at;
      else if (at - moved > FLOW_STALL_MS) gone(REASONS.quiet(FLOW_STALL_MS));
    }
    if (lost) throw new Error(lost);
  };
  const copyToMemory = (dstOffset: number, src: Uint8Array) => {
    const end = dstOffset + src.byteLength;
    if (dstOffset < 0 || end > memory.buffer.byteLength) {
      throw new Error(
        `WASM memory write out of bounds: [${dstOffset}, ${end}) exceeds buffer size ${memory.buffer.byteLength}`,
      );
    }
    new Uint8Array(memory.buffer, dstOffset, src.byteLength).set(src);
  };
  const post = (offset: number, chunk: Uint8Array, from: number, to: number) => {
    if (lost) return;
    const bytes = chunk.slice(from, to);
    try {
      worker.postMessage({ type: "weights", offset: offset + from, bytes }, [bytes.buffer]);
    } catch (err) {
      gone(REASONS.notStarted(err instanceof Error ? err.message : String(err)));
      throw err;
    }
    sent += BigInt(to - from);
    const inFlight = sent - Atomics.load(taken, 0);
    if (inFlight > peakInFlight) peakInFlight = inFlight;
  };
  return {
    holes: all,
    place,
    stored,
    flow,
    write(offset: number, chunk: Uint8Array) {
      assertNonNegativeInt(offset, "offset");
      if (chunk.length === 0) return;
      let at = 0;
      for (const hole of all) {
        const [start, end] = hole;
        if (end <= offset + at || start >= offset + chunk.length) continue;
        const from = Math.max(start - offset, at),
          to = Math.min(end - offset, chunk.length);
        if (from > at) copyToMemory(base + place(offset + at), chunk.subarray(at, from));
        if (hole !== apart) post(offset, chunk, from, to);
        at = to;
      }
      if (at < chunk.length) copyToMemory(base + place(offset + at), chunk.subarray(at));
    },
    flowBytes,
    peakInFlightBytes: () => Number(peakInFlight),
    room: () => wait(BigInt(flowBytes)),
    /** every byte posted is on the GPU (or was dropped by a GPU that failed) */
    drained: () => wait(0n),
    /** T377: the GPU's worker takes no more of them (said: what the browser said of it): what waits for it stops
     * waiting, now, and throws why (T491) */
    gone: (said: string | undefined) => gone(REASONS.notStarted(said)),
    /** T491: why the worker takes no more (it is gone, or took nothing for FLOW_STALL_MS), or undefined */
    lost: () => lost,
  };
}
// T334.1: what a layer's places in a Gemma 4's stacks are read from (Python's layer_facts(): the plan's layers, or T334.3
// stackFactsOf() below, of the form): its kind, whether its heads are the wide ones, its place in its attention's stacks (q, o) and
// in those of k and v (-1: it reads another's), whether its FFN is the wider one, and its place in its FFN's stacks
export type StackFact = { kind: LayerKind; wide: boolean; stack: number; kept: number; double: boolean; ffn: number };
/** T334.1: every layer's place in a Gemma 4's stacks of its narrow and wide heads and of its narrower and wider FFN, by
 * the tensor's name (-1: the layer has none of it), and of the projection of its embedded rows into the inputs of every
 * layer (perLayer), a matrix of the model's, not a layer's: the first's. None where every stack is every layer's (no wide
 * heads, no wider FFN, no layer that reads another's keys and values, no such inputs). T334.3: of the plan's layers
 * (engine.ts, the GPU's plan as it starts) and of the form's (gpuOnlyPlan() below, the plan a model on the GPU alone
 * opens with, before there is a plan): the two are the same places */
export function stackPlacesOf(facts: StackFact[], perLayer: boolean): Partial<Record<TensorName, number[]>> {
  if (!facts.some(({ wide, double, kept }) => wide || double || kept < 0) && !perLayer) return {};
  return Object.fromEntries(
    (
      [
        [["per_layer_projection"], (_: StackFact, l: number) => (l === 0 ? 0 : -1)],
        [["wq", "wo"], ({ kind, wide, stack }: StackFact) => (kind === "attention" && !wide ? stack : -1)],
        [["wq_wide", "wo_wide"], ({ kind, wide, stack }: StackFact) => (kind === "attention" && wide ? stack : -1)],
        [["wk", "wv"], ({ kind, wide, kept }: StackFact) => (kind === "attention" && !wide ? kept : -1)],
        [["wk_wide", "wv_wide"], ({ kind, wide, kept }: StackFact) => (kind === "attention" && wide ? kept : -1)],
        [["w1", "w2", "w3"], ({ double, ffn }: StackFact) => (double ? -1 : ffn)],
        // (T334.2: and of its wider FFN, which a token's steps run: no block runs a layer of it)
        [["w1_double", "w2_double", "w3_double"], ({ double, ffn }: StackFact) => (double ? ffn : -1)],
      ] satisfies [TensorName[], (fact: StackFact, l: number) => number][]
    ).flatMap(([names, place]) => names.map((name) => [name, facts.map(place)] as const)),
  );
}

// T334.3: every layer's facts of its places in the stacks (StackFact above), of the form, as Python's layer_facts()
// says them of the plan (engine/plan.py, its Dims's layers()): a layer's place among the attending layers of its heads'
// size (the form's wide), among those of them that keep keys and values of their own (none of the form's kv_shared:
// -1), and among the layers of its FFN's width (the form's double). A layer of another kind's places are its own kind's
// (no Gemma 4 has one: the stacks of every layer's, where they are of some layers, are a Gemma 4's alone)
function stackFactsOf(kinds: LayerKind[], { wide, kv_shared, double: doubled }: GpuForm): StackFact[] {
  const double = doubled ?? [],
    attending = kinds.flatMap((kind, l) => (kind === ATTENTION ? [l] : [])),
    wideLayers = wide?.layers ?? [],
    shared = kv_shared?.layers ?? [];
  return kinds.map((kind, l) => {
    const isWide = wideLayers.includes(l),
      alike = attending.filter((one) => wideLayers.includes(one) === isWide),
      isDouble = double.includes(l);
    const place = kinds.slice(0, l).filter((other) => other === kind).length;
    return {
      kind,
      wide: isWide,
      stack: kind === ATTENTION ? alike.indexOf(l) : place,
      kept: kind === ATTENTION ? alike.filter((one) => !shared.includes(one)).indexOf(l) : place,
      double: isDouble,
      ffn: kinds.map((_, one) => one).filter((one) => double.includes(one) === isDouble).indexOf(l),
    };
  });
}
/** T156: what the GPU's worker opens with (gpu/start.ts's open(): the device, and a buffer for every piece of every layer's
 * matrices, before a byte comes): each matrix's rows and length and, a layer each, where its values and scales start in
 * the checkpoint (the offsets the bytes come with). T210: and the tables' ({ classifier, embedding }, the embedding
 * null where the classifier is it: { rows, n, at: [values, scales] } each, in the checkpoint too) */
// T271.4: form, the model's (FORM): a Qwen3.5's linear-attention layers, whose matrices (and the attending layers') are
// of the layers of their kind alone: the plan says every layer's kind and its place among the layers of its kind then,
// and those matrices' kind (of), as the plan of { type: "start" } does
function tableOf(t: Tensor, name: string): Table {
  if (t.shape.length < 2) {
    throw new Error(`table ${name} requires at least 2 dimensions, got ${t.shape.length}`);
  }
  return { rows: t.shape[0], n: t.shape[1], packing: gpuPacking(t.kind), at: [t.offset, t.scales] };
}

export function gpuOnlyPlan(
  header: Header,
  tensors: Tensors,
  force: Force = {},
  remembered?: Remembered,
  form: GpuForm = {},
  cpuFfnLayers?: readonly number[],
): Opened {
  const isLayerKind = (k: string): k is LayerKind => k in LAYER_KINDS;
  const layers = header[2];
  assertNonNegativeInt(layers, "header.layers");
  const kinds = sizesOfForm(header, form, LAYER_KINDS).kinds.filter(isLayerKind),
    mixed = kinds.some((kind) => kind !== ATTENTION);
  const places = kinds.map((kind, l) => kinds.slice(0, l).filter((other) => other === kind).length);
  // (T334.3: every layer's place in a Gemma 4's stacks of some of its layers, as the GPU's plan has them when it starts:
  // stackPlacesOf(), of the form's layers as Python's layer_facts() makes them of its plan)
  const stacks = stackPlacesOf(stackFactsOf(kinds, form), Boolean(form.per_layer));
  // (T232: the bytes of a layer's values are its packing's, jobs.ts's PACKED; T547.1: its name is what the GPU's worker is told)
  const matrices = Object.fromEntries(
    LAYER_MATRICES.flatMap((name): [string, Matrix][] => {
      const t = tensors[name];
      if (!t) return [];
      if (t.shape.length < 2) {
        throw new Error(`matrix ${name} requires at least 2 dimensions, got ${t.shape.length}`);
      }
      // (T334.3: a matrix of the model's, not a layer's, is one layer of a stack: a Gemma 4's projection of its embedded rows)
      const [rows, n] = t.shape.slice(-2),
        perLayer = rows * n;
      const at = stacks[name],
        of = mixed ? kinds.find((kind) => LAYER_KINDS[kind].gpu?.names.includes(name)) : undefined;
      const count = at ? (t.shape.length === 3 ? t.shape[0] : 1) : of ? kinds.filter((kind) => kind === of).length : layers;
      const excludeFfn = cpuFfnLayers && cpuFfnLayers.length > 0 && FFN_MATRIX_SET.has(name) ? new Set(cpuFfnLayers) : null;
      // (T547.3.7: a stack whose layers are each of a kind of their own, each layer where its own part is)
      const tLayers = t.layers;
      if (tLayers) {
        if (excludeFfn) {
          const keptIdx = tLayers.map((_, l) => l).filter((l) => !excludeFfn.has(l));
          if (keptIdx.length === 0) return [];
          const mappedAt = Array.from({ length: layers }, (_, l) => {
            const baseIdx = at ? at[l] : l;
            if (baseIdx < 0 || excludeFfn.has(l)) return -1;
            return keptIdx.indexOf(baseIdx);
          });
          return [
            [
              name,
              {
                rows,
                n,
                packing: "layers",
                packings: keptIdx.map((i) => gpuPacking(tLayers[i].kind)),
                layers: keptIdx.map((i): [number, number] => [tLayers[i].offset, tLayers[i].scales]),
                ...(of ? { of } : {}),
                at: mappedAt,
              },
            ],
          ];
        }
        return [
          [
            name,
            {
              rows,
              n,
              packing: "layers",
              packings: tLayers.map((part) => gpuPacking(part.kind)),
              layers: tLayers.map((part): [number, number] => [part.offset, part.scales]),
              ...(of ? { of } : {}),
            },
          ],
        ];
      }
      const packing = packingOf(t.kind);
      if (!packing) throw new Error(`unpacked matrix kind on GPU alone: ${t.kind}`);
      if (!Number.isFinite(t.group) || t.group <= 0) {
        throw new Error(`matrix ${name} requires positive group size, got ${t.group}`);
      }
      const layerBytes = packing.rowBytes(perLayer);
      const allOffsets = Array.from({ length: count }, (_, l): [number, number] => [
        t.offset + l * layerBytes,
        t.scales + ((l * perLayer) / t.group) * packing.scale,
      ]);
      if (excludeFfn) {
        const keptIdx = Array.from({ length: count }, (_, l) => l).filter((l) => !excludeFfn.has(l));
        if (keptIdx.length === 0) return [];
        const mappedAt = Array.from({ length: layers }, (_, l) => {
          const baseIdx = at ? at[l] : l;
          if (baseIdx < 0 || excludeFfn.has(l)) return -1;
          return keptIdx.indexOf(baseIdx);
        });
        return [
          [
            name,
            {
              rows,
              n,
              packing: gpuPacking(t.kind),
              layers: keptIdx.map((i) => allOffsets[i]),
              ...(of ? { of } : {}),
              at: mappedAt,
            },
          ],
        ];
      }
      return [
        [
          name,
          {
            rows,
            n,
            packing: gpuPacking(t.kind),
            layers: allOffsets,
            ...(of ? { of } : {}),
            ...(at ? { at } : {}),
          },
        ],
      ]; // (T533: ternary's scales float16s)
    }),
  );
  const embedding = tensors.token_embedding_table;
  if (!embedding) throw new Error("missing token_embedding_table");
  const classifier = tensors.wcls ?? embedding;
  const tables = {
    classifier: tableOf(classifier, tensors.wcls ? "wcls" : "token_embedding_table"),
    embedding: classifier.offset === embedding.offset ? null : tableOf(embedding, "token_embedding_table"),
  };
  return { layers, matrices, tables, force, remembered, ...(mixed ? { kinds, places } : {}) };
}

// (T349) what forward.ts and the other modules read besides, which was not exported where it was one file
