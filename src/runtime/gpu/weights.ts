// The weights onto the GPU: every layer's matrices and vectors and a token's tables, from the shared memory or (a
// model on the GPU alone, T156) as routes of the checkpoint that start.ts's take() writes; a matrix past a buffer in
// pieces (T155), the layout of a token's joined matrices (T152), and the widening of int6 (T155) with its check.
// (T352: a module of the model's GPU worker, gpu.ts, which a bundler links it into: T367.3)

import { STORAGE, COPY_DST, COPY_SRC, CHUNK, rowBytes, stopping, within, buffer, uniform, copyIn, readBack,
  validated, pipelineOf, bind, dispatch, angleHeadsOf } from "./device.ts";
import { sixDispatch, sixValues } from "../shaders/steps.ts";
import { CODEBOOK_BYTES } from "../shaders/superblocks.ts";
import { mapBlockPackings } from "../shaders/common.ts";
import { ENGINE } from "../shaders/engine.ts";
import { PACKINGS, packingAt, packingsOf } from "./packings.ts";
import type { Model, Open, Bound } from "./device.ts";
import type { GpuPacking, Matrix, Table, Tables, Vector, Vectors } from "../contracts/gpu/protocol.ts";
import type { TensorName } from "../contracts/plan.ts";

// T368.6: this module's record, m.weights, as uploadLayers() makes it and the rest fills it (what is null there until
// its part has gone up is read with a ! by the modules that come after).
// a piece of a matrix: its first row, its rows, and for every layer its values and scales (buffers of its own, or its
// ranges of the layer's joined ones)
// (T547.2.3: no scales where its blocks hold them, Q4_K's)
// (T547.3.3: and its packing, which a token's step chooses the pipeline of llama.cpp's blocks by: tokens.ts's matrix())
type Piece = { first: number; rows: number; layers: [Bound, Bound | null, GpuPacking][] };
// (T547.3.1: packing and packings, the plan's: a stack whose layers are each of a packing of its own has them by place)
type MatrixOn = { rows: number; n: number; packing: Matrix["packing"]; packings?: GpuPacking[]; pieces: Piece[] };
// T152: where a matrix is in a layer's joined buffers, and those buffers' sizes ([values, scales] each)
type Home = { joined: string; at: [number, number] };
// (T547.2.4: vAt, where v is written after q and k in the buffer of the three where it is apart from them, of another
// packing: attention.ts's split; 0 where the three are one matrix. T547.3.2: kAt, where k is written after q where the
// two are apart as well, 0 where they are one; up, whether gate and up are apart, written each into a buffer of its own
// and joined by the activation's dispatch)
type Together = { homes: Partial<Record<TensorName, Home>>; sizes: { [joined: string]: [number, number] }; vAt: number; kAt: number; up: boolean };
// T625: a buffer of each of the plan's vectors, by their names; every model has attention and ffn
type GpuVectors = { [name in keyof Vectors]: GPUBuffer };
// T625: a record by names of its own (the plan's matrices and vectors, a token's homes), entry by entry, by those names
// (Object.entries says string)
function named<K extends string, V>(record: Partial<Record<K, V>>): [K, NonNullable<V>][] {
  const isKey = (key: string): key is K => Object.prototype.hasOwnProperty.call(record, key);
  const out: [K, NonNullable<V>][] = [];
  for (const key of Object.keys(record)) {
    if (!isKey(key)) continue;
    const value = record[key];
    if (value !== undefined && value !== null) out.push([key, value]);
  }
  return out;
}
// (T547.2.3: no scales where its matrices' blocks hold them)
// (T547.3.3: and their packing, every matrix's of them)
type Joined = { [joined: string]: [GPUBuffer, GPUBuffer | null, GpuPacking] };
// T156: a stretch of the checkpoint, [start, end), the buffer it goes to, the offset in it, and the line of UPLOADS
// its bytes go up by (T533's halves: ternary's float16 scales, widened to float32, twice their bytes there; T634.3's
// spread: binary weights, as ternary's codes, twice their bytes there)
import { UPLOADS, routed, unwritten } from "./weights-route.ts";
import type { Route, Widen } from "./weights-route.ts";
// T642.8: how the bytes of a packing's values (packings.ts's up) or its scales (scaleUp) go up, a line a way:
//   into(m, widen, target, address, bytes)    the checkpoint's bytes [address, address + bytes) of the shared memory
//                                             into target
//   routed(m, route, from, to, offset, bytes) (T156, a model on the GPU alone) the bytes [from, to) of the checkpoint
//                                             of a route (bytes holds those from offset on), as they come
// T533: the bytes of a group's scale in the checkpoint: ternary's a float16, int8's (and int6's) a float32. The GPU
// holds every one as a float32 (scaleBytes below count those)
// (T547.2.1: the packing's, packings.ts)
const scalesOf = ({ n, packing }: { n: number; packing: GpuPacking }) => PACKINGS[packing].scales(n);

// T1073: Table-driven per-quantization upload descriptors derived from PACKINGS so adding a new packing requires zero upload branches.
type PackingUploadSlice = {
  gpuValueBytes: number;
  gpuScaleBytes: number;
  storedValuesOffset: number;
  storedValuesBytes: number;
  storedScalesOffset: number;
  storedScalesBytes: number;
};
type PackingUploadSpec = {
  packing: GpuPacking;
  valuesWay: (typeof PACKINGS)[GpuPacking]["up"];
  scalesWay: (typeof PACKINGS)[GpuPacking]["scaleUp"];
  hasSeparateScales: boolean;
  usesCodebookGrid: boolean;
  needsWidener: boolean;
  slice(n: number, first: number, rows: number, valuesAt: number, scalesAt: number): PackingUploadSlice;
};
function makeUploadSpec(packing: GpuPacking): PackingUploadSpec {
  const held = PACKINGS[packing];
  return {
    packing,
    valuesWay: held.up,
    scalesWay: held.scaleUp,
    hasSeparateScales: held.scale > 0,
    usesCodebookGrid: held.grid,
    needsWidener: held.up === "widen",
    slice(n, first, rows, valuesAt, scalesAt) {
      const perRowScales = held.scales(n);
      const gpuValueBytes = rows * held.row(n);
      const gpuScaleBytes = rows * perRowScales * 4;
      const storedValuesOffset = valuesAt + held.stored(first * n);
      const storedValuesBytes = held.stored(rows * n);
      const storedScalesOffset = scalesAt + first * perRowScales * held.scale;
      const storedScalesBytes = rows * perRowScales * held.scale;
      return { gpuValueBytes, gpuScaleBytes, storedValuesOffset, storedValuesBytes, storedScalesOffset, storedScalesBytes };
    },
  };
}
const PACKING_UPLOAD_TABLE: Record<GpuPacking, PackingUploadSpec> = {
  int8: makeUploadSpec("int8"),
  int6: makeUploadSpec("int6"),
  ternary: makeUploadSpec("ternary"),
  binary: makeUploadSpec("binary"),
  ...mapBlockPackings((packing) => makeUploadSpec(packing)),
};
function planPackingUploadSlice(packing: GpuPacking, n: number, first: number, rows: number, valuesAt: number, scalesAt: number): PackingUploadSlice {
  return PACKING_UPLOAD_TABLE[packing].slice(n, first, rows, valuesAt, scalesAt);
}

// T642.8 / T1073: a packing's values, then its scales, dispatched via PACKING_UPLOAD_TABLE
function putUp(m: Model, widen: Widen | null, packing: GpuPacking, values: Bound, scales: Bound | null, slice: PackingUploadSlice) {
  const spec = PACKING_UPLOAD_TABLE[packing];
  UPLOADS[spec.valuesWay].into(m, widen, values, slice.storedValuesOffset, slice.storedValuesBytes);
  if (scales && slice.storedScalesBytes) {
    UPLOADS[spec.scalesWay].into(m, widen, scales, slice.storedScalesOffset, slice.storedScalesBytes);
  }
}
// T642.8 / T1073: the routes of a packing's values and scales, dispatched via PACKING_UPLOAD_TABLE
function routesOf(routes: Route[], packing: GpuPacking, values: Bound, scales: Bound | null, slice: PackingUploadSlice) {
  const spec = PACKING_UPLOAD_TABLE[packing];
  routes.push([slice.storedValuesOffset, slice.storedValuesOffset + slice.storedValuesBytes, values.buffer ?? values, values.offset ?? 0, spec.valuesWay]);
  if (scales && slice.storedScalesBytes) {
    routes.push([slice.storedScalesOffset, slice.storedScalesOffset + slice.storedScalesBytes, scales.buffer ?? scales, scales.offset ?? 0, spec.scalesWay]);
  }
}
// T209: a piece of a table
// (T547.3.6: no scales where the table's blocks hold them; an IQ type's binds the codebooks there)
type TablePiece = { first: number; rows: number; values: GPUBuffer; scales: GPUBuffer | null };
type Weights = {
  matrices: Partial<Record<TensorName, MatrixOn>>;
  together: Together | null;
  unjoined: string | null;
  joined: Joined[];
  widen: Widen | null;
  routes: Route[] | null;
  // (T299: which of its bytes are there, a bit each: a byte that comes twice is one byte)
  partial: Map<GPUBuffer, Map<number, { bytes: Uint8Array<ArrayBuffer>; there: number }>> | null;
  vectors: GpuVectors | null;
  tables: { classifier: TablePiece[]; embedding: TablePiece[] } | null;
  finalNorm: GPUBuffer | null;
  finalBias: GPUBuffer | null;
  positions: GPUBuffer | null;
  angleTable: GPUBuffer | null;
  // T261.4.2: a Gemma 3's local layers' table of RoPE, laid out as angleTable (null: none)
  localAngleTable: GPUBuffer | null;
  // T271.1: a rotated basis's signs, by the width a matrix reads (null: the model's own basis)
  signs: Record<number, GPUBuffer> | null;
};
// what tablesOf() reads of a plan: the tables of a model on the GPU alone as it opens, else a token's
type Tabled = { tables?: Tables; tokens: Tables | null };
// T547.3.4, T547.3.6: the codebooks of llama.cpp's IQ types, the checkpoint's row as it is, a buffer a model, made where
// its first matrix or table of an IQ type goes up: bound where an int8 matrix binds its scales (its pieces' and joined
// buffers' second, a table piece's scales), which the model owns
// (T547.3.7: a model on the GPU alone makes it as it opens, before the shared memory is handed: its bytes go in then,
// gridsFilled(), from start()'s plan: the codebooks stay in the CPU's memory too, whose kernels make their tables of
// them)
const codebooksOn = new WeakMap<Open, { buffer: GPUBuffer; filled: boolean }>();
function gridsOf(m: Open) {
  let made = codebooksOn.get(m);
  if (!made) {
    made = { buffer: buffer(m, CODEBOOK_BYTES, STORAGE | COPY_DST), filled: false };
    codebooksOn.set(m, made);
    if (m.memory) gridsFilled(m);
  }
  return made.buffer;
}
function gridsFilled(m: Model) {
  const made = codebooksOn.get(m);
  if (!made || made.filled) return;
  // (T547.3.4's review: a model of an IQ type without them is no model the CPU made)
  if (!m.plan.codebooks) throw new Error("The model has matrices of llama.cpp's IQ types, and its plan no codebooks.");
  copyIn(m, made.buffer, m.plan.codebooks, CODEBOOK_BYTES);
  made.filled = true;
}

// every layer's matrices (values and scales, as the checkpoint holds them; T154: no w3 where there is no gate) and its
// vectors: the weights of its two norms, and (T153) Qwen2's biases of q, k and v, Qwen3's norms of a head of q and of
// k, (T154) GPT-2's and GPT-NeoX's biases of the two LayerNorms and of every matrix (plan.vectors: each one's address in
// the shared memory and its floats a layer). T155: a matrix in pieces of whole rows (piecesOf), a buffer of values and
// one of scales each; int6 (plan.matrices' six) widened to int8 on the way (widener), its scales as they are (the
// quarter of an int6 group's is already the int8 values' scale, T98). The addresses are Numbers in a 64-bit memory too
// (exact to 2^53; the views and copies take them as they are). T232: ternary (plan.matrices' ternary) as it is, a row
// of n weights n / 4 bytes (rowBytes)
// T152: where a token goes on the GPU too (plan.tokens), q, k and v are one matrix a layer, and gate and up one (the
// layer of a token reads them so: shaders/fused.ts's fusedMatVec and fusedDp4aMatVec, T150 and T175), each a range of it for
// the prompt's tiled shaders (tokensLayout), and the classifier, the embedding, the final norm and RoPE's table go up
// as well (uploadTokens)
// T156, a model on the GPU alone (alone: its record has routes): the layers' buffers are made as the worker opens,
// before a byte comes, and each stretch of the checkpoint they hold is a route ([start, end) in the checkpoint, the
// buffer and its offset) that routed() writes the bytes to as they come; the rest (the tables, the norms) goes up from
// the shared memory as start() is asked (uploadRest)
// T378.4: what goes up is this module's record, m.weights, which it alone sets (uploadLayers() makes it, the rest
// fills it) and the others read: the matrices' pieces and the layers' joined buffers, the vectors, a token's tables,
// its final norm and positions and RoPE's table, and why a token's layer could not be joined (unjoined, T152)
async function upload(m: Model) {
  try {
    const bytes = await uploadLayers(m);
    if (stopping) return bytes;
    return bytes + (await uploadRest(m));
  } finally {
    m.weights?.widen?.done();
  }
}
// (T626: alone, a model on the GPU alone as it opens, before its checkpoint comes and start()'s plan and the memory with
// it; else started, the record as start() has it)
async function uploadLayers(m: Open) {
  const { plan } = m, started = m.memory === null ? null : m, alone = !started;
  let bytes = 0;
  // (T547.3.1: a matrix whose layers are each of a packing of its own in pieces of the rows its widest rows fit)
  const matrices = Object.fromEntries(Object.entries(plan.matrices).map(([name, matrix]): [string, MatrixOn] => {
    const { rows, n, packing, packings } = matrix, widest = Math.max(...packingsOf(matrix).map((one) => rowBytes({ n, packing: one })));
    return [name, { rows, n, packing, ...(packings ? { packings } : {}), pieces: piecesOf(m, rows, widest).map(([first, count]) => ({ first, rows: count, layers: [] })) }];
  }));
  // (routes, partial: T156, a model on the GPU alone; the routes of the checkpoint's stretches, and the bytes of a word
  // that wait for the rest of it, routed())
  m.weights = { matrices, together: null, unjoined: null, joined: [], widen: null, routes: alone ? [] : null, partial: alone ? new Map() : null,
    vectors: null, tables: null, finalNorm: null, finalBias: null, positions: null, angleTable: null,
    localAngleTable: null, signs: null };
  const together = plan.tokens ? tokensLayout(m) : null;
  m.weights.together = together;
  // (a model on the GPU alone opens before its tables are placed, and is int8: T156)
  const tables = together && started ? Object.values(tablesOf(started.plan)) : [];
  const six = [...Object.values(plan.matrices).flatMap(packingsOf), ...tables.map((table) => table.packing)].some((packing) => PACKINGS[packing].up === "widen");
  // (kept for the tables, uploadRest; upload() lets it go)
  const widen = m.weights.widen = six && started ? await widener(started, tables) : null;
  // (T156: a model on the GPU alone reads its first layer back to check a token's layer against: firstLayer)
  const usage = STORAGE | COPY_DST | (alone ? COPY_SRC : 0);
  const { routes } = m.weights;
  // (T547.3.4: the codebooks of llama.cpp's IQ types, where a matrix of one reads them: gridsOf())
  const grids = Object.values(plan.matrices).some((matrix) => packingsOf(matrix).some((packing) => PACKINGS[packing].grid)) ? gridsOf(m) : null;
  for (let l = 0; l < plan.layers; l++) {
    // a layer's matrices that are one (T152): a buffer of values and one of scales for all of them (T271.3: where the
    // layer has them: q, k and v the attending layers' alone, where they are theirs: an LFM2's and a Qwen3.5's)
    // (T334.2: and of a stack's layers alone, where it is of some of them: a Gemma 4's narrow and wide q, k and v, its
    // narrower and wider gate and up, each joined apart)
    const has = (joinedName: string) => {
      if (!together) return false;
      return named(together.homes).some(([name, home]) => {
        const mSpec = plan.matrices[name];
        return Boolean(mSpec && home.joined === joinedName && (!mSpec.of || mSpec.of === plan.kinds?.[l]) && !(mSpec.at && mSpec.at[l] < 0));
      });
    };
    const packingOf = (joinedName: string) => {
      const entry = together && named(together.homes).find(([, home]) => home.joined === joinedName);
      const mSpec = entry ? plan.matrices[entry[0]] : undefined;
      if (!mSpec) throw new Error(`missing joined matrix ${joinedName}`);
      return packingAt(mSpec, 0);
    };
    const joined = together && Object.fromEntries(Object.entries(together.sizes).filter(([name]) => has(name)).map(([name, [valueBytes, scaleBytes]]): [string, Joined[string]] =>
      [name, [buffer(m, valueBytes, usage), scaleBytes ? buffer(m, scaleBytes, usage) : PACKINGS[packingOf(name)].grid ? grids : null, packingOf(name)]]));
    if (joined) m.weights.joined.push(joined);
    for (const [name, matrix] of named(plan.matrices)) {
      // (T545: a matrix of the layers of a kind, an LFM2's attending or convolution layers', at the layer's place among
      // them, and none in a layer of another kind: its pieces' layers are by those places. T626: of is set only for
      // models of mixed kinds, whose plans, start()'s and forward/alone.ts's gpuOnlyPlan()'s, carry kinds and places)
      if (matrix.of && plan.kinds?.[l] !== matrix.of) continue;
      // (T334.1: and of a stack of some layers whatever their kinds, at the layer's place in it, none in another layer: a
      // Gemma 4's narrow and wide heads' and its narrower FFN's)
      if (matrix.at && matrix.at[l] < 0) continue;
      // (T547.3.1: held, the layer's rows as its packing holds them, where each layer has a packing of its own)
      const place = matrix.at ? matrix.at[l] : matrix.of ? (plan.places?.[l] ?? l) : l, [valuesAt, scalesAt] = matrix.layers[place], held = { n: matrix.n, packing: packingAt(matrix, place) };
      const home = together?.homes[name], row = rowBytes(held), perRow = scalesOf(held);
      const storedMatrix = m.weights.matrices[name];
      if (!storedMatrix) continue;
      for (const piece of storedMatrix.pieces) {
        const valueBytes = piece.rows * row, scaleBytes = piece.rows * perRow * 4;
        // its own buffers, or its range of the layer's joined ones (T547.2.3: no scales where its blocks hold them)
        const joinedSlot = home && joined ? joined[home.joined] : undefined;
        const joinedScale = joinedSlot?.[1];
        const [values, own]: [Bound, Bound | null] = home && joinedSlot
          ? [{ buffer: joinedSlot[0], offset: home.at[0], size: valueBytes }, perRow && joinedScale ? { buffer: joinedScale, offset: home.at[1], size: scaleBytes } : null]
          : [buffer(m, valueBytes, usage), perRow ? buffer(m, scaleBytes, usage) : null];
        // (T547.3.4: an IQ type's binds the codebooks in their place)
        const scales = own ?? (PACKING_UPLOAD_TABLE[held.packing].usesCodebookGrid ? grids : null);
        const slice = planPackingUploadSlice(held.packing, matrix.n, piece.first, piece.rows, valuesAt, scalesAt);
        // (T156: a model on the GPU alone routes the bytes as they come)
        if (!started) { if (routes) routesOf(routes, held.packing, values, own, slice); }
        else putUp(started, widen, held.packing, values, own, slice);
        piece.layers.push([values, scales, held.packing]);
        bytes += valueBytes + scaleBytes;
      }
    }
    if (alone) continue;
    // what was written waits in memory until the GPU takes it: let it, before more comes
    await within(m.device.queue.onSubmittedWorkDone(), `layer ${l + 1}'s weights`);
    if (stopping) return bytes;
  }
  return bytes;
}
// the tables of a token (where the layers are joined for them, T152), and the norms, from the shared memory
async function uploadRest(m: Model) {
  const { plan } = m;
  let bytes = 0;
  // (T547.3.7: the codebooks of a model on the GPU alone, made as it opened)
  gridsFilled(m);
  if (m.weights.together) bytes += await uploadTokens(m, m.weights.widen);
  const vectors: Partial<GpuVectors> = {};
  for (const [name, { at, size, of, count }] of named<keyof Vectors, Vector>(plan.vectors)) {
    // (T545: of the layers of a kind, where it is theirs alone; T334.1: of its stack's, where it says how many)
    const vectorBytes = (count ?? (of ? plan.kinds.filter((kind) => kind === of).length : plan.layers)) * size * 4;

    const made = vectors[name] = buffer(m, vectorBytes, STORAGE | COPY_DST);
    if (at > 0) {
      copyIn(m, made, at, vectorBytes);
    } else if (plan.layerNorm && (name === "attention" || name === "ffn")) {
      m.device.queue.writeBuffer(made, 0, new Float32Array(vectorBytes / 4).fill(1));
    }
    bytes += vectorBytes;
  }
  // (all of them: the loop made one of each of the plan's vectors, whose attention and ffn every model has)
  const { attention, ffn, ...restVectors } = vectors;
  if (!attention || !ffn) throw new Error("GPU model vectors missing required attention or ffn norm buffers.");
  m.weights.vectors = { ...restVectors, attention, ffn };
  // T271.1: a rotated basis's signs of each width, from the shared memory (Python's derived tables)
  if (plan.rotated) {
    m.weights.signs = {};
    for (const { width, at } of plan.rotated.signs) {
      m.weights.signs[width] = buffer(m, width * 4, STORAGE | COPY_DST);
      copyIn(m, m.weights.signs[width], at, width * 4);
      bytes += width * 4;
    }
  }
  return bytes;
}

// T155: the pieces of a matrix of rows of n bytes (rowBytes), [first row, rows] each: whole rows, no more bytes than a buffer the device
// binds (m.limit, or plan.force.pieceBytes in the tests), each piece's first row where its part of the output may be
// bound (a multiple of minStorageBufferOffsetAlignment over the 4 bytes of a float32). One piece where the matrix
// fits, as every matrix of the models of the list does at WebGPU's least limit of 128 MiB (the largest, Qwen2.5 7B's
// w1, is 68 MB): llama.cpp's WebGPU keeps each tensor in one buffer within maxStorageBufferBindingSize and refuses a
// larger one (ggml-webgpu.cpp, ggml_backend_webgpu_buffer_type_get_max_size, commit 2145525a, MIT; no line copied),
// where this cuts it by rows, as T94's design had it for a classifier past a buffer
/** Pure row-sharding planner for matrices exceeding maxStorageBufferBindingSize / maxBufferSize (T155, T1067). */
export function planBufferShards(params: {
  rows: number;
  rowBytes: number;
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  minStorageBufferOffsetAlignment?: number;
  pieceBytes?: number;
}): [number, number][] {
  const { rows, rowBytes: n, maxStorageBufferBindingSize, maxBufferSize, minStorageBufferOffsetAlignment = 256, pieceBytes } = params;
  if (!Number.isInteger(rows) || rows < 1) throw new Error(`piecesOf: invalid rows (${rows})`);
  if (!Number.isFinite(n) || n <= 0) throw new Error(`piecesOf: invalid row bytes (${n})`);
  const limit = Math.min(maxStorageBufferBindingSize, maxBufferSize);
  const bytes = Math.min(limit, pieceBytes ?? Infinity);
  const align = minStorageBufferOffsetAlignment / 4;
  if (!Number.isFinite(align) || align < 1 || !Number.isInteger(align)) {
    throw new Error(`piecesOf: invalid minStorageBufferOffsetAlignment (${minStorageBufferOffsetAlignment})`);
  }
  if (!Number.isFinite(bytes) || bytes < 1) throw new Error(`piecesOf: invalid buffer byte limit (${bytes})`);
  if (rows * n <= bytes) return [[0, rows]];
  const step = Math.floor(bytes / n / align) * align;
  if (!step) throw new Error(`${align} rows of ${n} weights are more than a buffer of this GPU (${bytes} bytes)`);
  return Array.from({ length: Math.ceil(rows / step) }, (_, i): [number, number] => [i * step, Math.min(step, rows - i * step)]);
}

function piecesOf(m: Open, rows: number, n: number, most = m.plan.force.pieceBytes): [number, number][] {
  return planBufferShards({
    rows,
    rowBytes: n,
    maxStorageBufferBindingSize: m.limit,
    maxBufferSize: m.limit,
    minStorageBufferOffsetAlignment: m.device.limits.minStorageBufferOffsetAlignment,
    pieceBytes: most,
  });
}

// T152: the tables a token needs besides the layers (plan.tokens; T210, a model on the GPU alone as it opens:
// plan.tables): the classifier, and the embedding where it is another table (else the classifier is the embedding
// too), each made by make(spec) where it is given, else the specs themselves
function tablesOf(plan: Tabled): { classifier: Table; embedding: Table };
function tablesOf<Made>(plan: Tabled, make: (spec: Table) => Made): { classifier: Made; embedding: Made };
function tablesOf(plan: Tabled, make: (spec: Table) => unknown = (spec) => spec) {
  const source = plan.tables ?? plan.tokens;
  if (!source) throw new Error("missing table specs");
  const { classifier, embedding } = source, made = make(classifier);
  return { classifier: made, embedding: embedding ? make(embedding) : made };
}
// T209: a table ({ rows, n }) in pieces of rows where it is past what the device binds (piecesOf), a buffer of values
// and one of scales each, [{ first, rows, values, scales }]; fill(piece, valueBytes, scaleBytes) puts its bytes there
function tablePieces(m: Open, spec: Table, fill: (piece: TablePiece, valueBytes: number, scaleBytes: number) => void, usage = STORAGE | COPY_DST): TablePiece[] {
  return piecesOf(m, spec.rows, rowBytes(spec), m.plan.force.tablePieceBytes ?? m.plan.force.pieceBytes).map(([first, count]) => {
    const valueBytes = count * rowBytes(spec), scaleBytes = count * scalesOf(spec) * 4;
    const piece = { first, rows: count, values: buffer(m, valueBytes, usage), scales: scaleBytes ? buffer(m, scaleBytes, usage) : PACKINGS[spec.packing].grid ? gridsOf(m) : null };
    fill(piece, valueBytes, scaleBytes);
    return piece;
  });
}
// T210: the tables of a model on the GPU alone, made as it opens (plan.tables: where each starts in the checkpoint),
// their stretches routes that take() writes the bytes to as they come; COPY_SRC for the check's rows (checkTokens).
// The bytes on the GPU
function tablesOn(m: Open, tables: Tables) {
  const { routes } = m.weights;
  if (!routes) throw new Error("missing weight routes");
  let bytes = 0;
  m.weights.tables = tablesOf({ tables, tokens: null }, (spec) => tablePieces(m, spec, ({ first, rows, values, scales }, valueBytes, scaleBytes) => {
    const [valuesAt, scalesAt] = spec.at;
    const slice = planPackingUploadSlice(spec.packing, spec.n, first, rows, valuesAt, scalesAt);
    routesOf(routes, spec.packing, values, scales, slice);
    bytes += valueBytes + scaleBytes;
  }, STORAGE | COPY_DST | COPY_SRC));
  // (the last of the routes are made: in the checkpoint's order, for routed() to find a stretch's)
  routes.sort((a, b) => a[0] - b[0]);
  return bytes;
}
// T156: the bytes at offset of the checkpoint (bytes: a Uint8Array of their own) onto the buffers whose routes they
// fall in. writeBuffer takes whole words: the bytes of a word a stretch begins or ends in the middle of wait for the
// rest of it (partial), which another stretch brings
function tokensLayout(m: Open): Together | null {
  const align = m.device.limits.minStorageBufferOffsetAlignment;
  const why = (reason: string) => {
    m.weights.unjoined = reason;
    return null;
  };
  if (!Number.isInteger(align) || align < 4) return why("invalid minStorageBufferOffsetAlignment");
  // (T226: GPT-2's and GPT-NeoX's FFN has no gate: w1 is a matrix of its own, as wo and w2 are)
  const gated = Boolean(m.weights.matrices.w3);
  // (T642.15: the matrices a token's layer reads whole, each one piece: every matrix of the plan but q, k and v, and gate
  // and up where there is a gate, which are joined or apart below and checked there. So a kind's matrix (gpu/kinds.ts's
  // matrices(): T545.2 an LFM2's in and out of its convolution layers, T271.3 a Qwen3.5's of its linear-attention layers
  // and the gate of its output), the FFN's down and its up where it has no gate are, and a matrix a kind's roles left
  // out of too: a step reads pieces[0] of it, T642.2's review)
  // (T334.2: and a Gemma 4's of its wide heads and its wider FFN, joined as the others: WIDER)
  const joinable = new Set<TensorName>(["wq", "wk", "wv", ...(gated ? ["w1", "w3"] as const : []), ...Object.values(WIDER).flat()]);
  const whole = named(m.weights.matrices).map(([name]) => name).filter((name) => !joinable.has(name));
  const matrices = m.weights.matrices;
  for (const name of whole) if ((matrices[name]?.pieces.length ?? 0) > 1) return why(`${name} is past a buffer of this GPU`);
  const homes: Together["homes"] = {}, sizes: Together["sizes"] = {};
  // T547.2.4: matrices are one of a packing alone (a matrix's shader reads one): q, k and v one where they are; q and
  // k where v is of another (a 4-bit Q4_K_M's q and k of Q4_K blocks, its v int8: a token's layer writes v apart into
  // the buffer q and k are written to, attention.ts); gate and up one where they are, as a token's SwiGLU reads them.
  // T547.3.2: and none where two of them are of two packings, or of layers of their own packings (Saluki's, whose q and
  // k, gate and up are mostly of two types): each written apart, q, k and v into the buffer of the three, gate and up
  // into theirs (tokens.ts)
  const one = (a: TensorName, b: TensorName) => Boolean(matrices[a] && matrices[b] && matrices[a].packing !== "layers" && matrices[a].packing === matrices[b].packing);
  const qk = Boolean(matrices.wq) && one("wq", "wk"), kv: { qkv?: TensorName[]; qk?: TensorName[] } = qk && one("wq", "wv") ? { qkv: ["wq", "wk", "wv"] } : qk ? { qk: ["wq", "wk"] } : {};
  const up = gated && !one("w1", "w3");
  // (a matrix apart: one piece, as a matrix a token reads; and written where the device binds, k after q's rows and v
  // after q's and k's)
  const aparts = [...(matrices.wq && !qk ? ["wq", "wk"] as const : []), ...(matrices.wq && !("qkv" in kv) ? ["wv"] as const : []), ...(up ? ["w1", "w3"] as const : [])];
  for (const name of aparts) if ((matrices[name]?.pieces.length ?? 0) > 1) return why(`${name} is past a buffer of this GPU`);
  const vAt = !matrices.wq || "qkv" in kv ? 0 : (matrices.wq.rows + (matrices.wk?.rows ?? 0)) * 4, kAt = !matrices.wq || qk ? 0 : matrices.wq.rows * 4;
  if (kAt % align) return why("k would not start where this GPU binds a buffer, after q");
  if (vAt % align) return why("v would not start where this GPU binds a buffer, after q and k");
  // (T334.2: a Gemma 4's stacks of its wide heads and of its wider FFN, each joined as the narrow ones are, in buffers of
  // their own: as q, k and v one, and gate and up one, or none of them)
  const wider = Object.fromEntries(Object.entries(WIDER).filter(([, names]) => matrices[names[0]]));
  if (Object.keys(wider).length && !("qkv" in kv && gated && !up && Object.values(wider).flat().every((name) => matrices[name] && one(name, "wq")))) {
    return why("a layer of wider heads or a wider FFN is not of one packing with the others");
  }
  for (const [joined, names] of Object.entries({ ...kv, ...(gated && !up ? { gateUp: ["w1", "w3"] satisfies TensorName[] } : {}), ...wider })) {
    let values = 0, scales = 0;
    for (const name of names) {
      const matrix = matrices[name];
      if (!matrix) continue;
      if (matrix.pieces.length > 1) return why(`${name} is past a buffer of this GPU`);
      if (values % align || scales % align) {
        return why(`${name} would not start where this GPU binds a buffer`);
      }
      homes[name] = { joined, at: [values, scales] };
      // (every layer's packing the same: none of them is a stack of layers of their own, above)
      const held = { n: matrix.n, packing: packingAt(matrix, 0) };
      values += matrix.rows * rowBytes(held);
      scales += matrix.rows * scalesOf(held) * 4;
    }
    if (values > m.limit) return why(`${names.join(" and ")} together are past a buffer of this GPU`);
    sizes[joined] = [values, scales];
  }
  return { homes, sizes, vAt, kAt, up };
}
// T334.2: a Gemma 4's matrices of its wide heads and of its wider FFN, joined for a token as the narrow ones are (qkv,
// gateUp), each in a buffer of its own a layer that has them
const WIDER = { qkvWide: ["wq_wide", "wk_wide", "wv_wide"], gateUpDouble: ["w1_double", "w3_double"] } satisfies Record<string, TensorName[]>;
// T152: the tables onto the GPU (int6 widened as a layer's matrices are), the final norm's weights, and RoPE's table
// of every position, a row a position: the cos of its headSize / 2 angles, then their sin (shaders/fused.ts's fusedMatVec
// reads it so, T151; from the CPU's two tables, Llama 3's scaling in them)
// T209: a table in pieces of rows where it is past what the device binds (piecesOf: Llama 3.2 3B's classifier is
// 394 MB, the owner's Android binds 256 MiB; T152's review (e)), [{ first, rows, values, scales }] each. The
// classifier is then a dispatch a piece into its range of the logits, and EMBED one a piece (tokenPass)
// T210: a model on the GPU alone makes them as it opens, their bytes routes of the checkpoint as the layers' are
// (tablesOn), and only the final norm and RoPE's table come from the shared memory here
async function uploadTokens(m: Model, widen: Widen | null) {
  const { plan } = m, planned = plan.tokens;
  if (!planned) throw new Error("missing tokens plan");
  let bytes = 0;
  m.weights.tables ??= tablesOf(plan, (spec) => tablePieces(m, spec, (piece, valueBytes, scaleBytes) => {
    const { first, values, scales } = piece, { n, packing, at: [valuesAt, scalesAt] } = spec;
    const slice = planPackingUploadSlice(packing, n, first, piece.rows, valuesAt, scalesAt);
    putUp(m, widen, packing, values, scales, slice);
    bytes += valueBytes + scaleBytes;
  }));
  // (T226: the final LayerNorm's bias, and GPT-2's learned positions, a row a position as the CPU widened them: a
  // step adds its position's row to the embedding's, as the CPU's embed() does)
  const vector = (address: number, floats: number) => {
    const made = buffer(m, floats * 4, STORAGE | COPY_DST);
    copyIn(m, made, address, floats * 4);
    bytes += floats * 4;
    return made;
  };
  m.weights.finalNorm = vector(planned.final, plan.dim);
  m.weights.finalBias = planned.finalBias ? vector(planned.finalBias, plan.dim) : null;
  m.weights.positions = planned.positions ? vector(planned.positions, plan.seqLen * plan.dim) : null;
  // (T261.4.2: and a Gemma 3's local layers' table, from its own two; T334.2: each a row of its layers' heads, a Gemma
  // 4's wide ones' and its narrow ones', as the CPU's tables are: device.ts's angleHeadsOf)
  const [heads, headsLocal] = angleHeadsOf(plan);
  const table = (cos: number, sin: number, head: number) => {
    const half = head / 2, rows = Math.max(1, Math.floor(CHUNK / (head * 4))), chunk = new Float32Array(rows * head);
    const made = buffer(m, plan.seqLen * head * 4, STORAGE | COPY_DST);
    // (GPT-2 turns nothing and has no tables: the buffer stays, bound and never read)
    for (let p = 0; plan.turned && p < plan.seqLen; p += rows) {
      const count = Math.min(rows, plan.seqLen - p);
      for (let r = 0; r < count; r++) {
        chunk.set(new Float32Array(m.memory.buffer, cos + (p + r) * half * 4, half), r * head);
        chunk.set(new Float32Array(m.memory.buffer, sin + (p + r) * half * 4, half), r * head + half);
      }
      m.device.queue.writeBuffer(made, p * head * 4, chunk, 0, count * head);
    }
    bytes += plan.seqLen * head * 4;
    return made;
  };
  m.weights.angleTable = table(plan.cos, plan.sin, heads);
  m.weights.localAngleTable = plan.localCos ? table(plan.localCos, plan.localSin, headsLocal) : null;
  await within(m.device.queue.onSubmittedWorkDone(), "the classifier's weights");
  return bytes;
}

// T155: shaders/steps.ts's WIDEN_SIX compiled and checked against JavaScript (sixValues), and into(values, address, groups):
// groups of int6 at address in the shared memory widened into values (a buffer of int8, or T152 a range of one) on
// the GPU. The packed bytes go
// through one buffer of their own, written again for every piece (the queue runs a write after the submissions before
// it); done() lets it go.
async function widener(m: Model, tables: Table[] = []): Promise<Widen> {
  const { device } = m;
  const pipeline = await within(validated(m, () => pipelineOf(m, ENGINE.WIDEN_SIX)), "compiling the widening of int6");
  const owned: GPUBuffer[] = [];
  // (T152: and the classifier's and the embedding's, one piece each)
  // (T547.3.1: each packing of a matrix whose layers have their own)
  const largest = Math.max(CHECK_GROUPS * 24, ...named(m.plan.matrices).flatMap(([name, matrix]) => packingsOf(matrix).filter((packing) => PACKINGS[packing].up === "widen")
    .flatMap((packing) => (m.weights.matrices[name]?.pieces ?? []).map((piece) => PACKINGS[packing].stored(piece.rows * matrix.n)))),
  ...tables.filter((table) => PACKINGS[table.packing].up === "widen").map(({ rows, n, packing }) => PACKINGS[packing].stored(rows * n)));
  const packed = buffer(m, largest, STORAGE | COPY_DST, owned);
  const run = (values: Bound, groups: number, most = device.limits.maxComputeWorkgroupsPerDimension) => {
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    dispatch(pass, pipeline, bind(m, pipeline, [packed, values, uniform(m, new Uint32Array([groups, 0, 0, 0]), owned)]),
      ...sixDispatch(groups, most));
    pass.end();
    device.queue.submit([encoder.finish()]);
  };
  const done = () => {
    for (const b of owned.splice(0)) {
      try { b.destroy(); } catch (err) { console.warn(`weights widener destroy failed: ${String(err)}`); }
    }
  };
  try {
    const wrong = await within(checkWiden(m, packed, run), "checking the widening of int6");
    if (wrong) throw new Error(`the widening of int6 is wrong on this GPU: ${wrong}`);
  } catch (error) {
    done();
    throw error;
  }
  return {
    into(values, address, groups) {
      copyIn(m, packed, address, groups * 24);
      run(values, groups);
    },
    done,
  };
}
// The check: CHECK_GROUPS groups of random bytes (any 24 bytes are a group), dispatched over rows of 7 workgroups (a
// second dimension, and threads past the last group), into a buffer with 64 groups more of a known byte after them
// (which no thread may write), against JavaScript's to the bit. The reason it is wrong, or null
const CHECK_GROUPS = 1000;
async function checkWiden(m: Model, packed: GPUBuffer, run: (values: Bound, groups: number, most?: number) => void) {
  const bytes = new Uint8Array(CHECK_GROUPS * 24).map(() => (Math.random() * 256) | 0), after = 64 * 32, owned: GPUBuffer[] = [];
  try {
    const values = buffer(m, CHECK_GROUPS * 32 + after, STORAGE | COPY_DST | COPY_SRC, owned);
    m.device.queue.writeBuffer(values, 0, new Uint8Array(CHECK_GROUPS * 32 + after).fill(0x5a));
    m.device.queue.writeBuffer(packed, 0, bytes);
    run(values, CHECK_GROUPS, 7);
    const got = new Int8Array(await readBack(m, values, CHECK_GROUPS * 32 + after)), want = sixValues(bytes);
    const at = want.findIndex((v, i) => got[i] !== v);
    if (at >= 0) return `value ${at % 32} of group ${(at / 32) | 0} is ${got[at]}, JavaScript's ${want[at]}`;
    const past = got.subarray(want.length).findIndex((v) => v !== 0x5a);
    return past >= 0 ? `byte ${past} past the last group was written` : null;
  } finally {
    for (const b of owned.splice(0)) {
      try { b.destroy(); } catch (err) { console.warn(`weights checkWiden destroy failed: ${String(err)}`); }
    }
  }
}

export { PACKING_UPLOAD_TABLE, planPackingUploadSlice, upload, uploadLayers, uploadRest, piecesOf, tokensLayout, tablesOf, tablesOn, routed, unwritten };
export type { Weights, MatrixOn, TablePiece };
