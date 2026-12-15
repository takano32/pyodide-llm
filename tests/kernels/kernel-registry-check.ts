// node tests/kernels/kernel-registry-check.ts
// T375.4: the two tables of src/runtime/jobs.ts by themselves, with stand-ins for the kernels (they write down what
// they are called with and compute nothing): no wasm, no model, no thread. About a second.
//
//   WORK    the kinds of jobs. Each kind's one call, its tile and its blocks against a second copy of what the kind is
//           (KINDS below: which module, which kernel, which of a job's arguments in which place; the blocks as
//           blockRows() cut them before the table); a kind of the relaxed module on a thread without one; that every
//           kernel a line calls is one of ADDRESSES, and takes its addresses as BigInt on a 64-bit memory; that warmUp()
//           calls every kernel of every line, on the scratch and nowhere else.
//   PACKED  how a matrix's weights are packed. Each packing's bytes of a row and every weight as the int8 it is against
//           Python's registry of the dtypes (engine/dtypes.py: what it packs, read back here); the kinds of its jobs;
//           its corrections' kernel; what makes the activations ready, with relaxed SIMD and without; and that its
//           names are the quantized kinds Python's plan says (contracts/plan.ts's Stored).
//
// And the engine on them (createForward() with kernels that write down their calls, Python's plans of a small model
// in each packing): what it asks is what the model's packing says.
//
// What it does not see: what the kernels compute (smoke, forward-check, kernels-in-browser).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { runtimeUrl, python } from "../tree.ts";
import { contract } from "../contracts/contracts.ts";
import { J, WORK as _WORK, KIND as _KIND, PACKED as _PACKED, ADDRESSES as _ADDRESSES, RELAXED_ADDRESSES as _RELAXED_ADDRESSES, SCRATCH, CONTROL_BYTES, BLOCK_TYPES as _BLOCK_TYPES, BLOCK_TABLES, SPREAD_THREADS, spreadBytes, packingOf, weightBytes, runner, warmUp, addressed, gpuWeightBytes, aloneTakes, cpuReadBytes, keyKindOf, standIn, both, B, KINDS, more } from "./kernel-registry-shared.ts";
const WORK = _WORK as Record<string, any>, KIND = _KIND as Record<string, number>, PACKED = _PACKED as Record<string, any>, ADDRESSES = _ADDRESSES as Record<string, number[]>, RELAXED_ADDRESSES = _RELAXED_ADDRESSES as Record<string, number[]>, BLOCK_TYPES = _BLOCK_TYPES as Record<string, [number, number]>;
import { runMore } from "./kernel-registry-more.ts";

const jobOf = (kind: string, said: { n?: number; count?: number } = {}) => [KIND[kind], 1, 2, 3, 4, 5, more(kind).a6 ?? 6, said.n ?? 7, 8, 9, said.count ?? 1, 100, 200, 300];

assert.deepEqual(Object.keys(WORK), KINDS.map(([name]) => name), "the kinds of jobs, in the order of their numbers");
assert.deepEqual(Object.entries(KIND), Object.keys(WORK).map((name, number) => [name, number]), "a kind's number is its place in WORK");
assert.equal(new Set(Object.values(KIND)).size, KINDS.length);
for (const [name, from, , { tile, rowBytes, tileRows = 1 }] of KINDS) {
  assert.equal(WORK[name].from, from, `${name}: whose kernels`);
  assert.equal(J.TILE_ROWS[KIND[name]], tileRows, `${name}: the rows its tile takes at once`);
  assert.equal(Boolean(WORK[name].tile), Boolean(tile), `${name}: whether it has a tile`);
  assert.equal(Boolean(WORK[name].rowBytes), Boolean(rowBytes), `${name}: whether its rows are a matrix's`);
}
{
  // one token: one call, of the kind's own kernel in its own module
  for (const [name, from, args, { kernel = name }] of KINDS) {
    const { said, k, r } = both();
    runner(k, r)(jobOf(name), 20, 30);
    assert.deepEqual(said, [[from, kernel, args]], `${name}: a token's rows`);
    // (and from the control area's table: a job is read there as float64)
    const view = both();
    runner(view.k, view.r)(Float64Array.from(jobOf(name)), 20, 30);
    assert.deepEqual(view.said, [[from, kernel, args]], `${name}: a token's rows, the job read off a table of float64`);
  }
  console.log(`ok: the ${KINDS.length} kinds of jobs: one token's rows are one call, of the kind's kernel in the kind's module, with the job's arguments in their places`);
}
{
  // count tokens: a tile where the kind has one; else blocks of the rows, every token in turn, each call one token's
  let tiles = 0, blocks = 0;
  for (const [name, from, args, { tile, rowBytes }] of KINDS) {
    if (!rowBytes) continue;
    for (const n of [64, 768, 4096, 20000, 80000]) {
      const { said, k, r } = both();
      runner(k, r)(jobOf(name, { n, count: 4 }), 20, 30 + 100);
      if (tile) {
        const [kernel, tiled] = tile;
        assert.deepEqual(said, [[from, kernel, tiled.map((a: number) => (a === 7 ? n : a === 30 ? 130 : a))]], `${name}: four tokens are one tile`);
        tiles += 1;
        continue;
      }
      const step = Math.max(1, Math.floor(16384 / rowBytes(n))), expected: any[] = [];
      for (let row = 20; row < 130; row += step) {
        for (let t = 0; t < 4; t++) {
          // out, a and b are a stride on for every token (b is no argument of matmul_f32's)
          const moved = args.map((a: number, i: number) => (a === 7 ? n : a === 20 ? row : a === 30 ? Math.min(row + step, 130) : i === 0 ? 1 + t * 100 : i === 1 ? 2 + t * 200 : i === 2 && a === 3 ? 3 + t * 300 : a));
          expected.push([from, more(name).kernel ?? name, moved]);
        }
      }
      assert.deepEqual(said, expected, `${name}, ${n} wide: four tokens go in blocks of ${step} rows, a token after another`);
      blocks += 1;
    }
  }
  console.log(`ok: count tokens: a tile's one call (${tiles} cases), or blocks of 16 KB of rows with every token in turn (${blocks} cases, the blocks as they were before the table)`);
}
{
  // T363.5: the signed tile spreads a row into bytes of the calling thread's own: each thread's are after the one's
  // before it, as many as a row n wide takes, and a thread past the room there is takes the other tile
  for (const [thread, n] of [[0, 256], [1, 256], [3, 5120], [SPREAD_THREADS - 1, 17408]]) {
    const { said, k, r } = both();
    runner(k, r, thread)(jobOf("matmul_sbw", { n, count: 4 }), 20, 30);
    assert.deepEqual(said, [["relaxed", "mul_mat_sb_wide", [1, 2, 3, 4, 5, n, 20, 30, 4, 100, 200, B, 8 + thread * spreadBytes(n)]]], `thread ${thread}, a row ${n} wide`);
  }
  const { said, k, r } = both();
  runner(k, r, SPREAD_THREADS)(jobOf("matmul_sbw", { n: 512, count: 4 }), 20, 30);
  assert.deepEqual(said, [["relaxed", "mul_mat_sb", [1, 2, 3, 4, 5, 512, 20, 30, 4, 100, 200, B]]], "a thread past the scratch");
  assert.deepEqual([256, 5120, 17408].map(spreadBytes), [384, 6528, 22080], "the bytes a row is spread into: n + n / 4 + n / 64, to a line of the cache");
  assert.ok(spreadBytes(17408) >= 17408 + 17408 / 4 + 17408 / 64);
  // and the bytes of a block by the type's number, for the rows that go in blocks
  for (const [name, [type, bytes]] of Object.entries(BLOCK_TYPES)) {
    assert.equal(WORK.matmul_sb.rowBytes(768, type), 3 * bytes, `${name}: a row of three blocks`);
    assert.equal(WORK.matmul_sbr.rowBytes(768, type), 3 * bytes);
  }
  console.log(`ok: the signed tile's scratch is the calling thread's own (${SPREAD_THREADS} threads have room), and a block's bytes are its type's`);
}
{
  // a thread without the relaxed module: the plain kinds run, a relaxed one says which kind it is
  const said: any[] = [], k = standIn("plain", said), runRows = runner(k, null);
  for (const [name, from, args, { kernel = name }] of KINDS) {
    if (from === "plain") {
      said.length = 0;
      runRows(jobOf(name), 20, 30);
      assert.deepEqual(said, [["plain", kernel, args]]);
    } else {
      for (const count of [1, 4]) {
        assert.throws(() => runRows(jobOf(name, { count }), 20, 30), new RegExp(`^Error: A job of the kind ${name} takes the relaxed kernels, and this thread has none\\.$`), `${name}, ${count}`);
      }
    }
  }
  assert.throws(() => runRows([KINDS.length, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 0, 0, 0], 0, 1), TypeError, "a number that is no kind's");
  console.log("ok: without the relaxed module the plain kinds run, and a kind of the relaxed module is refused by its name");
}
{
  // a 64-bit memory: the addresses of every kernel a kind calls are BigInt, the rest Numbers
  const said: any[] = [], record = (module: string) => Object.fromEntries(Object.keys(ADDRESSES).map((name) => [name, (...args: any[]) => { said.push([module, name, args]); }]));
  const runRows = runner(addressed(record("plain"), true, false), addressed(record("relaxed"), true, true));
  for (const [name, , , { tile }] of KINDS) {
    for (const count of tile ? [1, 4] : [1]) {
      said.length = 0;
      runRows(jobOf(name, { count }), 20, 30);
      const [[module, kernel, args]] = said;
      const at = (module === "relaxed" && RELAXED_ADDRESSES[kernel]) || ADDRESSES[kernel];
      args.forEach((a: unknown, i: number) => assert.equal(typeof a, at.includes(i) ? "bigint" : "number", `${kernel}: argument ${i}`));
    }
  }
  console.log("ok: on a 64-bit memory every kind's kernel takes its addresses, and nothing else, as BigInt");
}
{
  // the warm-up: every kernel of every line, 4000 times each, on the scratch's addresses and nowhere else
  const kernelsOf = (from: string) => KINDS.filter(([, module, , { cold }]) => module === from && !cold).flatMap(([name, , , { kernel = name, tile }]) => [kernel, ...(tile ? [tile[0]] : [])]).sort();
  for (const relaxed of [true, false]) {
    const { said, k, r } = both();
    warmUp(k, relaxed ? r : null);
    const counted: Record<string, number> = {};
    for (const [module, name, args] of said) {
      counted[`${module} ${name}`] = (counted[`${module} ${name}`] ?? 0) + 1;
      const at = (module === "relaxed" && RELAXED_ADDRESSES[name]) || ADDRESSES[name];
      for (const i of at) assert.ok(args[i] >= SCRATCH && args[i] + 64 <= CONTROL_BYTES, `${name}: argument ${i} is in the scratch`);
    }
    const expected = Object.fromEntries([...kernelsOf("plain").map((name) => `plain ${name}`), ...(relaxed ? kernelsOf("relaxed").map((name) => `relaxed ${name}`) : [])].map((name) => [name, 4000]));
    assert.deepEqual(Object.fromEntries(Object.entries(counted).sort()), Object.fromEntries(Object.entries(expected).sort()), `the warm-up${relaxed ? "" : " without the relaxed module"}`);
  }
  console.log("ok: the warm-up calls every kernel of every kind 4000 times (the relaxed ones where the thread has them), with its addresses in the scratch; not those of llama.cpp's blocks");
}

// ---- PACKED
{
  // Python's registry: the quantized dtypes by the name a plan's tensor has, the bytes of a row of each, and a matrix
  // packed by each with its weights as int8
  const { packed: said, blocks, codebooks, places } = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c", `
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from engine.dtypes import BLOCK, BLOCKS, CODEBOOKS, DTYPES, QUANTIZED
from convert.readers import SOURCES
rng = np.random.default_rng(4)
out = {}
for name in QUANTIZED:
    dtype = DTYPES[name]
    n = 256
    rows = rng.standard_normal((3, n)).astype(np.float32)
    if not dtype.rounds:
        rows = (rng.integers(-1, 2, (3, n)) * 0.5).astype(np.float32)
        rows[:, ::dtype.group(n)] = 0.5
    if dtype.bits == 1:  # (T634: binary, signs alone)
        rows = np.where(rows < 0, -0.5, 0.5).astype(np.float32)
    packed, scales = dtype.pack(rows)
    packed = np.ascontiguousarray(packed).reshape(-1)
    values = dtype.unpack(packed)
    assert len(values) == 3 * n and len(set(values.tolist())) > (1 if dtype.bits == 1 else 2)
    out[dtype.short] = {"group": dtype.group(n), "row": [dtype.stored_bytes(width, dtype.group(width))[0] for width in (128, 256, 1024)], "packed": packed.tolist(), "values": values.tolist(), "scale": dtype.scale}
blocks = {name: {"short": kind.short, "group": kind.group(256), "row": [kind.stored_bytes(width, kind.group(width))[0] for width in (256, 1024)], "scale": kind.scale, "type": SOURCES[name].ggml} for name, kind in BLOCKS.items()}
from convert.grids import codebooks
print(json.dumps({"packed": out, "blocks": blocks, "codebooks": CODEBOOKS, "places": codebooks()[1]}))`, python()], { cwd: fileURLToPath(new URL("../..", import.meta.url)) }).toString()) as { packed: Record<string, any>; blocks: Record<string, any>; codebooks: number; places: Record<string, number> };
  // (T547.3.4: the GPU's IQ texts read the codebooks by the word each grid begins at, superblocks.ts's IQ_WORDS, a second
  // copy of convert/grids.py's places; and their bytes are engine/dtypes.py's CODEBOOKS)
  const { IQ_WORDS, CODEBOOK_BYTES } = await import(runtimeUrl("shaders.js"));
  assert.deepEqual(IQ_WORDS, Object.fromEntries(Object.keys(IQ_WORDS).map((name) => [name, places[name] / 4])), "where each grid begins in the codebooks, a word of 4 bytes (superblocks.ts's IQ_WORDS: convert/grids.py's codebooks() has them)");
  assert.equal(CODEBOOK_BYTES, codebooks, "the bytes of the codebooks (superblocks.ts's CODEBOOK_BYTES: engine/dtypes.py's CODEBOOKS)");
  const tabled = Object.keys(PACKED).filter((name) => PACKED[name].tabled !== undefined);
  const blockKinds = Object.keys(PACKED).filter((name) => PACKED[name].scale === 0);
  assert.deepEqual(Object.keys(PACKED).filter((name) => !blockKinds.includes(name)).sort(), Object.keys(said).sort(), "the packings with scales of their own are the quantized dtypes of Python's registry (engine/dtypes.py), by the names a plan's tensors have");
  // T363.5 / T3007.3: and the others llama.cpp's blocks, the kinds a row alone may have (engine/dtypes.py's BLOCKS):
  // the name a plan's tensor has, a row's bytes, no separate scale after it, and one weight of it is never read alone
  assert.deepEqual(blockKinds.sort(), Object.keys(blocks).sort(), "the unscaled packings are llama.cpp's blocks of Python's registry");
  assert.deepEqual(Object.keys(BLOCK_TYPES).sort(), tabled.sort());
  for (const [name, { short, group, row, scale, type }] of Object.entries(blocks)) {
    const packing = PACKED[name];
    assert.equal(short, name, `${name}: the name a plan's tensor has is the type's`);
    assert.deepEqual([packing.group, packing.scale, [256, 1024].map((n) => packing.rowBytes(n))], [group, scale, row], `${name}: a block's weights, no scale after it, a row's bytes`);
    assert.ok(packing.value === undefined && typeof packing.row === "function", `${name}: a row is read by a kernel, and no weight alone`);
    const called: any[] = [];
    packing.row(standIn("plain", called), 700)(1, 2, 256);
    if (packing.tabled !== undefined) {
      assert.equal(packing.tabled, type, `${name}: its type's number`);
      assert.deepEqual(BLOCK_TYPES[name], [type, row[0]], `${name}: BLOCK_TYPES`);
      assert.deepEqual(called, [["plain", "sb_row", [1, 2, 700, 256, type]]], `${name}: a row's kernel`);
    } else {
      assert.deepEqual(called, [["plain", "mxfp4_row", [1, 2, 256]]], `${name}: a row's kernel`);
    }
  }
  assert.ok(BLOCK_TABLES > codebooks, "the kernels' tables hold the checkpoint's codebooks and more");
  const stored = contract("plan.ts").literalsOf("Stored");
  assert.deepEqual([...stored].filter((name: unknown) => !Object.hasOwn(PACKED, name as PropertyKey)).sort(), ["f16", "f32", "layers", "u8"], "contracts/plan.ts's Stored: the packings, float32 and float16 which are none, the codebooks' bytes, and a stack that is its layers");
  for (const [name, { group, row, packed, values, scale }] of Object.entries(said)) {
    const packing = PACKED[name];
    // (T533: ternary's scales are float16s)
    assert.equal(packing.scale, scale, `${name}: the bytes of a group's scale (engine/dtypes.py's DTYPES is the owner: put jobs.ts's PACKED right)`);
    assert.deepEqual([128, 256, 1024].map((n) => packing.rowBytes(n)), row, `${name}: the bytes of a row`);
    // (T375.5: of a row 256 wide, which every packing has in its whole groups: an int8 row's groups are smaller where it is narrower)
    assert.equal(packing.group, group, `${name}: the weights a scale is of (engine/dtypes.py's DTYPES is the owner: put jobs.ts's PACKED right)`);
    // (the values from some byte on, as a tensor is somewhere in a checkpoint)
    for (const at of [0, 40]) {
      const U = new Uint8Array(at + packed.length);
      U.set(packed, at);
      assert.deepEqual(values.map((_: unknown, i: number) => packing.value(U, at, i)), values, `${name}: every weight as the int8 it is, the values at byte ${at}`);
    }
  }
  console.log(`ok: the ${Object.keys(PACKED).length} packings (${Object.keys(PACKED).join(", ")}) are Python's quantized dtypes: the bytes of a row and every weight of a packed matrix as Python reads them`);
}
{
  // the facts of each packing, a second copy: the kinds of its jobs, its corrections' kernel, the bytes of a group of
  // activations in xs, and what makes the activations ready (relaxed, plain). T314: unrounded, the kind of its job of
  // the activations as they are (the first position's), where it has one
  type Fact = { relaxed: string; plain: string; unrounded?: string; pairs?: string; signed?: string; sums: string | null; xs: number; ready: Array<Array<[string, number[]]>> };
  const FACTS: Record<string, Fact> = {
    int8: { relaxed: "matmul_q8r", plain: "matmul_q8", unrounded: "matmul_q8f", sums: "int8_sums", xs: 4, ready: [[["quantize_x", [1, 2, 3, 96, 64]]], [["quantize_x", [1, 2, 3, 96, 0]]]] },
    int6: { relaxed: "matmul_q6r", plain: "matmul_q6", sums: "six_sums", xs: 4, ready: [[["quantize_x", [1, 2, 3, 96, 64]]], [["quantize_x", [1, 2, 3, 96, 0]]]] },
    ternary: { relaxed: "matmul_t2r", plain: "matmul_t2", pairs: "matmul_t2x", sums: null, xs: 8,
      ready: [[["quantize_x", [1, 2, 3, 96, 0]], ["interleave", [1, 2, 96]]], [["quantize_x", [1, 2, 3, 96, 0]], ["interleave", [1, 2, 96]]]] },
    binary: { relaxed: "matmul_b1r", plain: "matmul_b1", sums: null, xs: 8,
      ready: [[["quantize_x", [1, 2, 3, 96, 0]], ["interleave", [1, 2, 96]]], [["quantize_x", [1, 2, 3, 96, 0]], ["interleave", [1, 2, 96]]]] },
  };
  // T363.5: llama.cpp's blocks, all alike: signed 8-bit activations and their sums either way, 16 bytes a group of 32
  const summed: Array<[string, number[]]> = [["quantize_x", [1, 2, 3, 96, 0]], ["sums_x", [2, 1, 96]]];
  for (const name of Object.keys(BLOCK_TYPES)) FACTS[name] = { relaxed: "matmul_sbr", plain: "matmul_sb", signed: "matmul_sbw", sums: null, xs: 16, ready: [summed, summed] };
  FACTS.MXFP4 = { relaxed: "matmul_mxfp4_interleaved_r", plain: "matmul_mxfp4_interleaved", sums: null, xs: 0, ready: [[], []] };
  assert.deepEqual(Object.keys(PACKED), Object.keys(FACTS));
  for (const [name, fact] of Object.entries(FACTS)) {
    const packing = PACKED[name];
    assert.deepEqual([packing.jobs.relaxed, packing.jobs.plain, packing.jobs.signed, packing.jobs.unrounded, packing.jobs.pairs], [KIND[fact.relaxed], KIND[fact.plain], fact.signed ? KIND[fact.signed] : undefined, fact.unrounded ? KIND[fact.unrounded] : undefined, fact.pairs ? KIND[fact.pairs] : undefined], `${name}: the kinds of its jobs`);
    // (T686: a job of the sums in int16 is the relaxed module's, a matrix's of the packing's rows, with a tile as its relaxed job has)
    if (fact.pairs) assert.deepEqual([WORK[fact.pairs].from, WORK[fact.pairs].rowBytes(256), Boolean(WORK[fact.pairs].tile)], ["relaxed", packing.rowBytes(256), Boolean(WORK[fact.relaxed].tile)], `${name}: its job of the sums in int16`);
    // (T314: a job of the activations as they are is the plain module's, a matrix's, and its rows are the packing's)
    if (fact.unrounded) assert.deepEqual([WORK[fact.unrounded].from, WORK[fact.unrounded].rowBytes(256), Boolean(WORK[fact.unrounded].tile)], ["plain", packing.rowBytes(256), false], `${name}: its job of the activations as they are`);
    assert.deepEqual([WORK[fact.relaxed].from, WORK[fact.plain].from], ["relaxed", "plain"], `${name}: its relaxed job is the relaxed module's, the other the plain one's`);
    assert.ok(WORK[fact.relaxed].rowBytes && WORK[fact.plain].rowBytes, `${name}: its jobs are a matrix's`);
    assert.equal(packing.sums, fact.sums, `${name}: the kernel of its corrections`);
    assert.ok(packing.sums === null || Object.hasOwn(ADDRESSES, packing.sums));
    assert.equal(packing.xs, fact.xs, `${name}: the bytes of a group of activations in xs`);
    [true, false].forEach((relaxed, i) => {
      const said: any[] = [], ready = packing.ready(standIn("plain", said), relaxed);
      assert.deepEqual<any[]>(said, [], `${name}: choosing calls nothing`);
      ready(1, 2, 3, 96);
      assert.deepEqual(said.map(([, kernel, args]) => [kernel, args]), fact.ready[i], `${name}: the activations made ready${relaxed ? ", relaxed" : ""}`);
    });
  }
  // (the blocks of a packing's job count a row's bytes as the packing does: T620, int6's too, which were counted as int8's)
  for (const [name, packing] of Object.entries(PACKED)) {
    for (const kind of [packing.jobs.relaxed, packing.jobs.plain].map((number) => Object.keys(KIND)[number])) {
      assert.equal(WORK[kind].rowBytes(256, packing.tabled), packing.rowBytes(256), `${name}: a row in a block (${kind})`);
    }
  }
  // T375.5: how the GPU holds each packing, a second copy; and the bytes of a weight, in the checkpoint and on the GPU
  const GPU: Record<string, { as: string; alone: boolean; dot: boolean } | null> = { int8: { as: "int8", alone: true, dot: false }, int6: { as: "int8", alone: false, dot: false }, ternary: { as: "ternary", alone: true, dot: true },
    // (T634.3: binary on the GPU as ternary's codes, spread as they go up: gpu/packings.ts)
    binary: { as: "ternary", alone: true, dot: true } };
  for (const name of Object.keys(BLOCK_TYPES)) GPU[name] = null;  // (T363.5: none of llama.cpp's blocks on the GPU,
  GPU.Q4_K = { as: "Q4_K", alone: false, dot: true };              // but T547.2.3's Q4_K, as it is, by the packed int8 dot)
  GPU.Q2_K = { as: "Q2_K", alone: false, dot: true };              // (T547.3.3: and Q2_K's, the same way)
  for (const name of ["Q3_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS"]) GPU[name] = { as: name, alone: false, dot: true };  // (T547.3.4, T547.3.5, T693.2)
  GPU.MXFP4 = null;  // (T3007.3: dispatched via extensions GPU mxfp4InterleavedPass)
  assert.deepEqual(Object.fromEntries(Object.entries(PACKED).map(([name, { gpu }]) => [name, gpu])), GPU, "how the GPU holds each packing");
  // (T547.1's review: the GPU plan's packing names, contracts/gpu/protocol.ts's GpuPacking, are the packings with a gpu:
  // a packing given one there and not the name, or the name and no gpu, is said here and by no type)
  assert.deepEqual([...contract("gpu/protocol.ts").literalsOf("GpuPacking")].sort(),
    Object.entries(PACKED).filter(([, { gpu }]) => gpu).map(([name]) => name).sort(), "GpuPacking's names are those of the packings the GPU holds");
  // (T547.2.2, T547.2.1's review: and gpu/packings.ts's PACKINGS, how the GPU holds them, says PACKED's facts of the
  // checkpoint as PACKED does: a row's bytes there and a group's scale; its row on the GPU is the packing's gpu.as's
  // row, a float32 scale with every 32 of those bytes)
  const { PACKINGS } = await import(runtimeUrl("gpu/packings.js"));
  for (const [name, held] of Object.entries(PACKINGS as Record<string, any>)) {
    for (const n of [256, 1024, 6656]) {
      const as = PACKED[PACKED[name].gpu.as];
      assert.deepEqual([held.stored(n), held.row(n), held.scales(n)], [PACKED[name].rowBytes(n), as.rowBytes(n), as.scale ? as.rowBytes(n) / 32 : 0], `${name}: a row of ${n} in the checkpoint and on the GPU`);
    }
    assert.deepEqual([held.scale, held.dot], [PACKED[name].scale, PACKED[name].gpu.dot], `${name}: a group's scale in the checkpoint, and the packed int8 dot`);
    // (T634.3's review: the packing on the GPU is PACKED's gpu.as, and a packing is spread on the CPU as it goes up where
    // its bytes there are other than the checkpoint's and the GPU does not widen it: binary's, and no other)
    assert.equal(held.on, PACKED[name].gpu.as ?? name, `${name}: the packing it is on the GPU`);
    // (T642.8: and how its values and its scales go up: int6's widened on the GPU, those whose bytes are otherwise
    // the checkpoint's as they are, a float16 scale widened to a float32)
    assert.equal(held.up, name === "int6" ? "widen" : held.stored(1024) !== held.row(1024) ? "spread" : "copy", `${name}: how its values go up`);
    assert.equal(held.scaleUp, held.scale === 2 ? "halves" : "copy", `${name}: how its scales go up`);
  }
  assert.deepEqual(Object.values(PACKED).map(weightBytes), [1.125, 0.875, 0.265625, 0.140625, ...Object.values(BLOCK_TYPES).map(([, bytes]) => bytes / 256), 17 / 32], "the bytes of a weight: a group's values and its scale, over the group");
  // (the names the packings take the activations by: those of one name read what one ready() made)
  assert.deepEqual(Object.fromEntries(Object.entries(PACKED).map(([name, { takes }]) => [name, takes])),
    { int8: "biased", int6: "biased", ternary: "interleaved", binary: "interleaved", ...Object.fromEntries(Object.keys(BLOCK_TYPES).map((name) => [name, "summed"])), MXFP4: "f32" }, "how each packing's kernels take the activations");
  assert.deepEqual(["IQ2_XXS", "Q4_K"].map(aloneTakes), [false, false], "no model of llama.cpp's blocks on the GPU alone");
  assert.deepEqual(["int8", "int6", "ternary", "binary", "f32", "float32", undefined, "toString"].map(gpuWeightBytes), [1.125, 1.125, 0.28125, 0.28125, 1.125, 1.125, 1.125, 1.125],
    "on the GPU: int6 widened to int8, ternary as it is (T533: its scales widened to float32), binary spread to ternary (T634.3); what the GPU does not take is counted as int8");
  assert.deepEqual(["int8", "int6", "ternary", "binary", "float32", "float16", "toString"].map(aloneTakes), [true, false, true, true, false, false, false], "the dtypes a model on the GPU alone may be of");
  // (T641.9: the device's key a verdict of the GPU alone is kept by, the shaders the GPU's worker multiplies with, a
  // second copy: ternary's codes for ternary and binary (gpu.as), the blocks' for a model of llama.cpp's blocks)
  const DTYPES = ["float32", "float16", "int8", "int6", "ternary", "binary"];
  assert.deepEqual([false, true].map((blocks) => DTYPES.map((dtype) => keyKindOf(dtype, blocks))),
    [["plain", "plain", "plain", "plain", "ternary", "ternary"], ["blocks", "blocks", "blocks", "blocks", "ternary", "ternary"]],
    "the device's key of a model on the GPU alone, by its dtype (and whether it is of llama.cpp's blocks)");
  assert.equal(keyKindOf("toString"), "plain", "a name PACKED has not is no packing of its own");
  assert.deepEqual(["int8", "int6", "ternary", "binary", "float32"].map((dtype) => cpuReadBytes(36e6, dtype)), [36e6, 36e6 * (1.125 / 0.875), 36e6 * (1.125 / 0.265625), 36e6 * (1.125 / 0.140625), 36e6],
    "what a CPU reads of a token, as int8 of the same weights (what /benchmark/'s CPU section measured the reading of)");
  // (the page's own copies, read on the main thread before the runtime is there: src/models/memory.ts)
  const { SIX_OF_EIGHT, TERNARY_OF_EIGHT } = await import("../../src/models/memory.ts");
  assert.deepEqual([SIX_OF_EIGHT, TERNARY_OF_EIGHT], [weightBytes(PACKED.int6) / weightBytes(PACKED.int8), weightBytes(PACKED.ternary) / weightBytes(PACKED.int8)],
    "src/models/memory.ts's sizes of six bits and of ternary against int8 are the packings' (jobs.ts's PACKED is the owner: put memory.js right)");
  assert.deepEqual(["int8", "int6", "ternary", "binary", "f32", "f16", "", undefined, "toString", "constructor"].map((name) => packingOf(name)),
    [PACKED.int8, PACKED.int6, PACKED.ternary, PACKED.binary, null, null, null, null, null, null], "packingOf(): a packing's line by its name, null for anything else");
  console.log("ok: each packing's jobs (relaxed and plain), corrections, activations made ready and bytes in xs; packingOf() knows the packings and nothing else");
}

// ---- the engine reads them: createForward() on Python's plan of a small model in each packing and in float32, its
// kernels the ones that write down their calls. What it asks of them is what the model's packing says, chosen as its
// matrices are made: the corrections' kernel, the kernel of a token's rows and of a block's, and the activations made
// ready for every token of a block (a frame apart) before the matrices of an input are multiplied. T314: and the
// first position's kernel, which takes the input as it is where the packing has one (a block from there that position
// alone first).

await runMore();

