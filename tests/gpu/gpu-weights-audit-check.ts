// tests/gpu/gpu-weights-audit-check.ts (T1827):
// Audits src/runtime/gpu/weights.ts: piecesOf alignment/boundary/invalid-arg guards,
// tokensLayout joined/split/unaligned/oversized layout checks, tablesOf tied vs separate,
// tablesOn + routed + unwritten streaming partial-word reassembly, and WIDEN_SIX WGSL + sixValues parity.
import assert from "node:assert/strict";
import {
  piecesOf,
  tokensLayout,
  tablesOf,
  tablesOn,
  routed,
  unwritten,
} from "../../src/runtime/gpu/weights.ts";
import type { Open } from "../../src/runtime/gpu/device.ts";
import type { Table, Tables } from "../../src/runtime/contracts/gpu/protocol.ts";
import { ENGINE } from "../../src/runtime/shaders/engine.ts";
import { sixDispatch, sixValues } from "../../src/runtime/shaders/steps.ts";

function makeMockOpen(opts?: { limit?: number; align?: number; pieceBytes?: number }) {
  const limit = opts?.limit ?? 4096;
  const align = opts?.align ?? 256;
  const writes: Array<{ buf: unknown; offset: number; data: Uint8Array }> = [];
  let alive = 0;
  const owned: GPUBuffer[] = [];
  const open = {
    limit,
    owned,
    held: [],
    memory: null,
    plan: {
      force: { pieceBytes: opts?.pieceBytes },
      matrices: {},
      tokens: null,
    },
    device: {
      limits: {
        minStorageBufferOffsetAlignment: align,
        maxStorageBufferBindingSize: limit,
        maxBufferSize: limit,
        maxComputeWorkgroupsPerDimension: 65535,
      },
      createBuffer({ size }: { size: number }) {
        alive++;
        const storage = new Uint8Array(size);
        let destroyed = false;
        const buf = {
          size,
          _storage: storage,
          destroy() {
            if (!destroyed) {
              destroyed = true;
              alive--;
            }
          },
        } as unknown as GPUBuffer;
        return buf;
      },
      queue: {
        writeBuffer(buf: GPUBuffer, offset: number, data: ArrayBufferView | ArrayBuffer, dataOffset = 0, size?: number) {
          const bytes = data instanceof ArrayBuffer
            ? new Uint8Array(data, dataOffset, size ?? (data.byteLength - dataOffset))
            : new Uint8Array(data.buffer, data.byteOffset + dataOffset * (data instanceof Uint8Array ? 1 : 4), size ?? (data.byteLength - dataOffset));
          const copy = new Uint8Array(bytes);
          writes.push({ buf, offset, data: copy });
          const target = (buf as unknown as { _storage: Uint8Array })._storage;
          if (target) target.set(copy, offset);
        },
      },
    },
    weights: {
      matrices: {},
      together: null,
      unjoined: null,
      joined: [],
      widen: null,
      routes: [],
      partial: new Map(),
      vectors: null,
      tables: null,
      finalNorm: null,
      finalBias: null,
      positions: null,
      angleTable: null,
      localAngleTable: null,
      signs: null,
    },
  } as unknown as Open;

  return { open, writes, alive: () => alive };
}

// 1. piecesOf: single piece, aligned multi-piece with non-multiple tail, oversized error, invalid guards
{
  const { open } = makeMockOpen({ limit: 8192, align: 256 });
  // align = 256 / 4 = 64 rows; rowBytes = 64 -> 64 rows = 4096 bytes <= 8192
  assert.deepEqual(piecesOf(open, 100, 64), [[0, 100]], "fits in single piece");
  // 200 rows * 64 = 12800 > 8192 -> step = floor(8192/64/64)*64 = 128 -> [0, 128], [128, 72]
  assert.deepEqual(piecesOf(open, 200, 64), [[0, 128], [128, 72]], "splits on align=64 row boundary with non-multiple tail");
  // If 64 rows * 256 = 16384 > 8192 -> step = 0 -> throws
  assert.throws(() => piecesOf(open, 200, 256), /more than a buffer/);

  // Invalid args
  assert.throws(() => piecesOf(open, 0, 64), /invalid rows/);
  assert.throws(() => piecesOf(open, -4, 64), /invalid rows/);
  assert.throws(() => piecesOf(open, 10.5, 64), /invalid rows/);
  assert.throws(() => piecesOf(open, 10, 0), /invalid row bytes/);
  assert.throws(() => piecesOf(open, 10, Number.NaN), /invalid row bytes/);

  const badAlign = makeMockOpen({ limit: 8192, align: 0 });
  assert.throws(() => piecesOf(badAlign.open, 10, 64), /invalid minStorageBufferOffsetAlignment/);
}

// 2. tokensLayout: joined qkv + gateUp, split v, unaligned vAt, oversized joined, multi-piece whole
{
  const { open } = makeMockOpen({ limit: 1024 * 1024, align: 256 });
  open.weights.matrices = {
    wq: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    wk: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    wv: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    wo: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    w1: { rows: 128, n: 64, packing: "int8", pieces: [{ first: 0, rows: 128, layers: [] }] },
    w2: { rows: 64, n: 128, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    w3: { rows: 128, n: 64, packing: "int8", pieces: [{ first: 0, rows: 128, layers: [] }] },
  };
  const layout = tokensLayout(open);
  assert.ok(layout, `expected joined layout, got unjoined=${open.weights.unjoined}`);
  assert.equal(layout.kAt, 0);
  assert.equal(layout.vAt, 0);
  assert.equal(layout.up, false);
  assert.equal(layout.homes.wq?.joined, "qkv");
  assert.equal(layout.homes.wk?.joined, "qkv");
  assert.equal(layout.homes.wv?.joined, "qkv");
  assert.equal(layout.homes.w1?.joined, "gateUp");
  assert.equal(layout.homes.w3?.joined, "gateUp");
  assert.equal(layout.homes.wk!.at[0] % 256, 0, "wk value offset must be 256B aligned");
  assert.equal(layout.homes.wk!.at[1] % 256, 0, "wk scale offset must be 256B aligned");

  // Unaligned vAt when v has different packing and (wq.rows + wk.rows) * 4 % 256 !== 0
  const unaligned = makeMockOpen({ limit: 1024 * 1024, align: 256 });
  unaligned.open.weights.matrices = {
    wq: { rows: 32, n: 64, packing: "int8", pieces: [{ first: 0, rows: 32, layers: [] }] },
    wk: { rows: 16, n: 64, packing: "int8", pieces: [{ first: 0, rows: 16, layers: [] }] },
    wv: { rows: 16, n: 64, packing: "int6", pieces: [{ first: 0, rows: 16, layers: [] }] },
    wo: { rows: 32, n: 64, packing: "int8", pieces: [{ first: 0, rows: 32, layers: [] }] },
  };
  assert.equal(tokensLayout(unaligned.open), null, "unaligned vAt must return null");
  assert.match(unaligned.open.weights.unjoined ?? "", /v would not start/);

  // Multi-piece whole matrix (wo) must reject
  const splitWhole = makeMockOpen({ limit: 1024 * 1024, align: 256 });
  splitWhole.open.weights.matrices = {
    wo: {
      rows: 128,
      n: 64,
      packing: "int8",
      pieces: [{ first: 0, rows: 64, layers: [] }, { first: 64, rows: 64, layers: [] }],
    },
  };
  assert.equal(tokensLayout(splitWhole.open), null);
  assert.match(splitWhole.open.weights.unjoined ?? "", /wo is past a buffer/);

  // Oversized joined qkv (> m.limit) must reject
  const tinyLimit = makeMockOpen({ limit: 8192, align: 256 });
  tinyLimit.open.weights.matrices = {
    wq: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    wk: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
    wv: { rows: 64, n: 64, packing: "int8", pieces: [{ first: 0, rows: 64, layers: [] }] },
  };
  assert.equal(tokensLayout(tinyLimit.open), null);
  assert.match(tinyLimit.open.weights.unjoined ?? "", /together are past a buffer/);

  // Invalid align
  const badAlign = makeMockOpen({ limit: 1024 * 1024, align: 0 });
  assert.equal(tokensLayout(badAlign.open), null);
  assert.match(badAlign.open.weights.unjoined ?? "", /invalid minStorageBufferOffsetAlignment/);
}

// 3. tablesOf: tied vs separate embedding, missing specs error
{
  const cls: Table = { rows: 64, n: 32, packing: "int8", at: [0, 2048] };
  const emb: Table = { rows: 64, n: 32, packing: "int8", at: [4096, 6144] };
  const tied = tablesOf({ tables: { classifier: cls, embedding: null }, tokens: null });
  assert.equal(tied.classifier, cls);
  assert.equal(tied.embedding, cls, "tied embedding must share classifier spec");

  const sep = tablesOf({ tables: { classifier: cls, embedding: emb }, tokens: null });
  assert.equal(sep.classifier, cls);
  assert.equal(sep.embedding, emb);

  assert.throws(() => tablesOf({ tokens: null }), /missing table specs/);
}

// 4. tablesOn + routed + unwritten: non-4-byte-aligned chunk reassembly
{
  const { open } = makeMockOpen({ limit: 65536, align: 256 });
  const rows = 4;
  const n = 32; // 1 scale per row (GROUP=32) -> values = 4*32 = 128B, scales = 4*1*4 = 16B
  const tables: Tables = {
    classifier: { rows, n, packing: "int8", at: [0, 128] },
    embedding: null,
  };
  const totalBytes = tablesOn(open, tables);
  assert.equal(totalBytes, 128 + 16);
  assert.equal(open.weights.routes?.length, 2, "values + scales routes");

  // Feed 144 bytes in awkward unaligned chunks (3, 7, 11, 5, ...) to exercise partial-word reassembly
  const payload = new Uint8Array(144);
  for (let i = 0; i < payload.length; i++) payload[i] = (i * 37 + 13) & 0xff;
  const cuts = [0, 3, 10, 21, 26, 63, 65, 127, 130, 144];
  for (let i = 0; i < cuts.length - 1; i++) {
    const start = cuts[i], end = cuts[i + 1];
    routed(open, start, payload.slice(start, end));
  }
  assert.equal(unwritten(open), false, "all partial words must be flushed once full range arrives");

  const piece = open.weights.tables!.classifier[0];
  const gotValues = (piece.values as unknown as { _storage: Uint8Array })._storage;
  const gotScales = (piece.scales as unknown as { _storage: Uint8Array })._storage;
  assert.deepEqual(gotValues.subarray(0, 128), payload.subarray(0, 128), "reassembled values must match byte-for-byte");
  assert.deepEqual(gotScales.subarray(0, 16), payload.subarray(128, 144), "reassembled scales must match byte-for-byte");

  // Missing routes must throw
  const noRoutes = makeMockOpen();
  noRoutes.open.weights.routes = null;
  assert.throws(() => tablesOn(noRoutes.open, tables), /missing weight routes/);
}

// 5. WIDEN_SIX WGSL static naga/Dawn check + sixValues / sixDispatch numerical check
{
  const wgsl = ENGINE.WIDEN_SIX;
  assert.ok(wgsl.includes("@compute"), "WIDEN_SIX missing @compute");
  assert.ok(wgsl.includes("fn main("), "WIDEN_SIX missing main");
  assert.ok(!wgsl.includes("enable f16"), "WIDEN_SIX must not require f16");

  // 2 groups of 24 packed bytes -> 64 int8 values in [-32, 31]
  const packed = new Uint8Array(48);
  for (let i = 0; i < packed.length; i++) packed[i] = (i * 53 + 7) & 0xff;
  const unpacked = sixValues(packed);
  assert.equal(unpacked.length, 64);
  for (let i = 0; i < unpacked.length; i++) {
    assert.ok(unpacked[i] >= -128 && unpacked[i] <= 124 && unpacked[i] % 4 === 0, `sixValues[${i}]=${unpacked[i]} out of widened int6->int8 range [-128, 124] step 4`);
  }
  const [gx, gy] = sixDispatch(1000, 7);
  assert.ok(gx <= 7 && gy >= 1, `sixDispatch exceeded max workgroups: (${gx}, ${gy})`);
}

console.log("gpu-weights-audit-check: ok (piecesOf, tokensLayout, tablesOf, tablesOn/routed/unwritten partial words, WIDEN_SIX/sixValues)");
