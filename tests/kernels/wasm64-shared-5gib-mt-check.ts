// tests/kernels/wasm64-shared-5gib-mt-check.ts (T1959):
// Multi-threaded 5 GiB virtual-offset boundary test for simdkernel_shared64.wasm and
// blockkernel_shared64.wasm using 4 concurrent worker_threads over a shared Memory64
// (81924 initial pages = 5 GiB + 256 KiB, max 262144 pages = 16 GiB).
// Places sentinels at 0n and 1 GiB (0x4000_0000n == 5 GiB mod 4 GiB) to detect any 32-bit
// wrap-around, partitions non-multiple row ranges across 4 threads, and verifies bit-exact
// parity with single-threaded execution for mul_mat_vec_f32, mul_mat_vec_q8, and mul_mat_vec_mxfp4.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";

const THIS_FILE = fileURLToPath(import.meta.url);
const root = resolve(dirname(THIS_FILE), "..", "..");
const builtDir = resolve(root, "src/runtime/built");

function callExport(exports: WebAssembly.Exports, name: string, ...args: (number | bigint)[]): unknown {
  const fn = exports[name];
  assert.equal(typeof fn, "function", `missing export ${name}`);
  return Reflect.apply(fn, undefined, args);
}

interface WorkerPayload {
  mem: WebAssembly.Memory;
  barrierBuf: SharedArrayBuffer;
  workerCount: number;
  simdPath: string;
  blockPath: string;
  r0: number;
  r1: number;
  f32: { out: bigint; x: bigint; w: bigint; n: number };
  q8: { out: bigint; xq: bigint; xs: bigint; wq: bigint; ws: bigint; n: number };
  mxfp4: { out: bigint; x: bigint; w: bigint; scales: bigint; n: number };
}

if (!isMainThread) {
  assert.ok(parentPort !== null, "worker requires parentPort");
  const data: unknown = workerData;
  assert.ok(data && typeof data === "object", "workerData must be object");
  const mem = Reflect.get(data, "mem");
  const barrierBuf = Reflect.get(data, "barrierBuf");
  const workerCount = Reflect.get(data, "workerCount");
  const simdPath = Reflect.get(data, "simdPath");
  const blockPath = Reflect.get(data, "blockPath");
  const r0 = Reflect.get(data, "r0");
  const r1 = Reflect.get(data, "r1");
  const f32Cfg = Reflect.get(data, "f32");
  const q8Cfg = Reflect.get(data, "q8");
  const mxCfg = Reflect.get(data, "mxfp4");

  assert.ok(mem instanceof WebAssembly.Memory);
  assert.ok(barrierBuf instanceof SharedArrayBuffer);
  assert.equal(typeof workerCount, "number");
  assert.equal(typeof simdPath, "string");
  assert.equal(typeof blockPath, "string");
  assert.equal(typeof r0, "number");
  assert.equal(typeof r1, "number");

  const simd = (await WebAssembly.instantiate(readFileSync(simdPath), { env: { memory: mem } })).instance.exports;
  const block = (await WebAssembly.instantiate(readFileSync(blockPath), { env: { memory: mem } })).instance.exports;

  // Synchronize all 4 worker threads so they hit the 5 GiB region concurrently
  const barrier = new Int32Array(barrierBuf);
  const arrived = Atomics.add(barrier, 0, 1) + 1;
  if (arrived === workerCount) {
    Atomics.notify(barrier, 0, workerCount);
  } else {
    while (Atomics.load(barrier, 0) < workerCount) {
      Atomics.wait(barrier, 0, arrived, 50);
    }
  }

  callExport(
    simd,
    "mul_mat_vec_f32",
    Reflect.get(f32Cfg, "out"),
    Reflect.get(f32Cfg, "x"),
    Reflect.get(f32Cfg, "w"),
    Reflect.get(f32Cfg, "n"),
    r0,
    r1,
  );
  callExport(
    simd,
    "mul_mat_vec_q8",
    Reflect.get(q8Cfg, "out"),
    Reflect.get(q8Cfg, "xq"),
    Reflect.get(q8Cfg, "xs"),
    Reflect.get(q8Cfg, "wq"),
    Reflect.get(q8Cfg, "ws"),
    Reflect.get(q8Cfg, "n"),
    r0,
    r1,
  );
  callExport(
    block,
    "mul_mat_vec_mxfp4",
    Reflect.get(mxCfg, "out"),
    Reflect.get(mxCfg, "x"),
    Reflect.get(mxCfg, "w"),
    Reflect.get(mxCfg, "scales"),
    Reflect.get(mxCfg, "n"),
    r0,
    r1,
  );

  parentPort.postMessage({ ok: true, r0, r1 });
} else {
  // 81924 pages = 5 GiB + 256 KiB (lazy zero-pages on Linux; < 2 MiB RSS)
  const mem = new WebAssembly.Memory({
    initial: 81924n,
    maximum: 262144n,
    address: "i64",
    shared: true,
  });

  const AT_5G = 0x1_4000_0000n; // 5 GiB exact virtual offset
  const ALIAS_1G = 0x4000_0000; // 5 GiB mod 4 GiB (1 GiB): detects u32 truncation wrap-around!
  const BASE_NUM = Number(AT_5G);

  // Place sentinels at 0 and 1 GiB (the 32-bit wrap-around alias of 5 GiB)
  const sentinel0 = new Float32Array(mem.buffer, 0, 16);
  const sentinel1G = new Float32Array(mem.buffer, ALIAS_1G, 16);
  sentinel0.fill(77777.5);
  sentinel1G.fill(-88888.25);

  const simdPath = resolve(builtDir, "simdkernel_shared64.wasm");
  const blockPath = resolve(builtDir, "blockkernel_shared64.wasm");
  const simdMain = (await WebAssembly.instantiate(readFileSync(simdPath), { env: { memory: mem } })).instance.exports;
  const blockMain = (await WebAssembly.instantiate(readFileSync(blockPath), { env: { memory: mem } })).instance.exports;

  // Non-multiple row count (65) and column count (96 = 3 groups of 32)
  const ROWS = 65;
  const N = 96;
  const NG = N >> 5;
  const CANARY = -123456.75;

  let seed = 0x19590005;
  const nextRand = (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const align16 = (v: number): number => (v + 15) & ~15;

  let rel = 0;
  const xOff = rel; rel = align16(rel + N * 4);
  const wF32Off = rel; rel = align16(rel + ROWS * N * 4);
  const outF32MtOff = rel; rel = align16(rel + (ROWS + 4) * 4);
  const outF32RefOff = rel; rel = align16(rel + (ROWS + 4) * 4);

  const xqOff = rel; rel = align16(rel + N);
  const xsOff = rel; rel = align16(rel + NG * 4);
  const wqOff = rel; rel = align16(rel + ROWS * N);
  const wsOff = rel; rel = align16(rel + ROWS * NG * 4);
  const outQ8MtOff = rel; rel = align16(rel + (ROWS + 4) * 4);
  const outQ8RefOff = rel; rel = align16(rel + (ROWS + 4) * 4);

  const mxWOff = rel; rel = align16(rel + ROWS * NG * 16);
  const mxSOff = rel; rel = align16(rel + ROWS * NG);
  const outMxMtOff = rel; rel = align16(rel + (ROWS + 4) * 4);
  const outMxRefOff = rel; rel = align16(rel + (ROWS + 4) * 4);

  // Populate inputs strictly above 5 GiB
  const xView = new Float32Array(mem.buffer, BASE_NUM + xOff, N);
  for (let i = 0; i < N; i++) xView[i] = (nextRand() - 0.5) * 2.5;

  const wF32View = new Float32Array(mem.buffer, BASE_NUM + wF32Off, ROWS * N);
  for (let i = 0; i < wF32View.length; i++) wF32View[i] = (nextRand() - 0.5) * 2.0;

  const wqView = new Int8Array(mem.buffer, BASE_NUM + wqOff, ROWS * N);
  for (let i = 0; i < wqView.length; i++) wqView[i] = Math.floor(nextRand() * 255) - 127;
  const wsView = new Float32Array(mem.buffer, BASE_NUM + wsOff, ROWS * NG);
  for (let i = 0; i < wsView.length; i++) wsView[i] = 0.01 + nextRand() * 0.25;

  const mxWView = new Uint8Array(mem.buffer, BASE_NUM + mxWOff, ROWS * NG * 16);
  for (let i = 0; i < mxWView.length; i++) mxWView[i] = Math.floor(nextRand() * 256);
  const mxSView = new Uint8Array(mem.buffer, BASE_NUM + mxSOff, ROWS * NG);
  const expPool = [0, 124, 126, 127, 128, 129, 255];
  for (let i = 0; i < mxSView.length; i++) mxSView[i] = expPool[Math.floor(nextRand() * expPool.length)];

  // Quantize activation vector x above 5 GiB
  callExport(simdMain, "quantize_x", AT_5G + BigInt(xqOff), AT_5G + BigInt(xsOff), AT_5G + BigInt(xOff), N, 0);

  // Fill outputs + tail canaries
  for (const off of [outF32MtOff, outF32RefOff, outQ8MtOff, outQ8RefOff, outMxMtOff, outMxRefOff]) {
    new Float32Array(mem.buffer, BASE_NUM + off, ROWS + 4).fill(CANARY);
  }

  // Single-threaded reference runs at 5 GiB
  callExport(simdMain, "mul_mat_vec_f32", AT_5G + BigInt(outF32RefOff), AT_5G + BigInt(xOff), AT_5G + BigInt(wF32Off), N, 0, ROWS);
  callExport(simdMain, "mul_mat_vec_q8", AT_5G + BigInt(outQ8RefOff), AT_5G + BigInt(xqOff), AT_5G + BigInt(xsOff), AT_5G + BigInt(wqOff), AT_5G + BigInt(wsOff), N, 0, ROWS);
  callExport(blockMain, "mul_mat_vec_mxfp4", AT_5G + BigInt(outMxRefOff), AT_5G + BigInt(xOff), AT_5G + BigInt(mxWOff), AT_5G + BigInt(mxSOff), N, 0, ROWS);

  // Spawn 4 concurrent worker threads with uneven row splits summing to 65
  const SPLITS: Array<[number, number]> = [
    [0, 17],
    [17, 33],
    [33, 50],
    [50, 65],
  ];
  const barrierBuf = new SharedArrayBuffer(4);
  const workers = SPLITS.map(([r0, r1]) => {
    const payload: WorkerPayload = {
      mem,
      barrierBuf,
      workerCount: SPLITS.length,
      simdPath,
      blockPath,
      r0,
      r1,
      f32: { out: AT_5G + BigInt(outF32MtOff), x: AT_5G + BigInt(xOff), w: AT_5G + BigInt(wF32Off), n: N },
      q8: { out: AT_5G + BigInt(outQ8MtOff), xq: AT_5G + BigInt(xqOff), xs: AT_5G + BigInt(xsOff), wq: AT_5G + BigInt(wqOff), ws: AT_5G + BigInt(wsOff), n: N },
      mxfp4: { out: AT_5G + BigInt(outMxMtOff), x: AT_5G + BigInt(xOff), w: AT_5G + BigInt(mxWOff), scales: AT_5G + BigInt(mxSOff), n: N },
    };
    return new Promise<void>((res, rej) => {
      const w = new Worker(THIS_FILE, { workerData: payload });
      w.on("message", () => res());
      w.on("error", rej);
      w.on("exit", (code) => {
        if (code !== 0) rej(new Error(`worker exited with code ${code}`));
      });
    });
  });

  await Promise.all(workers);

  // Verify bit-exact parity between 4-thread concurrent 5 GiB execution and single-threaded reference
  const pairs: Array<[string, number, number]> = [
    ["simdkernel_shared64:mul_mat_vec_f32", outF32MtOff, outF32RefOff],
    ["simdkernel_shared64:mul_mat_vec_q8", outQ8MtOff, outQ8RefOff],
    ["blockkernel_shared64:mul_mat_vec_mxfp4", outMxMtOff, outMxRefOff],
  ];
  for (const [label, mtOff, refOff] of pairs) {
    const mt = new Float32Array(mem.buffer, BASE_NUM + mtOff, ROWS + 4);
    const ref = new Float32Array(mem.buffer, BASE_NUM + refOff, ROWS + 4);
    let nonZero = 0;
    for (let r = 0; r < ROWS; r++) {
      assert.equal(mt[r], ref[r], `${label} 4-thread vs 1-thread mismatch at row ${r}`);
      assert.ok(Number.isFinite(mt[r]), `${label} non-finite output at row ${r}`);
      if (mt[r] !== 0) nonZero++;
    }
    assert.ok(nonZero > ROWS / 2, `${label} produced unexpectedly few non-zero rows (${nonZero}/${ROWS})`);
    for (let k = ROWS; k < ROWS + 4; k++) {
      assert.equal(mt[k], CANARY, `${label} clobbered tail canary slot ${k}`);
    }
  }

  // Verify 0n and 1 GiB (5 GiB mod 4 GiB) sentinels remained completely untouched
  for (let i = 0; i < 16; i++) {
    assert.equal(sentinel0[i], 77777.5, `sentinel at 0n clobbered at lane ${i}`);
    assert.equal(sentinel1G[i], -88888.25, `sentinel at 1 GiB (5 GiB mod 4 GiB) clobbered at lane ${i}`);
  }

  console.log(
    `wasm64-shared-5gib-mt-check: ok (4 worker_threads @ 5 GiB=0x140000000, 65 rows x 96 cols, simdkernel_shared64 f32+q8 & blockkernel_shared64 mxfp4 bit-exact, 0n & 1 GiB alias sentinels intact)`,
  );
}
