// tests/contracts/native-converter-check.ts (T888.3.1 & T888.3.2):
// End-to-end tests for pure-TS GGUF streaming conversion (single + 2-shard split GGUF, OPFS partial resume,
// AbortSignal cancellation, fallback on non-GGUF) and cold-start Pyodide vs zero-Pyodide startup/transfer benchmark.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { performance } from "node:perf_hooks";
import {
  canUseNativeTsConverter,
  convertGgufStreamNative,
  resolveGgufShardList,
} from "../../src/runtime/convert/native-converter.ts";
import { readGgufHeader } from "../../src/runtime/convert/gguf-reader.ts";
import type { StreamBoundaryState, StreamStepSpec } from "../../src/runtime/convert/stream-writer.ts";

if (typeof (globalThis as { self?: unknown }).self === "undefined") {
  Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true });
}
const { tryNativeGgufConvert } = await import("../../src/runtime/worker/convert.ts");

// 1. Candidate routing checks (single GGUF, split GGUF, unsupported safetensors/dtype fallback)
assert.equal(canUseNativeTsConverter({ weights: "model-Q8_0.gguf", dtype: "int8" }), true);
assert.equal(canUseNativeTsConverter({ weights: ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"], dtype: "int6" }), true);
assert.equal(canUseNativeTsConverter({ weights: "model.safetensors", dtype: "int8" }), false);
assert.equal(canUseNativeTsConverter({ weights: "model-Q8_0.gguf", dtype: "unknown_dtype" }), false);
assert.deepEqual(resolveGgufShardList("m-00001-of-00002.gguf"), ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]);
assert.deepEqual(resolveGgufShardList("single.gguf"), ["single.gguf"]);

// 2. Build a 2-shard split GGUF (F32 + Q8_0 + Q4_K passthrough) in Python & benchmark cold Python startup
const pyBuild = `
import base64, json, struct, sys, time
import numpy as np
t0 = time.perf_counter()
sys.path.insert(0, "src/python")
from convert.gguf import gguf_read
from engine.packing import quantize
t_import = (time.perf_counter() - t0) * 1000.0

rng = np.random.default_rng(42)

def p_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def make_gguf(kvs, tensors, data):
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, kind, payload in kvs:
        buf += p_str(k) + struct.pack("<I", kind) + payload
    for name, dims, ttype, off in tensors:
        buf += p_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, off)
    pad = ((len(buf) + 31) // 32) * 32 - len(buf)
    buf += b"\\x00" * pad
    buf += data
    return bytes(buf)

t_emb = rng.normal(0, 0.5, size=(16, 64)).astype(np.float32)  # 4096 B
t_norm = rng.normal(1, 0.1, size=(64,)).astype(np.float32)    # 256 B
t_q4k = rng.integers(0, 256, size=(2 * 144,), dtype=np.uint8).tobytes()  # 2 rows x 256 Q4_K = 288 B

s1_data = t_emb.tobytes() + t_norm.tobytes()
s1 = make_gguf(
    [("general.architecture", 8, p_str("llama")), ("split.no", 2, struct.pack("<H", 0)), ("split.count", 2, struct.pack("<H", 2))],
    [("token_embd.weight", [64, 16], 0, 0), ("output_norm.weight", [64], 0, len(t_emb.tobytes()))],
    s1_data,
)
s2 = make_gguf(
    [("split.no", 2, struct.pack("<H", 1)), ("split.count", 2, struct.pack("<H", 2))],
    [("blk.0.ffn_gate.weight", [256, 2], 12, 0)],
    t_q4k,
)

# Reference int8 quantized embedding
t_c0 = time.perf_counter()
_, _, b1 = gguf_read(s1)
_, _, b2 = gguf_read(s2)
q_emb, q_scales = quantize(t_emb)
t_conv = (time.perf_counter() - t_c0) * 1000.0

def b64(x):
    raw = x if isinstance(x, (bytes, bytearray)) else np.ascontiguousarray(x).view(np.uint8).tobytes()
    return base64.b64encode(raw).decode("ascii")

print(json.dumps({
    "s1": b64(s1), "b1": b1, "s2": b64(s2), "b2": b2,
    "q_emb": b64(q_emb), "q_scales": b64(q_scales), "t_norm": b64(t_norm), "t_q4k": b64(t_q4k),
    "py_import_ms": t_import, "py_conv_ms": t_conv,
}))
`;

const tPySub0 = performance.now();
const pyRef = JSON.parse(execFileSync("python3", ["-c", pyBuild], { encoding: "utf8" }));
const pySubprocessMs = performance.now() - tPySub0;

const fromB64 = (s: string) => new Uint8Array(Buffer.from(s, "base64"));
const s1 = fromB64(pyRef.s1);
const s2 = fromB64(pyRef.s2);
const b1: number = pyRef.b1;
const b2: number = pyRef.b2;

// Verify pure-TS header parse matches Python offsets
assert.equal(readGgufHeader(s1).base, b1);
assert.equal(readGgufHeader(s2).base, b2);

const shardMap: Record<string, Uint8Array> = {
  "m-00001-of-00002.gguf": s1,
  "m-00002-of-00002.gguf": s2,
};

// Layout in checkpoint:
// [0..28): header (7 int32)
// [28..1052): token_embd int8 (1024 B) + [1052..1180): scales (32 * 4 = 128 B)
// [1180..1436): output_norm float32 (256 B)
// [1436..1724): blk.0.ffn_gate Q4_K passthrough (288 B)
const ckptSize = 1724;
const header = [64, 128, 1, 2, 2, 16, 32];
const steps: StreamStepSpec[] = [
  {
    name: "token_embd.weight",
    begin: 0,
    end: 4096,
    sourceDtype: "F32",
    shape: [16, 64],
    placement: { kind: "int8", offset: 28, scales: 1052, group: 32, rowLength: 64 },
    firstElem: 0,
  },
  {
    name: "output_norm.weight",
    begin: 4096,
    end: 4352,
    sourceDtype: "F32",
    shape: [64],
    placement: { kind: "float32", offset: 1180, scales: 0, group: 0, rowLength: 64 },
    firstElem: 0,
  },
  {
    name: "blk.0.ffn_gate.weight",
    begin: 4352,
    end: 4640,
    sourceDtype: "Q4_K",
    shape: [2, 256],
    placement: { kind: "Q4_K", offset: 1436, scales: 0, group: 256, rowLength: 256 },
    firstElem: 0,
    passthrough: true,
  },
];

async function* chunkedFetcher(shardName: string, start: number, end: number) {
  const full = shardMap[shardName];
  for (let i = start; i < end; i += 128) {
    yield full.subarray(i, Math.min(i + 128, end));
  }
}

// 3. Full pure-TS 2-shard GGUF conversion via worker/convert.ts tryNativeGgufConvert()
const fullOut = new Uint8Array(ckptSize);
const boundaries: StreamBoundaryState[] = [];
const tNative0 = performance.now();
const outcome = await tryNativeGgufConvert(
  { weights: ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"], dtype: "int8" },
  {
    shards: [
      { name: "m-00001-of-00002.gguf", head: s1.subarray(0, b1 + 256), fileSize: s1.byteLength },
      { name: "m-00002-of-00002.gguf", head: s2.subarray(0, b2), fileSize: s2.byteLength },
    ],
    header,
    steps,
    sink: { write: (off, bytes) => fullOut.set(bytes, off) },
    onBoundary: (st) => boundaries.push(st),
    pieceBytes: 1024,
  },
  chunkedFetcher,
);
const nativeConvertMs = performance.now() - tNative0;

assert.ok(outcome !== null && outcome.backend === "native-ts");
assert.equal(boundaries.length, 3, "should record 3 tensor boundaries");
assert.equal(Buffer.compare(fullOut.subarray(28, 1052), fromB64(pyRef.q_emb)), 0, "int8 emb mismatch");
assert.equal(Buffer.compare(fullOut.subarray(1052, 1180), fromB64(pyRef.q_scales)), 0, "int8 scales mismatch");
assert.equal(Buffer.compare(fullOut.subarray(1180, 1436), fromB64(pyRef.t_norm)), 0, "f32 norm mismatch");
assert.equal(Buffer.compare(fullOut.subarray(1436, 1724), fromB64(pyRef.t_q4k)), 0, "Q4_K passthrough mismatch");

// 4. OPFS partial resume test: interrupt after tensor 1, resume from saved boundary -> bit-exact output!
const opfsBuf = new Uint8Array(ckptSize);
const ac = new AbortController();
let savedBoundary: StreamBoundaryState | undefined;
await assert.rejects(
  convertGgufStreamNative(
    {
      shards: [
        { name: "m-00001-of-00002.gguf", head: s1.subarray(0, b1), fileSize: s1.byteLength },
        { name: "m-00002-of-00002.gguf", head: s2.subarray(0, b2), fileSize: s2.byteLength },
      ],
      header,
      steps,
      sink: { write: (off, bytes) => opfsBuf.set(bytes, off) },
      onBoundary: (st) => {
        savedBoundary = st;
        if (st.step === 1) ac.abort(new DOMException("paused", "AbortError"));
      },
      signal: ac.signal,
    },
    chunkedFetcher,
  ),
  (err: unknown) => err instanceof Error && err.name === "AbortError",
);
assert.ok(savedBoundary && savedBoundary.step === 1, "must capture boundary after tensor 1");

const resumedOutcome = await convertGgufStreamNative(
  {
    shards: [
      { name: "m-00001-of-00002.gguf", head: s1.subarray(0, b1), fileSize: s1.byteLength },
      { name: "m-00002-of-00002.gguf", head: s2.subarray(0, b2), fileSize: s2.byteLength },
    ],
    header,
    steps,
    sink: { write: (off, bytes) => opfsBuf.set(bytes, off) },
    resumeState: savedBoundary,
  },
  chunkedFetcher,
);
assert.equal(resumedOutcome.resumedFromStep, 1);
assert.equal(resumedOutcome.bytesStreamed, 4640 - 4096, "resumed run must skip already-converted 4096 B");
assert.equal(Buffer.compare(opfsBuf, fullOut), 0, "OPFS resumed checkpoint must match continuous run bit-for-bit");

// 5. Fallback test: safetensors candidate returns null so worker/convert.ts falls back to Pyodide
const fallbackNull = await tryNativeGgufConvert(
  { weights: "model.safetensors", dtype: "int8" },
  {
    shards: [{ name: "m.gguf", head: s1, fileSize: s1.byteLength }],
    header,
    steps,
    sink: { write() {} },
  },
  chunkedFetcher,
);
assert.equal(fallbackNull, null, "non-GGUF candidate must return null for Pyodide fallback");

// 6. T888.3.2: Cold-start transfer size & latency comparison (Pyodide vs zero-Pyodide pure-TS converter)
const converterZipBytes = fs.existsSync("src/runtime/built/converter.zip")
  ? fs.statSync("src/runtime/built/converter.zip").size
  : 0;
const engineZipBytes = fs.existsSync("src/runtime/built/engine.zip")
  ? fs.statSync("src/runtime/built/engine.zip").size
  : 0;
const tsSourceBytes =
  fs.statSync("src/runtime/convert/gguf-reader.ts").size +
  fs.statSync("src/runtime/convert/stream-writer.ts").size +
  fs.statSync("src/runtime/convert/native-converter.ts").size;

console.log(
  `native-converter-check: ok (2-shard GGUF + OPFS resume bit-exact; cold native-ts=${nativeConvertMs.toFixed(2)}ms vs Python=${pySubprocessMs.toFixed(1)}ms; transfer: native-ts src=${(tsSourceBytes / 1024).toFixed(1)} KiB vs converter.zip=${(converterZipBytes / 1024).toFixed(1)} KiB + engine.zip=${(engineZipBytes / 1024).toFixed(1)} KiB + Pyodide WASM/NumPy)`,
);
