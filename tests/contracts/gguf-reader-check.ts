// tests/contracts/gguf-reader-check.ts (T888.1.2): 100% parity test of pure-TS src/runtime/convert/gguf-reader.ts
// against Python src/python/convert/gguf.py (gguf_read) and convert/conduct.py (split_gguf_names, gguf_shards),
// covering GGUF v2, GGUF v3 (all 13 KV types + UTF-8 replacement), real mmproj GGUF, split-shard merging, and errors.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  GgufIncompleteError,
  mergeGgufShards,
  parseSplitGgufNames,
  readGgufHeader,
} from "../../src/runtime/convert/gguf-reader.ts";

const pyScript = `
import base64, json, struct, sys
sys.path.insert(0, "src/python")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")
from convert.gguf import gguf_read, Incomplete
from convert.conduct import split_gguf_names
from tests.unit.test_t284 import _make_mmproj_gguf

def p_str(s: str | bytes) -> bytes:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b

def build_gguf(version: int, kvs: list[tuple[str, int, bytes]], tensors: list[tuple[str, list[int], int, int]], data_bytes: bytes = b"") -> bytes:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), len(kvs))
    for k, kind, payload in kvs:
        buf += p_str(k) + struct.pack("<I", kind) + payload
    for name, dims, ttype, off in tensors:
        buf += p_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, off)
    align = 32
    for k, kind, payload in kvs:
        if k == "general.alignment" and kind == 4:
            align = struct.unpack("<I", payload)[0]
    pad = ((len(buf) + align - 1) // align) * align - len(buf)
    buf += b"\\x00" * pad
    buf += data_bytes
    return bytes(buf)

# 1. GGUF v3 with ALL 13 value types + UTF-8 multibyte + invalid UTF-8 bytes + custom alignment=64
arr_str = struct.pack("<IQ", 8, 3) + p_str("alpha") + p_str("日本語") + p_str(b"bad\\xffutf8")
arr_f32 = struct.pack("<IQ", 6, 2) + struct.pack("<ff", 1.5, -2.25)
arr_nested = struct.pack("<IQ", 9, 2) + struct.pack("<IQ", 4, 2) + struct.pack("<II", 10, 20) + struct.pack("<IQ", 4, 1) + struct.pack("<I", 30)

v3_kvs = [
    ("general.architecture", 8, p_str("llama")),
    ("general.alignment", 4, struct.pack("<I", 64)),
    ("t.u8", 0, struct.pack("<B", 250)),
    ("t.i8", 1, struct.pack("<b", -42)),
    ("t.u16", 2, struct.pack("<H", 60000)),
    ("t.i16", 3, struct.pack("<h", -12345)),
    ("t.u32", 4, struct.pack("<I", 3000000000)),
    ("t.i32", 5, struct.pack("<i", -123456789)),
    ("t.f32", 6, struct.pack("<f", 3.25)),
    ("t.bool_t", 7, struct.pack("<?", True)),
    ("t.bool_f", 7, struct.pack("<?", False)),
    ("t.str_utf8", 8, p_str("こんにちは🚀")),
    ("t.str_bad", 8, p_str(b"hi\\x80\\xff!")),
    ("t.arr_str", 9, arr_str),
    ("t.arr_f32", 9, arr_f32),
    ("t.arr_nested", 9, arr_nested),
    ("t.u64", 10, struct.pack("<Q", 1234567890123)),
    ("t.i64", 11, struct.pack("<q", -987654321098)),
    ("t.f64", 12, struct.pack("<d", -0.125)),
]
v3_tensors = [
    ("token_embd.weight", [32, 64], 8, 0),
    ("blk.0.attn_q.weight", [16, 32, 2], 0, 2176),
    ("output_norm.weight", [32], 0, 6272),
]
v3_bytes = build_gguf(3, v3_kvs, v3_tensors)
v3_meta, v3_t, v3_base = gguf_read(v3_bytes)

# 2. GGUF v2 fixture
v2_bytes = build_gguf(
    2,
    [("general.architecture", 8, p_str("gptneox")), ("gptneox.block_count", 4, struct.pack("<I", 4))],
    [("blk.0.attn_qkv.weight", [64, 192], 1, 0)],
)
v2_meta, v2_t, v2_base = gguf_read(v2_bytes)

# 3. Real synthetic mmproj GGUF fixture from tests/unit/test_t284.py
mmproj_bytes = _make_mmproj_gguf(proj_dim=16)
mm_meta, mm_t, mm_base = gguf_read(mmproj_bytes)

# 4. 3-shard split GGUF fixture
shard1_data = bytes(range(64))
shard2_data = bytes((i + 100) % 256 for i in range(96))
shard3_data = bytes((i + 200) % 256 for i in range(32))
s1 = build_gguf(
    3,
    [("general.architecture", 8, p_str("qwen3")), ("split.no", 2, struct.pack("<H", 0)), ("split.count", 2, struct.pack("<H", 3))],
    [("token_embd.weight", [16], 0, 0)],
    shard1_data,
)
s2 = build_gguf(
    3,
    [("split.no", 2, struct.pack("<H", 1)), ("split.count", 2, struct.pack("<H", 3))],
    [("blk.0.attn_q.weight", [8, 3], 0, 0)],
    shard2_data,
)
s3 = build_gguf(
    3,
    [("split.no", 2, struct.pack("<H", 2)), ("split.count", 2, struct.pack("<H", 3))],
    [("output_norm.weight", [8], 0, 0)],
    shard3_data,
)
s1_p = gguf_read(s1)
s2_p = gguf_read(s2)
s3_p = gguf_read(s3)
py_merged = {}
cursor = 0
for (meta, tens, base), raw in [(s1_p, s1), (s2_p, s2), (s3_p, s3)]:
    for k, info in tens.items():
        py_merged[k] = {**info, "offset": info["offset"] + cursor}
    cursor += max(0, len(raw) - base)

split_name_cases = [
    ("model-Q8_0.gguf", split_gguf_names("model-Q8_0.gguf")),
    ("dir/model-00001-of-00003.gguf", split_gguf_names("dir/model-00001-of-00003.gguf")),
    ("dir/model-00002-of-00003.gguf", split_gguf_names("dir/model-00002-of-00003.gguf")),
    ("dir/model-00001-of-00001.gguf", split_gguf_names("dir/model-00001-of-00001.gguf")),
    (["a.gguf", "b.gguf"], split_gguf_names(["a.gguf", "b.gguf"])),
    (["only.gguf"], split_gguf_names(["only.gguf"])),
]

def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")

print(json.dumps({
    "v3": {"bytes": b64(v3_bytes), "meta": v3_meta, "tensors": v3_t, "base": v3_base},
    "v2": {"bytes": b64(v2_bytes), "meta": v2_meta, "tensors": v2_t, "base": v2_base},
    "mmproj": {"bytes": b64(mmproj_bytes), "meta": mm_meta, "tensors": mm_t, "base": mm_base},
    "shards": {
        "files": [
            {"name": "m-00001-of-00003.gguf", "bytes": b64(s1), "base": s1_p[2], "size": len(s1)},
            {"name": "m-00002-of-00003.gguf", "bytes": b64(s2), "base": s2_p[2], "size": len(s2)},
            {"name": "m-00003-of-00003.gguf", "bytes": b64(s3), "base": s3_p[2], "size": len(s3)},
        ],
        "merged_tensors": py_merged,
        "total_data": cursor,
    },
    "split_name_cases": split_name_cases,
}))
`;

const ref = JSON.parse(execFileSync("python3", ["-c", pyScript], { encoding: "utf8" }));
const fromB64 = (s: string) => new Uint8Array(Buffer.from(s, "base64"));

// 1. GGUF v3 full 13-type + UTF-8 replacement + alignment=64 parity
const v3Raw = fromB64(ref.v3.bytes);
const v3Ts = readGgufHeader(v3Raw);
assert.equal(v3Ts.version, 3);
assert.equal(v3Ts.alignment, 64);
assert.equal(v3Ts.base, ref.v3.base);
assert.deepEqual(v3Ts.metadata, ref.v3.meta);
assert.deepEqual(v3Ts.tensors, ref.v3.tensors);

// 2. GGUF v2 parity
const v2Raw = fromB64(ref.v2.bytes);
const v2Ts = readGgufHeader(v2Raw);
assert.equal(v2Ts.version, 2);
assert.equal(v2Ts.base, ref.v2.base);
assert.deepEqual(v2Ts.metadata, ref.v2.meta);
assert.deepEqual(v2Ts.tensors, ref.v2.tensors);

// 3. Real synthetic mmproj GGUF parity
const mmRaw = fromB64(ref.mmproj.bytes);
const mmTs = readGgufHeader(mmRaw);
assert.equal(mmTs.base, ref.mmproj.base);
assert.deepEqual(mmTs.metadata, ref.mmproj.meta);
assert.deepEqual(mmTs.tensors, ref.mmproj.tensors);

// 4. Split GGUF shard name parsing parity
for (const [input, expected] of ref.split_name_cases) {
  assert.deepEqual(parseSplitGgufNames(input), expected, `split name mismatch for ${JSON.stringify(input)}`);
}

// 5. Split GGUF 3-shard merge parity (including partial head0 + ahead + streams)
const shardFiles = ref.shards.files.map((f: { name: string; bytes: string; size: number; base: number }) => ({
  name: f.name,
  raw: fromB64(f.bytes),
  size: f.size,
  base: f.base,
}));
const merged = mergeGgufShards(
  shardFiles.map((f: { name: string; raw: Uint8Array; size: number; base: number }, idx: number) => ({
    name: f.name,
    // Pass header + 16 data bytes for shard 0 to exercise `ahead` + remainder stream, header-only for shards 1..2
    head: idx === 0 ? f.raw.subarray(0, f.base + 16) : f.raw.subarray(0, f.base),
    fileSize: f.size,
  })),
);
assert.deepEqual(merged.tensors, ref.shards.merged_tensors);
assert.equal(merged.totalDataBytes, ref.shards.total_data);
assert.equal(merged.ahead.byteLength, 16);
assert.equal(merged.streams.length, 3);
assert.equal(merged.streams[0].start, shardFiles[0].base + 16);
assert.equal(merged.streams[0].end, shardFiles[0].size);
assert.equal(merged.streams[1].start, shardFiles[1].base);
assert.equal(merged.streams[2].start, shardFiles[2].base);

// Reconstruct concatenated data stream and verify byte-exact tensor slices
const combined = new Uint8Array(merged.totalDataBytes);
combined.set(merged.ahead, 0);
let writePos = merged.ahead.byteLength;
for (let i = 0; i < merged.streams.length; i++) {
  const st = merged.streams[i];
  const slice = shardFiles[i].raw.subarray(st.start, st.end);
  combined.set(slice, writePos);
  writePos += slice.byteLength;
}
assert.equal(writePos, merged.totalDataBytes);
// Verify shard 2's first byte (100) sits at blk.0.attn_q.weight's merged offset
assert.equal(combined[merged.tensors["blk.0.attn_q.weight"].offset], 100);
assert.equal(combined[merged.tensors["output_norm.weight"].offset], 200);

// 6. Error & incomplete header checks
for (const cut of [0, 3, 7, 16, 40, v3Ts.base - 64]) {
  if (cut < v3Raw.byteLength) {
    assert.throws(() => readGgufHeader(v3Raw.subarray(0, cut)), GgufIncompleteError, `cut=${cut} must throw Incomplete`);
  }
}
assert.throws(() => readGgufHeader(new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0, 0, 0, 0])), /not a GGUF file/);
const badVer = v3Raw.slice();
badVer[4] = 4;
assert.throws(() => readGgufHeader(badVer), /only 2 and 3 are supported/);
assert.throws(
  () =>
    mergeGgufShards([
      { name: "a.gguf", head: shardFiles[0].raw, fileSize: shardFiles[0].size },
      { name: "b.gguf", head: shardFiles[0].raw, fileSize: shardFiles[0].size },
    ]),
  /in two shards/,
);

console.log(
  `gguf-reader-check: ok (v3 13-type + UTF-8 replace + align=64, v2, mmproj ${Object.keys(mmTs.tensors).length} tensors, 3-shard split merge ${merged.totalDataBytes} B: 100% Python parity)`,
);
