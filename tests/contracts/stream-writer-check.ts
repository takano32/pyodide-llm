// tests/contracts/stream-writer-check.ts (T888.2.2): Bit-for-bit parity tests for
// src/runtime/convert/stream-writer.ts against Python src/python/convert/stream.py,
// convert/checkpoint.py, and engine/packing.py (int8, int6, ternary, binary, Q4_K/Q6_K passthrough, resume).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  CheckpointWriter,
  type SourceDtype,
  StreamCheckpointConverter,
  type StreamStepSpec,
  type TensorKind,
  quantizeBinaryRows,
  quantizeInt6Rows,
  quantizeInt8Rows,
  quantizeTernaryRows,
} from "../../src/runtime/convert/stream-writer.ts";

const pyScript = `
import base64, json, struct, sys
import numpy as np
sys.path.insert(0, "src/python")
from engine.packing import quantize, six, ternary, binary
from engine.dtypes import DTYPES
from convert.stream import Stream
from convert.checkpoint import Writer

rng = np.random.default_rng(1337)

def b64(arr_or_bytes) -> str:
    if isinstance(arr_or_bytes, (bytes, bytearray, memoryview)):
        raw = bytes(arr_or_bytes)
    else:
        raw = np.ascontiguousarray(arr_or_bytes).view(np.uint8).tobytes()
    return base64.b64encode(raw).decode("ascii")

# 1. Direct quantization parity vectors (including round-half-to-even & all-zero group)
x_int8 = rng.normal(0.0, 1.5, size=(4, 48)).astype(np.float32)  # group=16
x_int8[2, :16] = 0.0
q8_p, q8_s = quantize(x_int8)

x_int6 = rng.normal(0.0, 1.2, size=(3, 64)).astype(np.float32)  # group=32
x_int6[1, 32:] = 0.0
q6_p, q6_s = six(x_int6)

t_scales = np.array([0.5, 0.25, 0.0, 1.5], dtype=np.float16).astype(np.float32)
t_signs = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(4, 128))
x_tern = (t_signs * t_scales[:, None]).reshape(2, 256).astype(np.float32)
qt_p, qt_s = ternary(x_tern)

b_scales = np.array([0.75, 0.125, 2.0, 0.5], dtype=np.float16).astype(np.float32)
b_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(4, 128))
x_bin = (b_signs * b_scales[:, None]).reshape(2, 256).astype(np.float32)
qb_p, qb_s = binary(x_bin)

# 2. Synthetic full Llama model safetensors stream -> Python Stream (int8 and int6)
dim, hidden, layers, heads, kv_heads, vocab, seq = 64, 128, 2, 2, 2, 32, 32
config = {
    "model_type": "llama",
    "hidden_size": dim,
    "intermediate_size": hidden,
    "num_hidden_layers": layers,
    "num_attention_heads": heads,
    "num_key_value_heads": kv_heads,
    "vocab_size": vocab,
    "max_position_embeddings": seq,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
}

# Build safetensors binary with mixed F32, F16, and BF16 tensors (no RoPE permute on q/k? Stream permutes q/k via
# permute_heads, so we pass rowOrder matching Stream's exact head permutation for q/k!)
raw_tensors = []
def add_t(name: str, shape: tuple[int, ...], dtype_str: str):
    vals = rng.normal(0.0, 0.5, size=shape).astype(np.float32)
    if dtype_str == "F32":
        raw = vals.tobytes()
    elif dtype_str == "F16":
        raw = vals.astype(np.float16).tobytes()
    elif dtype_str == "BF16":
        u32 = vals.view(np.uint32)
        raw = (u32 >> 16).astype(np.uint16).tobytes()
    else:
        raise ValueError(dtype_str)
    raw_tensors.append((name, dtype_str, list(shape), raw))

add_t("model.embed_tokens.weight", (vocab, dim), "F32")
for l in range(layers):
    add_t(f"model.layers.{l}.input_layernorm.weight", (dim,), "F32")
    add_t(f"model.layers.{l}.post_attention_layernorm.weight", (dim,), "F32")
    add_t(f"model.layers.{l}.self_attn.q_proj.weight", (dim, dim), "BF16")
    add_t(f"model.layers.{l}.self_attn.k_proj.weight", (dim, dim), "F16")
    add_t(f"model.layers.{l}.self_attn.v_proj.weight", (dim, dim), "F32")
    add_t(f"model.layers.{l}.self_attn.o_proj.weight", (dim, dim), "BF16")
    add_t(f"model.layers.{l}.mlp.gate_proj.weight", (hidden, dim), "F16")
    add_t(f"model.layers.{l}.mlp.up_proj.weight", (hidden, dim), "F32")
    add_t(f"model.layers.{l}.mlp.down_proj.weight", (dim, hidden), "BF16")
add_t("model.norm.weight", (dim,), "F32")

header_obj = {}
blob = bytearray()
for name, dt, sh, raw in raw_tensors:
    start = len(blob)
    blob += raw
    header_obj[name] = {"dtype": dt, "shape": sh, "data_offsets": [start, len(blob)]}
header_bytes = json.dumps(header_obj).encode("utf-8")
st_file = struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(blob)
base = 8 + len(header_bytes)

# Compute exact row permutation for permute_heads (dim=64, head_dim=32 -> (2, 16, 2) -> (2, 2, 16))
head_dim = dim // heads
perm = np.arange(dim).reshape(heads, 2, head_dim // 2).transpose(0, 2, 1).reshape(-1).tolist()

def run_py_stream(dtype_name: str):
    st = Stream(header_obj, base, config, dtype_name, seq, piece=4096)
    # Feed in 137-byte chunks
    for i in range(0, len(st_file), 137):
        st.feed(st_file[i:i + 137])
    hdr = list(st.finish())
    steps_meta = []
    for begin, end, name, targets in st.steps:
        if not isinstance(targets, list):
            continue
        idx, first, transform = targets[0]
        place, local_first = st.writer.part(idx, first)
        info = header_obj[name]
        row_order = perm if (name.endswith(".q_proj.weight") or name.endswith(".k_proj.weight")) else None
        steps_meta.append({
            "name": name,
            "begin": begin,
            "end": end,
            "sourceDtype": info["dtype"],
            "shape": info["shape"],
            "placement": {
                "kind": place.kind,
                "offset": place.offset,
                "scales": place.scales,
                "group": place.group or 0,
                "rowLength": place.row.shape[-1],
            },
            "firstElem": local_first,
            "rowOrder": row_order,
        })
    return {
        "header": hdr,
        "size": len(st.out),
        "out": b64(st.out),
        "steps": steps_meta,
    }

# 3. Passthrough llama.cpp Q4_K (144 B/256) and Q6_K (210 B/256) block reference
q4k_raw = rng.integers(0, 256, size=(4 * 144,), dtype=np.uint8).tobytes()  # 4 rows of 256
q6k_raw = rng.integers(0, 256, size=(3 * 210,), dtype=np.uint8).tobytes()  # 3 rows of 256
q4k_order = [2, 0, 3, 1]
q4k_perm_expected = b"".join(q4k_raw[r * 144:(r + 1) * 144] for r in q4k_order)

print(json.dumps({
    "direct": {
        "x_int8": b64(x_int8), "q8_p": b64(q8_p), "q8_s": b64(q8_s),
        "x_int6": b64(x_int6), "q6_p": b64(q6_p), "q6_s": b64(q6_s),
        "x_tern": b64(x_tern), "qt_p": b64(qt_p), "qt_s": b64(qt_s),
        "x_bin": b64(x_bin), "qb_p": b64(qb_p), "qb_s": b64(qb_s),
    },
    "st_file": b64(st_file),
    "int8": run_py_stream("int8"),
    "int6": run_py_stream("int6"),
    "passthrough": {
        "q4k_raw": b64(q4k_raw),
        "q4k_order": q4k_order,
        "q4k_perm_expected": b64(q4k_perm_expected),
        "q6k_raw": b64(q6k_raw),
    },
}))
`;

const ref = JSON.parse(execFileSync("python3", ["-c", pyScript], { encoding: "utf8" }));
const fromB64 = (s: string) => new Uint8Array(Buffer.from(s, "base64"));
const f32FromB64 = (s: string) => {
  const b = fromB64(s);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength >>> 2);
};

// 1. Direct quantization bit-for-bit checks
{
  const q8 = quantizeInt8Rows(f32FromB64(ref.direct.x_int8), 48);
  assert.equal(Buffer.compare(q8.packed, fromB64(ref.direct.q8_p)), 0, "int8 packed mismatch");
  assert.equal(
    Buffer.compare(new Uint8Array(q8.scales.buffer), fromB64(ref.direct.q8_s)),
    0,
    "int8 scales mismatch",
  );

  const q6 = quantizeInt6Rows(f32FromB64(ref.direct.x_int6), 64);
  assert.equal(Buffer.compare(q6.packed, fromB64(ref.direct.q6_p)), 0, "int6 packed mismatch");
  assert.equal(
    Buffer.compare(new Uint8Array(q6.scales.buffer), fromB64(ref.direct.q6_s)),
    0,
    "int6 scales mismatch",
  );

  const qt = quantizeTernaryRows(f32FromB64(ref.direct.x_tern), 256);
  assert.equal(Buffer.compare(qt.packed, fromB64(ref.direct.qt_p)), 0, "ternary packed mismatch");
  assert.equal(
    Buffer.compare(new Uint8Array(qt.scales.buffer), fromB64(ref.direct.qt_s)),
    0,
    "ternary scales mismatch",
  );

  const qb = quantizeBinaryRows(f32FromB64(ref.direct.x_bin), 256);
  assert.equal(Buffer.compare(qb.packed, fromB64(ref.direct.qb_p)), 0, "binary packed mismatch");
  assert.equal(
    Buffer.compare(new Uint8Array(qb.scales.buffer), fromB64(ref.direct.qb_s)),
    0,
    "binary scales mismatch",
  );
}

// 2. Full synthetic Llama checkpoint streaming conversion (int8 & int6) + mid-stream resume bit-for-bit parity
const stFile = fromB64(ref.st_file);
for (const mode of ["int8", "int6"] as const) {
  const pyRes = ref[mode];
  const pyOut = fromB64(pyRes.out);
  const steps: StreamStepSpec[] = pyRes.steps.map(
    (s: {
      name: string;
      begin: number;
      end: number;
      sourceDtype: SourceDtype;
      shape: number[];
      placement: { kind: TensorKind; offset: number; scales: number; group: number; rowLength: number };
      firstElem: number;
      rowOrder: number[] | null;
    }) => ({
      name: s.name,
      begin: s.begin,
      end: s.end,
      sourceDtype: s.sourceDtype,
      shape: s.shape,
      placement: s.placement,
      firstElem: s.firstElem,
      ...(s.rowOrder ? { rowOrder: s.rowOrder } : {}),
    }),
  );

  // Full continuous stream in 137-byte chunks
  const tsOut = new Uint8Array(pyRes.size);
  const writer = new CheckpointWriter(pyRes.header, tsOut);
  const conv = new StreamCheckpointConverter(writer, steps, { pieceBytes: 4096 });
  for (let i = 0; i < stFile.byteLength; i += 137) {
    conv.feed(stFile.subarray(i, Math.min(i + 137, stFile.byteLength)));
  }
  conv.finish();
  assert.equal(Buffer.compare(tsOut, pyOut), 0, `full ${mode} checkpoint must match Python Stream bit-for-bit`);

  // Mid-stream abort + resume at tensor boundary
  const resumedOut = new Uint8Array(pyRes.size);
  const w1 = new CheckpointWriter(pyRes.header, resumedOut);
  const c1 = new StreamCheckpointConverter(w1, steps, { pieceBytes: 2048 });
  const splitAt = Math.floor(stFile.byteLength * 0.45);
  for (let i = 0; i < splitAt; i += 113) {
    c1.feed(stFile.subarray(i, Math.min(i + 113, splitAt)));
  }
  const saved = c1.state;
  assert.ok(saved.step > 0 && saved.step < steps.length, "mid-stream boundary must be inside tensor list");

  const w2 = new CheckpointWriter(pyRes.header, resumedOut);
  const c2 = new StreamCheckpointConverter(w2, steps, { pieceBytes: 2048 });
  const resumePos = c2.resume(saved);
  for (let i = resumePos; i < stFile.byteLength; i += 199) {
    c2.feed(stFile.subarray(i, Math.min(i + 199, stFile.byteLength)));
  }
  c2.finish();
  assert.equal(Buffer.compare(resumedOut, pyOut), 0, `resumed ${mode} checkpoint must match Python Stream bit-for-bit`);
}

// 3. llama.cpp Q4_K (with rowOrder) & Q6_K (sequential) passthrough block copy in unaligned 53-byte chunks
{
  const q4kRaw = fromB64(ref.passthrough.q4k_raw);
  const q6kRaw = fromB64(ref.passthrough.q6k_raw);
  const q4kExpected = fromB64(ref.passthrough.q4k_perm_expected);
  const streamBytes = new Uint8Array(q4kRaw.byteLength + q6kRaw.byteLength);
  streamBytes.set(q4kRaw, 0);
  streamBytes.set(q6kRaw, q4kRaw.byteLength);

  const outBuf = new Uint8Array(28 + streamBytes.byteLength);
  const writer = new CheckpointWriter([256, 256, 1, 1, 1, 4, 32], outBuf);
  const steps: StreamStepSpec[] = [
    {
      name: "q4k_moved",
      begin: 0,
      end: q4kRaw.byteLength,
      sourceDtype: "Q4_K",
      shape: [4, 256],
      placement: { kind: "Q4_K", offset: 28, scales: 0, group: 256, rowLength: 256 },
      firstElem: 0,
      passthrough: true,
      rowOrder: ref.passthrough.q4k_order,
    },
    {
      name: "q6k_seq",
      begin: q4kRaw.byteLength,
      end: streamBytes.byteLength,
      sourceDtype: "Q6_K",
      shape: [3, 256],
      placement: { kind: "Q6_K", offset: 28 + q4kRaw.byteLength, scales: 0, group: 256, rowLength: 256 },
      firstElem: 0,
      passthrough: true,
    },
  ];
  const conv = new StreamCheckpointConverter(writer, steps);
  for (let i = 0; i < streamBytes.byteLength; i += 53) {
    conv.feed(streamBytes.subarray(i, Math.min(i + 53, streamBytes.byteLength)));
  }
  conv.finish();
  assert.equal(Buffer.compare(outBuf.subarray(28, 28 + q4kRaw.byteLength), q4kExpected), 0, "Q4_K permuted passthrough mismatch");
  assert.equal(
    Buffer.compare(outBuf.subarray(28 + q4kRaw.byteLength, 28 + streamBytes.byteLength), q6kRaw),
    0,
    "Q6_K sequential passthrough mismatch",
  );
}

console.log(
  `stream-writer-check: ok (int8=${ref.int8.size} B, int6=${ref.int6.size} B, ternary, binary, Q4_K/Q6_K passthrough, mid-stream resume: 0 byte diff vs Python stream.py)`,
);
