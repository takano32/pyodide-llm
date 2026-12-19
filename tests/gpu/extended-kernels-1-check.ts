// tests/gpu/extended-kernels-1-check.ts (T3087):
// Contract and numerical parity check between src/runtime/shaders/extended-kernels-1.ts
// and src/python/engine/gpu_extended_shaders.py for:
// - depthwise_causal_conv1d
// - wkv7_step
// - bitnet_ternary_dequant_dot
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  EXTENDED_KERNELS_1,
  EXTENDED_KERNELS_1_CATALOG,
  bitnetTernaryDequantDotParams,
  bitnetTernaryDequantDotWgsl,
  depthwiseCausalConv1dParams,
  depthwiseCausalConv1dWgsl,
  dispatchGroups,
  packBitnetTernary2bit,
  refBitnetTernaryDequantDot,
  refDepthwiseCausalConv1d,
  refWkv7Step,
  wkv7StepParams,
  wkv7StepWgsl,
} from "../../src/runtime/shaders/extended-kernels-1.ts";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const PY_PATH = resolve(ROOT, "src/python");

function assertAllClose(actual: Float32Array, expected: readonly number[], atol: number, label: string): void {
  assert.equal(actual.length, expected.length, `${label}: length mismatch`);
  for (let i = 0; i < actual.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    assert.ok(
      Number.isFinite(actual[i]) && diff <= atol,
      `${label}[${i}] mismatch: TS=${actual[i]} vs Python=${expected[i]} (diff=${diff}, atol=${atol})`,
    );
  }
}

function makeRng(seedStart: number): () => number {
  let seed = seedStart >>> 0;
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x1_0000_0000;
  };
}

function randF32(rng: () => number, length: number, lo = -1.5, hi = 1.5): Float32Array {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = Math.fround(lo + (hi - lo) * rng());
  }
  return out;
}

const rng = makeRng(3087);

// 1. Catalog / uniform packer / dispatch / guard checks
assert.equal(EXTENDED_KERNELS_1_CATALOG.length, 3);
assert.equal(EXTENDED_KERNELS_1.depthwise_causal_conv1d.wgsl(), depthwiseCausalConv1dWgsl());
assert.equal(EXTENDED_KERNELS_1.wkv7_step.wgsl(), wkv7StepWgsl());
assert.equal(EXTENDED_KERNELS_1.bitnet_ternary_dequant_dot.wgsl(), bitnetTernaryDequantDotWgsl());

assert.deepEqual(dispatchGroups(EXTENDED_KERNELS_1.depthwise_causal_conv1d, 1), [1, 1, 1]);
assert.deepEqual(dispatchGroups(EXTENDED_KERNELS_1.depthwise_causal_conv1d, 64), [1, 1, 1]);
assert.deepEqual(dispatchGroups(EXTENDED_KERNELS_1.depthwise_causal_conv1d, 65, 2, 3), [2, 2, 3]);
assert.throws(() => dispatchGroups(EXTENDED_KERNELS_1.wkv7_step, 0), RangeError);

const convParams = depthwiseCausalConv1dParams(7, 5, 4, { hasBias: true, applySilu: true });
assert.deepEqual(Array.from(convParams), [7, 5, 4, 3]);
assert.equal(convParams.byteLength, 16);

const convParamsPlain = depthwiseCausalConv1dParams(3, 2, 1);
assert.deepEqual(Array.from(convParamsPlain), [3, 2, 1, 0]);
assert.throws(() => depthwiseCausalConv1dParams(0, 2, 1), RangeError);

const wkvParams = wkv7StepParams(4, 16);
assert.deepEqual(Array.from(wkvParams), [4, 16, 0, 0]);
assert.equal(wkvParams.byteLength, 16);
assert.throws(() => wkv7StepParams(4, -1), RangeError);

const bitnetParamsBytes = bitnetTernaryDequantDotParams(37, 0.25);
assert.equal(bitnetParamsBytes.byteLength, 16);
const bitnetView = new DataView(bitnetParamsBytes.buffer);
assert.equal(bitnetView.getUint32(0, true), 37);
assert.equal(bitnetView.getFloat32(4, true), 0.25);
assert.equal(bitnetView.getUint32(8, true), 0);
assert.equal(bitnetView.getUint32(12, true), 0);
assert.throws(() => bitnetTernaryDequantDotParams(4, Number.NaN), RangeError);

// 2. Build deterministic test fixtures for numerical parity
const convSeqLen = 7;
const convChannels = 5;
const convKernelSize = 4;
const convX = randF32(rng, convSeqLen * convChannels);
const convW = randF32(rng, convChannels * convKernelSize);
const convBias = randF32(rng, convChannels);

const wkvHeads = 3;
const wkvDim = 8;
const wkvState = randF32(rng, wkvHeads * wkvDim * wkvDim, -0.5, 0.5);
const wkvW = randF32(rng, wkvHeads * wkvDim, 0.1, 0.99);
const wkvKk = randF32(rng, wkvHeads * wkvDim, -0.6, 0.6);
const wkvA = randF32(rng, wkvHeads * wkvDim, -0.5, 0.5);
const wkvV = randF32(rng, wkvHeads * wkvDim, -1.0, 1.0);
const wkvKTilde = randF32(rng, wkvHeads * wkvDim, -0.8, 0.8);
const wkvR = randF32(rng, wkvHeads * wkvDim, -1.0, 1.0);

const ternaryValues: number[] = [];
for (let i = 0; i < 37; i++) {
  const r = i % 3;
  ternaryValues.push(r === 0 ? -1 : r === 1 ? 0 : 1);
}
const bitnetPacked = packBitnetTernary2bit(ternaryValues);
const bitnetX = randF32(rng, ternaryValues.length, -2.0, 2.0);
const bitnetScale = Math.fround(0.375);

// Invalid ternary value guard
assert.throws(() => packBitnetTernary2bit([0, 2, -1]), RangeError);
// Empty ternary input
assert.equal(packBitnetTernary2bit([]).length, 0);
assert.equal(refBitnetTernaryDequantDot(new Uint32Array(0), new Float32Array(0), 1.5), 0);

// 3. Call Python reference module for metadata, WGSL structure/equality, and numerical outputs
const pyInput = {
  kernels: EXTENDED_KERNELS_1_CATALOG.map((spec) => ({
    name: spec.name,
    family: spec.family,
    entryPoint: spec.entryPoint,
    workgroupSize: [...spec.workgroupSize],
    layoutSignature: spec.layoutSignature,
    fallbackStatus: spec.fallbackStatus,
    description: spec.description,
    bindings: spec.bindings.map((b) => ({ binding: b.binding, bufferType: b.bufferType })),
    wgsl: spec.wgsl(),
  })),
  conv: {
    seqLen: convSeqLen,
    channels: convChannels,
    kernelSize: convKernelSize,
    x: Array.from(convX),
    weight: Array.from(convW),
    bias: Array.from(convBias),
  },
  wkv7: {
    nHeads: wkvHeads,
    headDim: wkvDim,
    state: Array.from(wkvState),
    w: Array.from(wkvW),
    kk: Array.from(wkvKk),
    aVec: Array.from(wkvA),
    v: Array.from(wkvV),
    kTilde: Array.from(wkvKTilde),
    r: Array.from(wkvR),
  },
  bitnet: {
    values: ternaryValues,
    x: Array.from(bitnetX),
    scale: bitnetScale,
  },
};

const pyScript = `
import json, sys
import numpy as np
sys.path.insert(0, ${JSON.stringify(PY_PATH)})
sys.path.insert(0, ${JSON.stringify(resolve(ROOT, "scripts"))})
from build_wgsl import minify_wgsl
from engine.gpu_extended_shaders import (
    EXTENDED_SHADERS_BY_NAME,
    extended_shader_registry_json,
    pack_bitnet_ternary_2bit,
    ref_bitnet_ternary_dequant_dot,
    ref_depthwise_causal_conv1d,
    ref_wkv7_step,
    validate_wgsl_structure,
)

data = json.loads(sys.stdin.read())
py_meta_by_name = {item["name"]: item for item in extended_shader_registry_json()}

for item in data["kernels"]:
    name = item["name"]
    spec = EXTENDED_SHADERS_BY_NAME[name]
    assert item["wgsl"] == minify_wgsl(spec.wgsl), f"{name}: WGSL text mismatch"
    validate_wgsl_structure(item["wgsl"], expected_entry_point=item["entryPoint"])
    meta_without_wgsl = {k: v for k, v in item.items() if k != "wgsl"}
    assert meta_without_wgsl == py_meta_by_name[name], (
        f"{name}: metadata mismatch: {meta_without_wgsl} vs {py_meta_by_name[name]}"
    )

conv = data["conv"]
cx = np.asarray(conv["x"], dtype=np.float32).reshape(conv["seqLen"], conv["channels"])
cw = np.asarray(conv["weight"], dtype=np.float32).reshape(conv["channels"], conv["kernelSize"])
cb = np.asarray(conv["bias"], dtype=np.float32)

conv_plain = ref_depthwise_causal_conv1d(cx, cw, None, apply_silu=False)
conv_bias_silu = ref_depthwise_causal_conv1d(cx, cw, cb, apply_silu=True)

wkv = data["wkv7"]
h, d = wkv["nHeads"], wkv["headDim"]
ws = np.asarray(wkv["state"], dtype=np.float32).reshape(h, d, d)
ww = np.asarray(wkv["w"], dtype=np.float32).reshape(h, d)
wkk = np.asarray(wkv["kk"], dtype=np.float32).reshape(h, d)
wa = np.asarray(wkv["aVec"], dtype=np.float32).reshape(h, d)
wv = np.asarray(wkv["v"], dtype=np.float32).reshape(h, d)
wkt = np.asarray(wkv["kTilde"], dtype=np.float32).reshape(h, d)
wr = np.asarray(wkv["r"], dtype=np.float32).reshape(h, d)
next_s, wy = ref_wkv7_step(ws, ww, wkk, wa, wv, wkt, wr)

bn = data["bitnet"]
packed = pack_bitnet_ternary_2bit(bn["values"])
bn_x = np.asarray(bn["x"], dtype=np.float32)
bn_dot_full = ref_bitnet_ternary_dequant_dot(packed, bn_x, scale=bn["scale"])
bn_dot_partial = ref_bitnet_ternary_dequant_dot(packed, bn_x, scale=bn["scale"], num_elems=19)

print(json.dumps({
    "convPlain": conv_plain.reshape(-1).tolist(),
    "convBiasSilu": conv_bias_silu.reshape(-1).tolist(),
    "wkvNextState": next_s.reshape(-1).tolist(),
    "wkvY": wy.reshape(-1).tolist(),
    "bitnetPacked": packed.tolist(),
    "bitnetDotFull": bn_dot_full,
    "bitnetDotPartial": bn_dot_partial,
}))
`;

interface PyResult {
  convPlain: number[];
  convBiasSilu: number[];
  wkvNextState: number[];
  wkvY: number[];
  bitnetPacked: number[];
  bitnetDotFull: number;
  bitnetDotPartial: number;
}

const pyRaw = execFileSync("python3", ["-c", pyScript], {
  input: JSON.stringify(pyInput),
  encoding: "utf-8",
});
const py = JSON.parse(pyRaw) as PyResult;

// 4. Verify numerical parity
const tsConvPlain = refDepthwiseCausalConv1d(convX, convW, convSeqLen, convChannels, convKernelSize);
assertAllClose(tsConvPlain, py.convPlain, 1e-6, "depthwise_causal_conv1d(plain)");

const tsConvBiasSilu = refDepthwiseCausalConv1d(convX, convW, convSeqLen, convChannels, convKernelSize, {
  bias: convBias,
  applySilu: true,
});
assertAllClose(tsConvBiasSilu, py.convBiasSilu, 1e-6, "depthwise_causal_conv1d(bias+silu)");

const wkvStateCopy = new Float32Array(wkvState);
const tsWkv = refWkv7Step(wkvState, wkvW, wkvKk, wkvA, wkvV, wkvKTilde, wkvR, wkvHeads, wkvDim);
assert.deepEqual(wkvState, wkvStateCopy, "refWkv7Step must not mutate input state");
assertAllClose(tsWkv.state, py.wkvNextState, 1e-6, "wkv7_step.state");
assertAllClose(tsWkv.y, py.wkvY, 1e-6, "wkv7_step.y");

assert.deepEqual(Array.from(bitnetPacked), py.bitnetPacked, "packBitnetTernary2bit exact uint32 parity");
const tsBitnetFull = refBitnetTernaryDequantDot(bitnetPacked, bitnetX, bitnetScale);
const tsBitnetPartial = refBitnetTernaryDequantDot(bitnetPacked, bitnetX, bitnetScale, 19);
assert.ok(
  Math.abs(tsBitnetFull - py.bitnetDotFull) <= 1e-5,
  `bitnet_ternary_dequant_dot(full) mismatch: TS=${tsBitnetFull} vs Python=${py.bitnetDotFull}`,
);
assert.ok(
  Math.abs(tsBitnetPartial - py.bitnetDotPartial) <= 1e-5,
  `bitnet_ternary_dequant_dot(partial) mismatch: TS=${tsBitnetPartial} vs Python=${py.bitnetDotPartial}`,
);

// Verify code 3 decodes as 0.0 (padding/reserved)
const reservedPacked = new Uint32Array([0b11_10_01_00]);
const reservedX = new Float32Array([2.0, 3.0, 5.0, 7.0]);
assert.equal(refBitnetTernaryDequantDot(reservedPacked, reservedX, 1.0), 3.0);

console.log(
  "extended-kernels-1-check: ok (WGSL/metadata parity + depthwise_causal_conv1d, wkv7_step, bitnet_ternary_dequant_dot)",
);
