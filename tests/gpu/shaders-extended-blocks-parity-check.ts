// tests/gpu/shaders-extended-blocks-parity-check.ts (T3131):
// Bit-for-bit parity check between src/runtime/shaders/superblocks.ts EXTENDED_BLOCKS
// (TQ1_0, TQ2_0, Q8_1, Q8_K) and Python reference decoders in
// src/python/convert/superblocks.py (WIDENED) and src/python/convert/readers.py (SOURCES["Q8_1"]).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { EXTENDED_BLOCKS } from "../../src/runtime/shaders/superblocks.ts";
import type { ExtendedBlockName } from "../../src/runtime/shaders/superblocks.ts";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

const EXPECTED: Record<ExtendedBlockName, { bytes: number; values: number }> = {
  TQ1_0: { bytes: 54, values: 256 },
  TQ2_0: { bytes: 66, values: 256 },
  Q8_1: { bytes: 36, values: 32 },
  Q8_K: { bytes: 292, values: 256 },
};

const names = Object.keys(EXTENDED_BLOCKS) as ExtendedBlockName[];
assert.deepEqual(names.sort(), Object.keys(EXPECTED).sort());

const buildFixtures = (name: ExtendedBlockName): Uint8Array => {
  const { bytes } = EXPECTED[name];
  const nBlocks = 4;
  const buf = new Uint8Array(bytes * nBlocks);

  // Block 0: all zeros
  // Block 1: all 0..255 sweep with scale = 1.0 (0x3c00)
  for (let i = 0; i < bytes; i++) buf[bytes + i] = i & 0xff;
  EXTENDED_BLOCKS[name].scale(buf, bytes, 0x3c00);

  // Block 2: negative scale -0.25 (0xb400) with pseudo-random payload
  let seed = 3131 + name.charCodeAt(0) * 17 + name.charCodeAt(2) * 31;
  const nextByte = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 24) & 0xff;
  };
  for (let i = 0; i < bytes; i++) buf[2 * bytes + i] = nextByte();
  EXTENDED_BLOCKS[name].scale(buf, 2 * bytes, 0xb400);

  // Block 3: negative-zero scale (0x8000) or non-trivial f32 scale for Q8_K
  for (let i = 0; i < bytes; i++) buf[3 * bytes + i] = (255 - i) & 0xff;
  if (name === "Q8_K") {
    const view = new DataView(buf.buffer, buf.byteOffset + 3 * bytes, 4);
    view.setFloat32(0, -0.00390625, true);
  } else {
    EXTENDED_BLOCKS[name].scale(buf, 3 * bytes, 0x8000);
  }

  return buf;
};

const fixtures: Record<string, string> = {};
for (const name of names) {
  const spec = EXTENDED_BLOCKS[name];
  assert.equal(spec.bytes, EXPECTED[name].bytes, `${name}: unexpected bytes`);
  assert.equal(spec.values, EXPECTED[name].values, `${name}: unexpected values`);
  assert.ok(spec.code.includes("fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32>"), `${name}: missing blk_values`);
  assert.ok(spec.code.includes("fn blk_scales(block: u32, g: u32) -> vec4<f32>"), `${name}: missing blk_scales`);
  assert.ok(!spec.code.includes("enable f16") && !spec.helpers.includes("enable f16"), `${name}: must not require enable f16`);

  // 0-block decode
  assert.equal(spec.weights(new Uint8Array(0)).length, 0, `${name}: 0 blocks must return empty Float32Array`);

  // Truncated / misaligned guards
  assert.throws(() => spec.weights(new Uint8Array(spec.bytes - 1)), /multiple of/, `${name}: truncated must throw`);
  assert.throws(() => spec.weights(new Uint8Array(spec.bytes + 1)), /multiple of/, `${name}: misaligned must throw`);

  fixtures[name] = Buffer.from(buildFixtures(name)).toString("base64");
}

const pyScript = `
import base64, json, sys
sys.path.insert(0, ${JSON.stringify(resolve(ROOT, "src/python"))})
from convert.superblocks import WIDENED
from convert.readers import SOURCES

payload = json.loads(sys.stdin.read())
out = {}
for name, b64 in payload.items():
    raw = base64.b64decode(b64)
    if name in WIDENED:
        arr = WIDENED[name][2](raw)
    else:
        arr = SOURCES[name].read(raw)
    out[name] = base64.b64encode(arr.astype("<f4", copy=False).tobytes()).decode("ascii")
print(json.dumps(out))
`;

const pyOutput = execFileSync("python3", ["-c", pyScript], {
  input: JSON.stringify(fixtures),
  encoding: "utf-8",
});
const expectedMap = JSON.parse(pyOutput) as Record<ExtendedBlockName, string>;

for (const name of names) {
  const raw = new Uint8Array(Buffer.from(fixtures[name], "base64"));
  const actual = EXTENDED_BLOCKS[name].weights(raw);
  const pyBytes = Buffer.from(expectedMap[name], "base64");
  const expected = new Float32Array(pyBytes.buffer, pyBytes.byteOffset, pyBytes.byteLength / 4);
  assert.equal(actual.length, expected.length, `${name}: decoded length mismatch`);
  const actualBits = new Uint32Array(actual.buffer, actual.byteOffset, actual.length);
  const expectedBits = new Uint32Array(expected.buffer, expected.byteOffset, expected.length);
  for (let i = 0; i < actual.length; i++) {
    if (actualBits[i] !== expectedBits[i]) {
      assert.fail(
        `${name}[${i}] mismatch: TS=${actual[i]} (0x${actualBits[i].toString(16).padStart(8, "0")}) ` +
          `vs Python=${expected[i]} (0x${expectedBits[i].toString(16).padStart(8, "0")})`,
      );
    }
  }
}

console.log(
  "shaders-extended-blocks-parity-check: ok (TQ1_0, TQ2_0, Q8_1, Q8_K bit-for-bit parity with Python + WGSL/guards)",
);
