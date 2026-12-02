// tests/contracts/ssot-check.ts (T792.3): verifies 3-language SSOT generated artifacts
// (schema/generated/packings.{ts,py,as}) against runtime and Python facts.
import assert from "node:assert/strict";
import { PACKINGS, SUPERBLOCK_PACKINGS, NATIVE_PACKINGS } from "../../schema/generated/packings.ts";
import { BLOCK_PACKINGS } from "../../src/runtime/shaders/common.ts";
import { PYTHON_BLOCKS } from "../../src/runtime/built/facts/blocks.ts";

assert.equal(NATIVE_PACKINGS.length, 4);
assert.equal(SUPERBLOCK_PACKINGS.length, 13);
assert.equal(new Set(BLOCK_PACKINGS).size, SUPERBLOCK_PACKINGS.length);
for (const name of SUPERBLOCK_PACKINGS) {
  assert.ok(BLOCK_PACKINGS.includes(name), `BLOCK_PACKINGS missing ${name}`);
  const [ggml, bytes] = PYTHON_BLOCKS[name];
  assert.equal(PACKINGS[name].ggmlType, ggml, `${name} ggmlType mismatch`);
  assert.equal(PACKINGS[name].bytesPerBlock, bytes, `${name} bytesPerBlock mismatch`);
}
console.log(`ssot-check: ok (${NATIVE_PACKINGS.length} native + ${SUPERBLOCK_PACKINGS.length} superblock packings verified across TS & Python facts)`);
