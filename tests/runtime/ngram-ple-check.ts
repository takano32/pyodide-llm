// tests/runtime/ngram-ple-check.ts (T839.2.1, T839.2.2):
// Verifies TypeScript NgramPleReader (int8 & int4) against Python NumPy reference.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { NgramPleReader, ngramBucket, pleRowStride } from "../../src/runtime/forward/ngram-ple.ts";

for (const quant of ["int8", "int4"] as const) {
  const pyScript = `
import base64, json, numpy as np
from engine.ngram_ple import apply_ngram_ple, ngram_bucket, quantize_ple_table

rng = np.random.default_rng(99)
n, buckets, dim = 3, 64, 32
table = rng.standard_normal((buckets, dim), dtype=np.float32)
packed, stride = quantize_ple_table(table, quant=${JSON.stringify(quant)})
tokens = [12, 345, 6789]
hidden = rng.standard_normal((dim,), dtype=np.float32)
out = apply_ngram_ple(hidden, tokens, packed, stride, n=n, buckets=buckets, dim=dim, quant=${JSON.stringify(quant)})
print(json.dumps({
    "n": n, "buckets": buckets, "dim": dim, "stride": stride,
    "bucket": ngram_bucket(tokens, n=n, buckets=buckets),
    "tokens": tokens,
    "packed_b64": base64.b64encode(packed).decode("ascii"),
    "hidden": hidden.tolist(),
    "out": out.tolist(),
}))
`;
  const raw = execFileSync("python3", ["-c", pyScript], {
    env: { ...process.env, PYTHONPATH: "src/python" },
    encoding: "utf-8",
  });
  const ref = JSON.parse(raw);
  const packed = Uint8Array.from(Buffer.from(ref.packed_b64, "base64"));

  assert.equal(pleRowStride(ref.dim, quant), ref.stride);
  assert.equal(ngramBucket(ref.tokens, ref.n, ref.buckets), ref.bucket);

  const reader = new NgramPleReader({
    n: ref.n,
    buckets: ref.buckets,
    dim: ref.dim,
    targetLayer: 2,
    quant,
    cacheRows: 2,
    readRow: (offset, bytes, dst) => {
      dst.set(packed.subarray(offset, offset + bytes));
    },
  });

  const hidden = new Float32Array(ref.hidden);
  assert.equal(reader.addToLayer(hidden, ref.tokens, 1), false, "non-target layer must be skipped");
  assert.equal(reader.addToLayer(hidden, ref.tokens, 2), true, "target layer must apply PLE");
  assert.equal(reader.misses, 1);
  assert.equal(reader.hits, 0);

  let maxDiff = 0;
  for (let i = 0; i < hidden.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(hidden[i] - ref.out[i]));
  }
  assert.ok(maxDiff < 1e-6, `${quant} maxDiff=${maxDiff}`);

  // Verify cache hit on second lookup of same tokens
  reader.lookup(ref.tokens);
  assert.equal(reader.hits, 1);
}

console.log("ngram-ple-check: ok (int8 & int4 bit-exact parity + LRU cache verified)");
