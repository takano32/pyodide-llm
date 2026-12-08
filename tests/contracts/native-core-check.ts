// tests/contracts/native-core-check.ts (T794.2): verifies fflate ZIP round-trip, deterministic sampler,
// and pure-TS generation loop control.
import assert from "node:assert/strict";
import { createZipArchive, extractZipArchive, runGenerationLoop, sampleNextToken } from "../../src/runtime/native-core.ts";
import { BpeTokenizer, checkTokenizerBin, parseTokenizerBin } from "../../src/runtime/tokenizer-bin.ts";
import { extractArchiveFiles, generateTokensNative, inspectZipArchive, normalizeNativeSampleParams, sampleTokenNative } from "../../src/runtime/worker/native.ts";

// 1. fflate ZIP round-trip
const payload = new TextEncoder().encode("hello pyodide-zero");
const zipped = createZipArchive({ "model/config.json": payload });
const unzipped = extractZipArchive(zipped);
assert.equal(new TextDecoder().decode(unzipped["model/config.json"]), "hello pyodide-zero");

// 2. Greedy sampler & repetition penalty
const logits = new Float32Array([0.1, 2.5, 1.9, -0.5]);
assert.equal(sampleNextToken(logits, [], { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1 }), 1);
assert.equal(sampleNextToken(logits, [1], { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 2.0 }), 2);

// 3. Deterministic seeded generation loop with stop token
const steps = runGenerationLoop(
  [1, 2],
  10,
  new Set([4]),
  (_tok, pos) => {
    const out = new Float32Array(6);
    out[Math.min(pos + 1, 4)] = 5.0;
    return out;
  },
  { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, seed: 42 },
);
assert.deepEqual(steps.map((s) => s.token), [2, 3, 4]);
assert.equal(steps[steps.length - 1].done, true);

// 4. T806.2: verify worker/native.ts bridge (ZIP inspection, sampling normalization, native generation loop)
const inspected = await inspectZipArchive(zipped);
assert.deepEqual(inspected, ["model/config.json"]);
assert.equal(await inspectZipArchive(new Uint8Array([1, 2])), undefined);
const extracted = await extractArchiveFiles(zipped);
assert.equal(new TextDecoder().decode(extracted["model/config.json"]), "hello pyodide-zero");
const normParams = normalizeNativeSampleParams({ temperature: 0, topp: 0.9, top_k: 40, repetition_penalty: 1.1, seed: 42 });
assert.deepEqual(normParams, { temperature: 0, topP: 0.9, topK: 40, repetitionPenalty: 1.1, seed: 42 });
assert.equal(await sampleTokenNative(logits, [], { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1 }), 1);
const nativeSteps = await generateTokensNative(
  [1, 2],
  10,
  new Set([4]),
  (_tok, pos) => {
    const out = new Float32Array(6);
    out[Math.min(pos + 1, 4)] = 5.0;
    return out;
  },
  { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, seed: 42 },
);
assert.deepEqual(nativeSteps.map((s) => s.token), [2, 3, 4]);


// 6. Pure-TS tokenizer.bin parser & validator (T872.1.2)
{
  const makeTok = (count: number, charsmap?: Uint8Array) => {
    const baseLen = 4 + count * 9;
    const extra = charsmap ? 8 + 4 + charsmap.byteLength : 0;
    const out = new Uint8Array(baseLen + extra);
    const view = new DataView(out.buffer);
    view.setInt32(0, 1, true);
    for (let i = 0; i < count; i++) {
      const at = 4 + i * 9;
      view.setFloat32(at, -i * 0.5, true);
      view.setInt32(at + 4, 1, true);
      out[at + 8] = 97 + (i % 26);
    }
    if (charsmap) {
      out.set(new TextEncoder().encode("charsmap"), baseLen);
      view.setUint32(baseLen + 8, charsmap.byteLength, true);
      out.set(charsmap, baseLen + 12);
    }
    return out;
  };
  const header = [64, 128, 2, 4, 4, 16, 256];
  const valid = makeTok(16);
  checkTokenizerBin(valid, header);
  const parsed = parseTokenizerBin(valid, 16);
  assert.equal(parsed.maxTokenLength, 1);
  assert.equal(parsed.pieces.length, 16);
  assert.equal(parsed.charsmap, null);

  // With SentencePiece precompiled charsmap trailer
  const withMap = makeTok(16, new Uint8Array([1, 2, 3, 4]));
  checkTokenizerBin(withMap, [64, 128, 2, 4, 4, -16, 256]);
  assert.deepEqual([...parseTokenizerBin(withMap, 16).charsmap!], [1, 2, 3, 4]);

  // Mismatched vocab size
  assert.throws(() => checkTokenizerBin(makeTok(12), header), /holds 12 pieces, but the checkpoint has a vocabulary of 16/);
  // Truncated / garbage bytes
  assert.throws(() => checkTokenizerBin(valid.subarray(0, valid.byteLength - 1), header), /not a llama2\.c tokenizer\.bin/);
  assert.throws(() => checkTokenizerBin(new Uint8Array(4), header), /not a llama2\.c tokenizer\.bin/);
}


// 7. Pure-TS BpeTokenizer encode/decode + byte fallback parity (T872.2.1)
{
  const piecesSpec: Array<[number, string]> = [
    [0, "<unk>"],
    [0, "<s>"],
    [0, "</s>"],
    [-1.0, " "],
    [-1.0, "h"],
    [-1.0, "e"],
    [-1.0, "l"],
    [-1.0, "o"],
    [-0.2, "he"],
    [-0.1, "ll"],
    [-0.05, "llo"],
    [-0.01, " hello"],
    [-0.3, " h"],
    [-0.25, " he"],
    [-5.0, "<0xE3>"],
    [-5.0, "<0x81>"],
    [-5.0, "<0x82>"],
  ];
  const enc = new TextEncoder();
  const encodedPieces = piecesSpec.map(([s, t]) => [s, enc.encode(t)] as const);
  const totalBytes = 4 + encodedPieces.reduce((acc, [, b]) => acc + 8 + b.length, 0);
  const bin = new Uint8Array(totalBytes);
  const view = new DataView(bin.buffer);
  view.setInt32(0, 6, true);
  let at = 4;
  for (const [score, bytes] of encodedPieces) {
    view.setFloat32(at, score, true);
    view.setInt32(at + 4, bytes.length, true);
    bin.set(bytes, at + 8);
    at += 8 + bytes.length;
  }
  const tok = new BpeTokenizer(bin, piecesSpec.length);
  const ids = tok.encode("hello");
  assert.deepEqual(ids, [11], "BPE merges ' hello' into highest-scoring token 11");
  assert.equal(tok.decodeText(ids, 1), "hello", "leading dummy space stripped after BOS");
  // Multi-byte UTF-8 ("あ" = E3 81 82) falls back to <0xE3><0x81><0x82>
  const jpIds = tok.encode("あ");
  assert.deepEqual(jpIds, [3, 14, 15, 16]);
  assert.equal(tok.decodeText(jpIds, 1), "あ");
}

console.log("native-core-check: ok (fflate ZIP + deterministic sampler + generation loop + worker bridge verified)");
