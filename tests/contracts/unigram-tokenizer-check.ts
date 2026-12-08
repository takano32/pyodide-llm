// tests/contracts/unigram-tokenizer-check.ts (T889.2.2): 100% Python parity tests for
// src/runtime/tokenizer-unigram.ts (Charsmap, UnigramTokenizer [3 models incl. PLaMo], SparkClasses,
// TekkenClasses, GptFourClasses) against Python engine/pretokenize.py and engine/tokenizer.py.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { canBootNativeLlama } from "../../src/runtime/native-llama.ts";
import { ByteBpeTokenizer, pretokenizeByteBpe } from "../../src/runtime/tokenizer-bytebpe.ts";
import { Charsmap, UnigramTokenizer, pretokenizeExtended } from "../../src/runtime/tokenizer-unigram.ts";

const pyScript = `
import base64, json, struct, sys
sys.path.insert(0, "src/python")
from engine.pretokenize import Charsmap, pretokenize, byte_chars
from engine.tokenizer import Tokenizer

def make_tok_bin(pieces_scores: list[tuple[bytes, float]], charsmap: bytes | None = None) -> bytes:
    max_len = max((len(p) for p, _ in pieces_scores), default=1)
    buf = bytearray(struct.pack("<i", max_len))
    for piece, score in pieces_scores:
        buf += struct.pack("<fi", float(score), len(piece)) + piece
    if charsmap is not None:
        buf += b"charsmap" + struct.pack("<I", len(charsmap)) + charsmap
    return bytes(buf)

# Build a real Darts-clone double-array Charsmap mapping:
#   "Ａ" (EF BC A1) -> "A"
#   "ﬁ" (EF AC 81) -> "fi"
#   "　" (E3 80 80) -> " "
def build_darts_charsmap(mappings: list[tuple[bytes, bytes]]) -> bytes:
    # Simple Darts-clone layout: root at unit[0] with offset=1 -> root_pos=1.
    # For each key, place unique prefix chain without collisions using distinct offsets.
    texts = bytearray()
    offsets = {}
    for _, v in mappings:
        offsets[v] = len(texts)
        texts += v + b"\\x00"

    # Build trie
    trie = {}
    for k, v in mappings:
        node = trie
        for b in k:
            node = node.setdefault(b, {})
        node["__val__"] = offsets[v]

    # Allocate double array slots cleanly
    units = [0] * 4096
    next_free = 1
    def alloc_block(children_keys: list[int]) -> int:
        nonlocal next_free
        base = next_free
        while True:
            if all((base ^ k) < len(units) and units[base ^ k] == 0 for k in children_keys):
                for k in children_keys:
                    units[base ^ k] = 1  # reserve
                next_free = max(next_free, base + 1)
                return base
            base += 1

    def encode_node(node: dict, unit_idx: int, label: int | None):
        keys = sorted(k for k in node.keys() if k != "__val__")
        has_val = "__val__" in node
        if not keys and has_val:
            # leaf unit at unit_idx ^ offset -> value
            val_off = alloc_block([0])
            units[val_off] = 0x80000000 | node["__val__"]
            off = unit_idx ^ val_off
            units[unit_idx] = (off << 10) | 0x100 | (label or 0)
            return
        # Allocate children + optional leaf
        req = ([0] if has_val else []) + keys
        child_base = alloc_block(req)
        off = unit_idx ^ child_base
        units[unit_idx] = (off << 10) | (0x100 if has_val else 0) | (label or 0)
        if has_val:
            units[child_base] = 0x80000000 | node["__val__"]
        for k in keys:
            encode_node(node[k], child_base ^ k, k)

    encode_node(trie, 0, None)
    used = max(i for i, u in enumerate(units) if u != 0) + 1
    da = b"".join(struct.pack("<I", u) for u in units[:used])
    return struct.pack("<I", len(da)) + da + bytes(texts)

cmap_blob = build_darts_charsmap([
    ("Ａ".encode("utf-8"), b"A"),
    ("ﬁ".encode("utf-8"), b"fi"),
    ("　".encode("utf-8"), b" "),
])
py_cmap = Charsmap(cmap_blob)
cmap_samples = [
    "ＡＢＣ ﬁle　テスト!",
    "plain ascii without changes",
    "ﬁﬁ　Ａ🚀",
]
cmap_out = [py_cmap.replaced(s) for s in cmap_samples]

# Build 3 Unigram/PLaMo models:
# Model 1: SentencePiece Unigram with charsmap + byte fallback (<0xXX>)
vocab_u1 = [
    (b"<unk>", 0.0), (b"<s>", 0.0), (b"</s>", 0.0),
    *[(f"<0x{b:02X}>".encode("ascii"), -1e9) for b in range(256)],
    (b" ", -2.0), (b" A", -1.5), (b" file", -1.2), (b"fi", -1.8), (b"le", -1.9),
    (" テスト".encode("utf-8"), -1.1),
    (b"A", -2.5), (b"B", -2.5), (b"C", -2.5), (b"!", -2.1),
]
bin_u1 = make_tok_bin(vocab_u1, charsmap=cmap_blob)
tok_u1 = Tokenizer(bin_u1, len(vocab_u1), kind="unigram", collapse=True)

# Model 2: SentencePiece Unigram with unknown=0 (collapsing unknown runs) + prefixed="never"
vocab_u2 = [
    (b"<unk>", 0.0), (b"<s>", 0.0), (b"</s>", 0.0),
    (b"hello", -1.0), (b" ", -1.5), (b"world", -1.2), (b"he", -2.5), (b"llo", -2.6),
]
bin_u2 = make_tok_bin(vocab_u2)
tok_u2 = Tokenizer(bin_u2, len(vocab_u2), kind="unigram", unknown=0, prefixed="never")

# Model 3: PLaMo-style Unigram with integer 1e4 Viterbi + PLAMO_SPECIAL + breaks (spaces/repeats) + literal
vocab_p3 = [
    (b"<unk>", 0.0), (b"<s>", 0.0), (b"</s>", 0.0),
    *[(f"<0x{b:02X}>".encode("ascii"), -1e9) for b in range(256)],
    (b"<|plamo:tag|>", -0.1), (b"<|plamo:msg|>", -0.1),
    (b"hello", -1.2345), (b" ", -2.0), (b"a", -3.0), (b"aa", -2.5),
    ("日本語".encode("utf-8"), -1.1111),
]
bin_p3 = make_tok_bin(vocab_p3)
tok_p3 = Tokenizer(bin_p3, len(vocab_p3), kind="plamo", breaks={"spaces": 3, "repeats": 4})

u1_texts = ["Ａ　ﬁle!", "  テスト  🚀 ", "ABC!"]
u2_texts = ["hello world", "hello XYZ world"]
p3_texts = ["hello<|plamo:tag|>日本語", "aaaa   hello"]

u1_res = [(t, tok_u1.encode(t), [tok_u1.decode(1 if i == 0 else tok_u1.encode(t)[i - 1], tok).decode("utf-8", "replace") for i, tok in enumerate(tok_u1.encode(t))]) for t in u1_texts]
u2_res = [(t, tok_u2.encode(t)) for t in u2_texts]
p3_res = [(t, tok_p3.encode(t), tok_p3.encode(t, literal=True)) for t in p3_texts]

# Pretokenizer + ByteBpe parity for spark2_5, tekken, gpt4o
corpus = [
    "Hello, world! It's 12345 tests.",
    "日本語とEnglishの混在、2026年12月！🚀",
    "UPPERlower CamelCase /path/to/file\\n\\n  trailing  ",
    "I'm sure we'll see they've done it &amp; more!",
]
pre_res = {
    mode: [pretokenize(s, mode) for s in corpus]
    for mode in ("spark2_5", "tekken", "gpt4o")
}

# Build tiny ByteBpe vocab with merges for tekken & gpt4o
bc = byte_chars()
bpe_vocab = []
for b in range(256):
    bpe_vocab.append((bc[b].encode("utf-8"), -100.0 - b))
for idx, merged in enumerate([b"He", b"ll", b"lo", b"Hello", b"It", b"'s", b"20", b"26", b"\\xc4\\xa0world"]):
    bpe_vocab.append((merged, -1.0 - idx))
bin_bpe = make_tok_bin(bpe_vocab)
bpe_tekken = Tokenizer(bin_bpe, len(bpe_vocab), kind="bytebpe", pretokenizer="tekken", ignore_merges=True)
bpe_gpt4o = Tokenizer(bin_bpe, len(bpe_vocab), kind="bytebpe", pretokenizer="gpt4o", ignore_merges=False)

bpe_res = {
    "tekken": [bpe_tekken.encode(s) for s in corpus],
    "gpt4o": [bpe_gpt4o.encode(s) for s in corpus],
}

def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")

print(json.dumps({
    "cmap_blob": b64(cmap_blob),
    "cmap_samples": cmap_samples,
    "cmap_out": cmap_out,
    "bin_u1": b64(bin_u1), "len_u1": len(vocab_u1), "u1_res": u1_res,
    "bin_u2": b64(bin_u2), "len_u2": len(vocab_u2), "u2_res": u2_res,
    "bin_p3": b64(bin_p3), "len_p3": len(vocab_p3), "p3_res": p3_res,
    "corpus": corpus,
    "pre_res": pre_res,
    "bin_bpe": b64(bin_bpe), "len_bpe": len(bpe_vocab), "bpe_res": bpe_res,
}))
`;

const ref = JSON.parse(execFileSync("python3", ["-c", pyScript], { encoding: "utf8" }));
const fromB64 = (s: string) => new Uint8Array(Buffer.from(s, "base64"));

// 1. Charsmap parity
const tsCmap = new Charsmap(fromB64(ref.cmap_blob));
for (let i = 0; i < ref.cmap_samples.length; i++) {
  assert.equal(tsCmap.replaced(ref.cmap_samples[i]), ref.cmap_out[i], `Charsmap mismatch at ${i}`);
}

// 2. Unigram Model 1 (Charsmap + collapse + byte fallback)
const u1 = new UnigramTokenizer(fromB64(ref.bin_u1), ref.len_u1, { kind: "unigram", collapse: true });
for (const [text, expectedIds] of ref.u1_res) {
  assert.deepEqual(u1.encode(text), expectedIds, `u1 encode mismatch for ${text}`);
}

// 3. Unigram Model 2 (unknown collapsing + prefixed="never")
const u2 = new UnigramTokenizer(fromB64(ref.bin_u2), ref.len_u2, { kind: "unigram", unknown: 0, prefixed: "never" });
for (const [text, expectedIds] of ref.u2_res) {
  assert.deepEqual(u2.encode(text), expectedIds, `u2 encode mismatch for ${text}`);
}

// 4. PLaMo Model 3 (integer 1e4 Viterbi + special cuts + breaks + literal)
const p3 = new UnigramTokenizer(fromB64(ref.bin_p3), ref.len_p3, { kind: "plamo", spaces: 3, repeats: 4 });
for (const [text, expectedNorm, expectedLit] of ref.p3_res) {
  assert.deepEqual(p3.encode(text), expectedNorm, `p3 normal encode mismatch for ${text}`);
  assert.deepEqual(p3.encode(text, { literal: true }), expectedLit, `p3 literal encode mismatch for ${text}`);
}

// 5. SparkClasses / TekkenClasses / GptFourClasses pretokenization + ByteBpeTokenizer parity
for (const mode of ["spark2_5", "tekken", "gpt4o"] as const) {
  for (let i = 0; i < ref.corpus.length; i++) {
    assert.deepEqual(
      pretokenizeExtended(ref.corpus[i], mode),
      ref.pre_res[mode][i],
      `pretokenizeExtended(${mode}) mismatch on sample ${i}`,
    );
    assert.deepEqual(
      pretokenizeByteBpe(ref.corpus[i], mode),
      ref.pre_res[mode][i],
      `pretokenizeByteBpe(${mode}) mismatch on sample ${i}`,
    );
  }
}

const bpeBin = fromB64(ref.bin_bpe);
const tsTekken = new ByteBpeTokenizer(bpeBin, ref.len_bpe, { pretokenizer: "tekken", ignoreMerges: true });
const tsGpt4o = new ByteBpeTokenizer(bpeBin, ref.len_bpe, { pretokenizer: "gpt4o", ignoreMerges: false });
for (let i = 0; i < ref.corpus.length; i++) {
  assert.deepEqual(tsTekken.encode(ref.corpus[i]), ref.bpe_res.tekken[i], `ByteBpe tekken mismatch at ${i}`);
  assert.deepEqual(tsGpt4o.encode(ref.corpus[i]), ref.bpe_res.gpt4o[i], `ByteBpe gpt4o mismatch at ${i}`);
}

// 6. NativeLlama eligibility for unigram, plamo, spark2_5, tekken, gpt4o
assert.equal(canBootNativeLlama({ tokenizer_kind: "unigram" }), true);
assert.equal(canBootNativeLlama({ tokenizer_kind: "plamo" }), true);
assert.equal(canBootNativeLlama({ tokenizer_kind: "bytebpe", pretokenizer: "spark2_5" }), true);
assert.equal(canBootNativeLlama({ tokenizer_kind: "bytebpe", pretokenizer: "tekken" }), true);
assert.equal(canBootNativeLlama({ tokenizer_kind: "bytebpe", pretokenizer: "gpt4o" }), true);

console.log(
  `unigram-tokenizer-check: ok (Charsmap, 3 Unigram/PLaMo models, SparkClasses/TekkenClasses/GptFourClasses x ${ref.corpus.length} samples: 100% Python parity)`,
);
