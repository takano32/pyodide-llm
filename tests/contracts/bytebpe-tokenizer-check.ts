// tests/contracts/bytebpe-tokenizer-check.ts (T883.2.2):
// Verifies 100% token-ID and decode parity between pure-TS ByteBpeTokenizer
// and Python src/python/engine/tokenizer.py across GPT-2, Qwen2/3, Qwen3.5, Llama 3, SmolLM2, and MiniCPM5.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { ByteBpeTokenizer, decodeUtf8Streaming, pretokenizeByteBpe } from "../../src/runtime/tokenizer-bytebpe.ts";
import type { ByteBpePretokenizer } from "../../src/runtime/tokenizer-bytebpe.ts";

const CORPUS = [
  "Hello, world!",
  "I'm don't they're we've I'll he'd IT'S WE'RE",
  "日本語のテキストとカタカナ・漢字1234567890",
  "Hello 🌍🚀✨ café naïve",
  "function add(a: number, b: number) {\n  return a + b;\n}\n\t  ",
  "<|im_start|>user\nHello 2026!<|im_end|>\n<|im_start|>assistant\n",
];

const PATTERNS: ByteBpePretokenizer[] = ["gpt2", "gpt2-digits", "qwen", "qwen35", "llama3", "minicpm5"];
const SPECIALS = ["<|im_start|>", "<|im_end|>"];

// Ask Python to build a synthetic byte-level tokenizer.bin (all 256 byte chars + common merges + specials)
// and emit Python pretokenize + encode + decode outputs for every pattern & corpus string.
const pyScript = `
import base64, json, struct, sys
sys.path.insert(0, "src/python")
from engine.pretokenize import BYTE_CHARS, pretokenize
from engine.tokenizer import Tokenizer

corpus = json.loads(sys.argv[1])
patterns = json.loads(sys.argv[2])
specials = json.loads(sys.argv[3])

# Build 256 single-byte pieces + realistic multi-char merges + specials
pieces = []
for b in range(256):
    ch = BYTE_CHARS[b] if isinstance(BYTE_CHARS[b], str) else chr(BYTE_CHARS[b])
    pieces.append((-1000.0 - b, ch.encode("utf-8")))

def to_byte_word(s: str) -> bytes:
    return s.encode("utf-8").decode("latin-1").translate(BYTE_CHARS).encode("utf-8")

merges = [
    ("He", -1.0), ("ll", -2.0), ("lo", -3.0), ("Hel", -4.0), ("Hello", -5.0),
    (" w", -6.0), ("wo", -7.0), ("wor", -8.0), ("world", -9.0),
    ("re", -10.0), ("tu", -11.0), ("rn", -12.0), ("retu", -13.0), ("return", -14.0),
    ("fu", -15.0), ("nc", -16.0), ("ti", -17.0), ("on", -18.0), ("func", -19.0), ("tion", -20.0), ("function", -21.0),
    ("日", -22.0), ("本", -23.0), ("語", -24.0), ("日本", -25.0), ("日本語", -26.0),
    ("🌍", -27.0), ("🚀", -28.0), ("12", -29.0), ("123", -30.0),
    ("'m", -31.0), ("'t", -32.0), ("'re", -33.0), ("'ve", -34.0), ("'ll", -35.0), ("'d", -36.0),
    ("  ", -37.0), ("\\n", -38.0),
]
for word, score in merges:
    pieces.append((score, to_byte_word(word)))
for sp in specials:
    pieces.append((-1e9, sp.encode("utf-8")))

buf = bytearray(struct.pack("<i", max(len(p) for _, p in pieces)))
for score, raw in pieces:
    buf += struct.pack("<fi", score, len(raw)) + raw

results = {}
for pat in patterns:
    for ignore_merges in (False, True):
        tok = Tokenizer(bytes(buf), len(pieces), kind="bytebpe", pretokenizer=pat, ignore_merges=ignore_merges)
        key = f"{pat}:{int(ignore_merges)}"
        results[key] = {
            "pre": [list(pretokenize(s, pat)) for s in corpus] if not ignore_merges else [],
            "enc": [tok.encode(s, specials=specials) for s in corpus],
            "dec": [b"".join(tok.decode(None, t) for t in tok.encode(s, specials=specials)).decode("utf-8", "replace") for s in corpus],
        }

print(json.dumps({
    "vocab_size": len(pieces),
    "bin_b64": base64.b64encode(bytes(buf)).decode("ascii"),
    "results": results,
}))
`;

const raw = execFileSync("python3", ["-c", pyScript, JSON.stringify(CORPUS), JSON.stringify(PATTERNS), JSON.stringify(SPECIALS)], {
  encoding: "utf8",
  maxBuffer: 16 * 1024 * 1024,
});
const payload = JSON.parse(raw) as {
  vocab_size: number;
  bin_b64: string;
  results: Record<string, { pre: string[][]; enc: number[][]; dec: string[] }>;
};
const bin = new Uint8Array(Buffer.from(payload.bin_b64, "base64"));

let totalChecks = 0;
for (const pat of PATTERNS) {
  for (const ignoreMerges of [false, true]) {
    const key = `${pat}:${ignoreMerges ? 1 : 0}`;
    const ref = payload.results[key];
    const tok = new ByteBpeTokenizer(bin, payload.vocab_size, { pretokenizer: pat, ignoreMerges });

    for (let i = 0; i < CORPUS.length; i++) {
      const text = CORPUS[i];
      if (!ignoreMerges) {
        const gotPre = pretokenizeByteBpe(text, pat);
        assert.deepEqual(gotPre, ref.pre[i], `[${pat}] pretokenize mismatch on sample ${i}`);
      }
      const gotIds = tok.encode(text, SPECIALS);
      assert.deepEqual(gotIds, ref.enc[i], `[${key}] encode mismatch on sample ${i}`);
      const gotDec = tok.decodeText(gotIds);
      assert.equal(gotDec, ref.dec[i], `[${key}] decode mismatch on sample ${i}`);
      totalChecks++;
    }
  }
}


// Verify incremental UTF-8 streaming decode across split multi-byte Japanese and emoji bytes
{
  const rawBytes = new TextEncoder().encode("日本語🌍🚀");
  let pending: number[] = [];
  let out = "";
  for (let i = 0; i < rawBytes.length; i++) {
    const step = decodeUtf8Streaming(pending, rawBytes.subarray(i, i + 1));
    assert.ok(!step.text.includes("\uFFFD"), `unexpected replacement char at byte ${i}`);
    out += step.text;
    pending = step.pending;
  }
  assert.equal(pending.length, 0, "no trailing pending bytes after complete UTF-8 stream");
  assert.equal(out, "日本語🌍🚀", "streamed UTF-8 reconstruction mismatch");
}

console.log(`bytebpe-tokenizer-check: ok (${totalChecks} encode/decode + pretokenize cases matched Python 100% across 6 pretokenizers)`);
