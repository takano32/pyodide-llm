// T917.2.1: Standalone Pyodide E2E test — build Pure Python Wheel (.whl), unpack into Pyodide, and run inference.
//   node tests/contracts/pyodide-wheel-check.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";

const root = fileURLToPath(new URL("../..", import.meta.url));
const venvPython = path.join(root, ".venv", "bin", "python");
const python = process.env.PYTHON ?? (fs.existsSync(venvPython) ? venvPython : "python3");
const work = path.join(root, ".tmp", "pyodide-wheel-check");
fs.rmSync(work, { recursive: true, force: true });
fs.mkdirSync(work, { recursive: true });

// 1. Build pure-python wheel into .tmp/pyodide-wheel-check
try {
  execFileSync(
    python,
    ["-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "--no-cache-dir", root, "-w", work],
    { stdio: ["ignore", "pipe", "inherit"] },
  );
} finally {
  fs.rmSync(path.join(root, "build"), { recursive: true, force: true });
  fs.rmSync(path.join(root, "src", "python", "pyodide_llm.egg-info"), { recursive: true, force: true });
}
const wheels = fs.readdirSync(work).filter((f) => f.startsWith("pyodide_llm-") && f.endsWith("-py3-none-any.whl"));
assert.equal(wheels.length, 1, `expected 1 pure-python wheel, found ${wheels.join(", ")}`);
const wheelPath = path.join(work, wheels[0]);
const wheelBytes = fs.readFileSync(wheelPath);

// 2. Boot standalone Pyodide, load numpy, unpack wheel into site-packages, and run load/generate/stream/translate/decide
const pyodide = await loadPyodide();
await pyodide.loadPackage("numpy");
pyodide.unpackArchive(new Uint8Array(wheelBytes.buffer, wheelBytes.byteOffset, wheelBytes.byteLength), "wheel");

const result = await pyodide.runPythonAsync(`
import struct
import numpy as np
import pyodide_llm

assert hasattr(pyodide_llm, "__version__")
for name in ("load", "generate", "stream", "translate", "decide", "Model", "TranslatorSession"):
    assert name in pyodide_llm.__all__, f"missing {name} in __all__"

# Tiny synthetic llama2.c checkpoint + tokenizer in memory (Pyodide/JupyterLite flow)
dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 4, 8, 1, 2, 2, 16, 16
header = struct.pack("<7i", dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
rng = np.random.default_rng(0)
head_size = dim // n_heads
weights = [
    rng.standard_normal((vocab_size, dim)).astype(np.float32) * 0.05,
    np.ones((n_layers, dim), dtype=np.float32),
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05,
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05,
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05,
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05,
    np.ones((n_layers, dim), dtype=np.float32),
    rng.standard_normal((n_layers, hidden_dim, dim)).astype(np.float32) * 0.05,
    rng.standard_normal((n_layers, dim, hidden_dim)).astype(np.float32) * 0.05,
    rng.standard_normal((n_layers, hidden_dim, dim)).astype(np.float32) * 0.05,
    np.ones(dim, dtype=np.float32),
    np.zeros((seq_len, head_size // 2), dtype=np.float32),
    np.zeros((seq_len, head_size // 2), dtype=np.float32),
]
ckpt = header + b"".join(w.tobytes() for w in weights)
pieces = ["<unk>", "<s>", "</s>", " ", "hi", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
max_len = max(len(p.encode("utf-8")) for p in pieces)
tok_parts = [struct.pack("<i", max_len)]
for i, p in enumerate(pieces):
    b = p.encode("utf-8")
    tok_parts.append(struct.pack("<fi", float(-i), len(b)) + b)
tok = b"".join(tok_parts)

model = pyodide_llm.load(ckpt, tok)
chunks = list(model.stream("hi", max_tokens=4, temperature=0.0))
text = model.generate("hi", max_tokens=4, temperature=0.0)
assert "".join(chunks) == text

class _StubTranslator:
    def translate(self, s: str) -> str:
        return f"ja:{s}"

assert pyodide_llm.translate(_StubTranslator(), "ok") == "ja:ok"

class _JsonTok:
    vocab = ["<bos>", "{", "}", '"', ":", ",", " ", "ok", "yes", "no", ""]
    vocab_size = len(vocab)
    eos_id = len(vocab) - 1
    bos_id = 0
    def encode(self, s: str):
        return [0]

class _JsonModel:
    tokenizer = _JsonTok()
    def __init__(self):
        self._rng = np.random.default_rng(2)
    def forward(self, token: int, pos: int):
        return self._rng.standard_normal(self.tokenizer.vocab_size).astype(np.float32)

dec = pyodide_llm.decide(
    _JsonModel(),
    {"state": "check", "questions": [{"name": "ok", "type": "noul"}]},
    head_kind="grammar",
    enforce_schema=True,
    temperature=0.5,
    max_tokens=32,
)
assert dec["constraint_applied"] is True and dec["valid"] is True
f"ok: pyodide_llm {pyodide_llm.__version__} wheel ran generate/stream/translate/decide in Pyodide ({dec['text']})"
`);

console.log(result);
fs.rmSync(work, { recursive: true, force: true });
