"""T917.2.2 & T917.2.3: Pure Python Wheel build, isolated CPython install E2E, and __all__ export contract tests."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _build_wheel(out_dir: Path) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        *(["--no-build-isolation"] if importlib.util.find_spec("setuptools") is not None else []),
        "--no-deps",
        "--no-cache-dir",
        str(ROOT),
        "-w",
        str(out_dir),
    ]
    import shutil
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        shutil.rmtree(ROOT / "build", ignore_errors=True)
        for egg in (ROOT / "src" / "python").glob("*.egg-info"):
            shutil.rmtree(egg, ignore_errors=True)
    assert res.returncode == 0, f"pip wheel failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    wheels = list(out_dir.glob("pyodide_llm-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
    return wheels[0]


def test_wheel_contents_metadata_and_py_typed(tmp_path: Path) -> None:
    """T917.1.3: Verify Pure Python Wheel (.whl) tag, included modules, py.typed, and minimal dependencies."""
    whl = _build_wheel(tmp_path)
    assert whl.name.endswith("-py3-none-any.whl"), f"Expected pure-python wheel, got {whl.name}"

    with zipfile.ZipFile(whl) as zf:
        names = set(zf.namelist())
        for required in (
            "pyodide_llm/__init__.py",
            "pyodide_llm/api.py",
            "pyodide_llm/py.typed",
            "engine/__init__.py",
            "engine/model.py",
            "engine/generation.py",
            "engine/grammar.py",
            "engine/decide.py",
            "engine/translation.py",
            "llm.py",
            "llama2_convert.py",
        ):
            assert required in names, f"Missing {required} in {whl.name}"

        meta_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(meta_names) == 1
        meta = zf.read(meta_names[0]).decode("utf-8")
        assert "Name: pyodide-llm" in meta
        assert "Requires-Dist: numpy>=1.24" in meta


def test_isolated_cpython_wheel_install_e2e_and_all_contract(tmp_path: Path) -> None:
    """T917.2.2 & T917.2.3: Install built .whl into isolated target and verify load/generate/stream/translate/decide + __all__."""
    whl = _build_wheel(tmp_path / "dist")
    site_dir = tmp_path / "site"
    install = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-cache-dir",
            "--target",
            str(site_dir),
            str(whl),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert install.returncode == 0, f"pip install failed:\n{install.stdout}\n{install.stderr}"

    script = """
import json
import struct
from pathlib import Path
import numpy as np
import pyodide_llm

# 1. __all__ export contract (T917.2.3)
expected_exports = {
    "JsonSchemaGrammar",
    "Model",
    "NumpySampler",
    "Sampling",
    "SchemaError",
    "TranslatorSession",
    "VocabIndex",
    "__version__",
    "allowed_token_mask",
    "decide",
    "embed",
    "generate",
    "load",
    "load_translator",
    "rerank",
    "seq2seq",
    "stream",
    "translate",
}
assert set(pyodide_llm.__all__) == expected_exports, (set(pyodide_llm.__all__), expected_exports)
for name in pyodide_llm.__all__:
    assert hasattr(pyodide_llm, name), f"Missing exported symbol {name}"

# Verify imported from isolated site_dir, not repo src/
assert "site" in Path(pyodide_llm.__file__).parts, pyodide_llm.__file__

# 2. Build a tiny valid llama2.c float32 checkpoint + tokenizer and test load() / generate() / stream()
dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = 4, 8, 1, 2, 2, 16, 16
header = struct.pack("<7i", dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
rng = np.random.default_rng(0)
head_size = dim // n_heads
weights = [
    rng.standard_normal((vocab_size, dim)).astype(np.float32) * 0.05,  # token_embedding_table
    np.ones((n_layers, dim), dtype=np.float32),                         # rms_att_weight
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05, # wq
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05, # wk
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05, # wv
    rng.standard_normal((n_layers, dim, dim)).astype(np.float32) * 0.05, # wo
    np.ones((n_layers, dim), dtype=np.float32),                         # rms_ffn_weight
    rng.standard_normal((n_layers, hidden_dim, dim)).astype(np.float32) * 0.05, # w1
    rng.standard_normal((n_layers, dim, hidden_dim)).astype(np.float32) * 0.05, # w2
    rng.standard_normal((n_layers, hidden_dim, dim)).astype(np.float32) * 0.05, # w3
    np.ones(dim, dtype=np.float32),                                     # rms_final_weight
    np.zeros((seq_len, head_size // 2), dtype=np.float32),              # freq_cis_real
    np.zeros((seq_len, head_size // 2), dtype=np.float32),              # freq_cis_imag
]
ckpt_bytes = header + b"".join(w.tobytes() for w in weights)

pieces = ["<unk>", "<s>", "</s>", " ", "hi", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
max_len = max(len(p.encode("utf-8")) for p in pieces)
tok_parts = [struct.pack("<i", max_len)]
for i, p in enumerate(pieces):
    b = p.encode("utf-8")
    tok_parts.append(struct.pack("<fi", float(-i), len(b)) + b)
tok_bytes = b"".join(tok_parts)

ckpt_path = Path("tiny.bin")
tok_path = Path("tok.bin")
ckpt_path.write_bytes(ckpt_bytes)
tok_path.write_bytes(tok_bytes)

model = pyodide_llm.load(ckpt_path, tok_path)
chunks = list(model.stream("hi", max_tokens=4, temperature=0.0))
text = model.generate("hi", max_tokens=4, temperature=0.0)
assert "".join(chunks) == text
assert pyodide_llm.generate(model, "hi", max_tokens=4, temperature=0.0) == text

# Also verify bytes-direct loading (Pyodide / JupyterLite style)
model_from_bytes = pyodide_llm.load(ckpt_bytes, tok_bytes)
assert model_from_bytes.generate("hi", max_tokens=4, temperature=0.0) == text

# 3. Verify translate() facade
class _StubTranslator:
    def translate(self, text: str) -> str:
        return f"[ja] {text}"

assert pyodide_llm.translate(_StubTranslator(), "hello") == "[ja] hello"

# 4. Verify decide() with JSON Schema constrained sampling
class _JsonTok:
    vocab = ["<bos>", "{", "}", '"', ":", ",", " ", "action", "yes", "no", ""]
    vocab_size = len(vocab)
    eos_id = len(vocab) - 1
    bos_id = 0
    def encode(self, text: str) -> list[int]:
        return [0]

class _JsonModel:
    tokenizer = _JsonTok()
    def __init__(self) -> None:
        self._rng = np.random.default_rng(1)
    def forward(self, token: int, pos: int) -> np.ndarray:
        return self._rng.standard_normal(self.tokenizer.vocab_size).astype(np.float32)

dec = pyodide_llm.decide(
    _JsonModel(),
    {"state": "test", "questions": [{"name": "action", "type": "noul"}]},
    head_kind="grammar",
    enforce_schema=True,
    temperature=0.5,
    max_tokens=32,
)
assert dec["constraint_applied"] is True
assert dec["valid"] is True
assert dec["parsed"]["action"] in {"yes", "no"}
print("CPYTHON_WHEEL_E2E_OK")
"""

    env = dict(os.environ)
    # Keep numpy from current venv, put isolated site_dir first, and exclude repo src/
    env["PYTHONPATH"] = str(site_dir)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Isolated CPython E2E failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "CPYTHON_WHEEL_E2E_OK" in res.stdout
