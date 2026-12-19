"""T3158.4.1: Ensure no runtime `assert` statements exist in src/python/ and guards still raise under `python -O`."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import convert.families.qwen4 as qwen4_mod
import numpy as np
import pytest
from engine.dtypes import Dtype
from engine.grammar import JsonSchemaGrammar, _CompiledLiterals
from engine.kv_cache import KVCache
from engine.translation import Translator

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PYTHON = REPO_ROOT / "src" / "python"


def test_no_runtime_assert_in_src_python() -> None:
    """AST scan: 0 ast.Assert statements across src/python/**/*.py."""
    py_files = sorted(SRC_PYTHON.rglob("*.py"))
    assert py_files, f"Expected Python files under {SRC_PYTHON}"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                rel = path.relative_to(REPO_ROOT)
                violations.append(f"{rel}:{node.lineno}")

    assert violations == [], f"Found runtime assert statements in src/python/: {violations}"


def test_kv_cache_guards_raise_runtime_error() -> None:
    """KVCache buffer invariant guards raise RuntimeError (including under -O)."""
    cache_fp16 = KVCache(n_layers=1, n_kv_heads=1, head_size=4, seq_len=8, mode="fp16", kv_start=4)
    cache_fp16._k_arr = None
    with pytest.raises(RuntimeError, match="KV cache buffers"):
        cache_fp16.memory_bytes()
    with pytest.raises(RuntimeError, match="KV cache buffers"):
        cache_fp16.read(0, 0, 1)
    with pytest.raises(RuntimeError, match="KV cache buffers"):
        cache_fp16.truncate(0)

    cache_q8 = KVCache(n_layers=1, n_kv_heads=1, head_size=32, seq_len=8, mode="q8_0", kv_start=4, block_size=32)
    cache_q8._k_q = None
    with pytest.raises(RuntimeError, match="q8_0 KV cache buffers"):
        cache_q8.memory_bytes()
    with pytest.raises(RuntimeError, match="q8_0 KV cache buffers"):
        cache_q8.read(0, 0, 1)
    with pytest.raises(RuntimeError, match="q8_0 KV cache buffers"):
        cache_q8.truncate(0)


def test_grammar_immutable_nodes_guard_raises_runtime_error() -> None:
    """JsonSchemaGrammar internal node guards raise RuntimeError (including under -O)."""
    grammar = JsonSchemaGrammar({"type": "object", "properties": {"a": {"type": "string"}}}, use_cache=True)
    grammar._nodes = tuple(grammar._nodes)
    with pytest.raises(RuntimeError, match="immutable"):
        grammar._add_node(_CompiledLiterals(("null",)))


def test_dtypes_missing_unpack_raises_value_error() -> None:
    """Dtype.floats() and Dtype.stored() raise ValueError when unpack is missing."""
    dt = Dtype(name="broken", short="brk", read=None, unpack=None)
    raw = np.zeros(4, dtype=np.uint8)
    scales = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="unpacker"):
        dt.floats(raw, scales, group=4)
    with pytest.raises(ValueError, match="unpacker"):
        dt.stored(raw, scales, shape=(1, 4), group=4)


def test_qwen4_moe_form_none_guard_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """qwen4_moe_form() raises ValueError when moe_from_config returns None."""
    monkeypatch.setattr(qwen4_mod, "moe_from_config", lambda _cfg: None)
    with pytest.raises(ValueError, match="MoE form"):
        qwen4_mod.qwen4_moe_form({})


def test_translator_shortlisted_without_shortlist_raises_value_error() -> None:
    """Translator.shortlisted() raises ValueError when shortlist is None."""
    translator = Translator.__new__(Translator)
    translator.shortlist = None
    with pytest.raises(ValueError, match="shortlist"):
        translator.shortlisted([1])


def test_key_guards_enforced_under_python_dash_o() -> None:
    """Verify modified guards still raise ValueError/RuntimeError in a fresh `python -O` interpreter."""
    script = """
import convert.families.qwen4 as qwen4_mod
import numpy as np
from engine.dtypes import Dtype
from engine.grammar import JsonSchemaGrammar, _CompiledLiterals
from engine.kv_cache import KVCache
from engine.translation import Translator

if __debug__:
    raise SystemExit("Expected python -O (__debug__ must be False)")

def expect_raises(exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise SystemExit(f"Expected {exc_type.__name__} to be raised")

cache = KVCache(n_layers=1, n_kv_heads=1, head_size=4, seq_len=8, mode="fp16", kv_start=4)
cache._k_arr = None
expect_raises(RuntimeError, cache.memory_bytes)

cache_q8 = KVCache(n_layers=1, n_kv_heads=1, head_size=32, seq_len=8, mode="q8_0", kv_start=4, block_size=32)
cache_q8._k_q = None
expect_raises(RuntimeError, cache_q8.memory_bytes)

grammar = JsonSchemaGrammar({"type": "string"}, use_cache=True)
grammar._nodes = tuple(grammar._nodes)
expect_raises(RuntimeError, lambda: grammar._add_node(_CompiledLiterals(("null",))))

dt = Dtype(name="broken", short="brk", read=None, unpack=None)
expect_raises(ValueError, lambda: dt.floats(np.zeros(4, dtype=np.uint8), np.ones(1, dtype=np.float32), group=4))

qwen4_mod.moe_from_config = lambda _cfg: None
expect_raises(ValueError, lambda: qwen4_mod.qwen4_moe_form({}))

tr = Translator.__new__(Translator)
tr.shortlist = None
expect_raises(ValueError, lambda: tr.shortlisted([1]))
print("OK_UNDER_DASH_O")
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_PYTHON) + (os.pathsep + existing_pp if existing_pp else "")
    proc = subprocess.run(
        [sys.executable, "-O", "-"],
        input=script,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"python -O check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK_UNDER_DASH_O" in proc.stdout
