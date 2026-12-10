"""T969 verification: retired duplicate TS modules & Python sampler reference parity."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from engine.sampler import (
    NumpySampler,
    Sampling,
    argmax_like_cpu,
    dry_penalties,
    finite_like_cpu,
    penalize_like_cpu,
    sample_like_cpu,
    walk_like_cpu,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

RETIRED_TS_FILES = [
    "src/runtime/convert/gguf-reader.ts",
    "src/runtime/convert/stream-writer.ts",
    "src/runtime/convert/native-converter.ts",
    "src/runtime/translate-native.ts",
    "src/runtime/tokenizer-bin.ts",
    "src/runtime/tokenizer-bytebpe.ts",
    "src/runtime/tokenizer-unigram.ts",
    "src/runtime/jinja.ts",
    "src/runtime/worker/template.ts",
    "src/runtime/shaders/likecpu.ts",
    "src/runtime/pyodide-optional.ts",
    "src/runtime/native-llama.ts",
]


def test_retired_duplicate_ts_files_are_removed() -> None:
    present = [p for p in RETIRED_TS_FILES if (REPO_ROOT / p).exists()]
    assert not present, f"Retired duplicate TS modules still exist: {present}"


def test_no_huggingface_jinja_imports_in_src() -> None:
    offenders = []
    for path in (REPO_ROOT / "src").rglob("*"):
        if path.suffix in {".ts", ".tsx", ".js", ".mjs"}:
            if "@huggingface/jinja" in path.read_text(encoding="utf-8", errors="ignore"):
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Found residual @huggingface/jinja imports in src/: {offenders}"


def test_penalize_like_cpu_matches_repetition_and_presence() -> None:
    logits = np.array([2.0, -2.0, 1.5, 0.5], dtype=np.float32)
    penalize_like_cpu(logits, history=[0, 1, 2], penalty=2.0, presence=0.5, written=2)
    # token 0: in history only -> 2.0 / 2.0 = 1.0
    # token 1: in history + written -> (-2.0 * 2.0) - 0.5 = -4.5
    # token 2: in history + written -> (1.5 / 2.0) - 0.5 = 0.25
    # token 3: untouched -> 0.5
    assert math.isclose(float(logits[0]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(logits[1]), -4.5, rel_tol=1e-6)
    assert math.isclose(float(logits[2]), 0.25, rel_tol=1e-6)
    assert math.isclose(float(logits[3]), 0.5, rel_tol=1e-6)


def test_finite_like_cpu_rejects_nan_and_inf() -> None:
    with pytest.raises(ValueError):
        finite_like_cpu([1.0, float("nan"), 2.0])
    with pytest.raises(ValueError):
        finite_like_cpu([1.0, float("inf"), 2.0])
    with pytest.raises(ValueError):
        finite_like_cpu([float("-inf"), float("-inf")])
    assert argmax_like_cpu([1.0, 3.5, 3.5, 2.0]) == 1


def test_walk_and_sample_like_cpu_parity() -> None:
    logits = np.array([0.1, 3.0, 2.5, -1.0, 0.0], dtype=np.float32)
    assert sample_like_cpu(logits, temperature=0.0, topp=0.9, random_value=0.5) == 1
    walk = walk_like_cpu(logits, temperature=0.8, topp=0.9)
    assert walk["tokens"][0] == 1
    assert walk["mass"] > 0.0
    assert walk["cumulative"][-1] == pytest.approx(walk["mass"])
    tok = sample_like_cpu(logits, temperature=0.8, topp=0.9, random_value=0.0)
    assert tok == 1
    # DRY penalty helper remains intact in Python SSOT
    pen = dry_penalties([1, 2, 3, 1, 2], frozenset(), 0.8, 1.75, 2)
    assert 3 in pen and pen[3] > 0.0
    # NumpySampler still works cleanly
    ns = NumpySampler()
    draw = ns.drawing(Sampling(temperature=0.0), np.random.default_rng(0), breaking=())
    assert draw(logits.copy(), [0], []) == 1
