"""Unit tests for engine/embeddings.py and engine/rag.py (T928.3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.embeddings import (
    cosine_similarity,
    extract_embedding,
    extract_model_embedding,
    hash_embed,
    l2_normalize,
    mean_pool,
)
from engine.rag import VectorIndex, build_rag_prompt, chunk_text, estimate_tokens

# ---------------------------------------------------------------------------
# T928.3.1: Chunk boundaries, overlap, mean pooling, and L2 normalization
# ---------------------------------------------------------------------------


def test_mean_pool_and_l2_normalization_accuracy():
    hidden = np.array(
        [
            [3.0, 0.0, 4.0],
            [3.0, 0.0, 4.0],
            [999.0, 999.0, 999.0],  # padded token to ignore
        ],
        dtype=np.float32,
    )
    mask = np.array([1, 1, 0], dtype=np.float32)

    pooled = mean_pool(hidden, attention_mask=mask)
    np.testing.assert_allclose(pooled, np.array([3.0, 0.0, 4.0], dtype=np.float32), atol=1e-6)

    normed = extract_embedding(hidden, attention_mask=mask, normalize=True)
    assert np.isclose(float(np.linalg.norm(normed)), 1.0, atol=1e-6)
    np.testing.assert_allclose(normed, np.array([0.6, 0.0, 0.8], dtype=np.float32), atol=1e-6)

    # Zero vector stays zero without NaN
    zero = l2_normalize(np.zeros((4,), dtype=np.float32))
    assert not np.any(np.isnan(zero))
    assert float(np.linalg.norm(zero)) == 0.0


def test_batched_mean_pool_and_model_embedding_extraction():
    batch = np.array(
        [
            [[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]],
            [[0.0, 2.0], [0.0, 6.0], [0.0, 10.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0], [1, 1, 1]], dtype=np.float32)
    out = extract_embedding(batch, attention_mask=mask, normalize=True)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out[0], np.array([1.0, 0.0], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(out[1], np.array([0.0, 1.0], dtype=np.float32), atol=1e-6)

    class DummyEmbedModel:
        embed_tokens = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

    emb = extract_model_embedding(DummyEmbedModel(), [0, 1])
    assert np.isclose(float(np.linalg.norm(emb)), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        emb,
        np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0], dtype=np.float32),
        atol=1e-6,
    )


def test_chunk_text_boundaries_and_overlap():
    text = (
        "Alpha paragraph explains WebGPU shaders and quantized GEMV kernels.\n\n"
        "Beta paragraph describes Pyodide Python runtime initialization in the browser.\n\n"
        "Gamma paragraph covers OPFS cache eviction and model manifest verification."
    )
    chunks = chunk_text(text, chunk_size=90, overlap=25, doc_id="d1", filename="arch.md")
    assert len(chunks) >= 2
    for i in range(len(chunks) - 1):
        # Consecutive chunks overlap in character span
        assert chunks[i + 1].start_char < chunks[i].end_char
        assert chunks[i].end_char - chunks[i + 1].start_char <= 25
        assert chunks[i].chunk_index == i

    with pytest.raises(ValueError, match="overlap"):
        chunk_text(text, chunk_size=50, overlap=50)


# ---------------------------------------------------------------------------
# T928.3.2: Cosine top-k recall and strict context budget compliance
# ---------------------------------------------------------------------------


def test_vector_index_cosine_topk_recall_and_removal():
    index = VectorIndex(dim=256)
    progress_events: list[tuple[int, int]] = []

    index.add_document(
        "WebGPU compute shaders accelerate int8 matrix multiplication on GPU.",
        doc_id="gpu",
        filename="gpu.md",
        on_progress=lambda d, t: progress_events.append((d, t)),
    )
    index.add_document(
        "Python Pyodide runs NumPy locally inside WebAssembly with zero server calls.",
        doc_id="py",
        filename="pyodide.md",
    )
    index.add_document(
        "Subtitles in SRT and WebVTT preserve timecodes during structured translation.",
        doc_id="sub",
        filename="subtitles.md",
    )

    assert progress_events == [(1, 1)]
    assert len(index) == 3

    hits_gpu = index.search("WebGPU int8 matrix multiplication shader", top_k=2)
    assert len(hits_gpu) == 2
    assert hits_gpu[0].chunk.doc_id == "gpu"
    assert hits_gpu[0].score >= hits_gpu[1].score

    hits_sub = index.search("SRT WebVTT timecodes translation", top_k=1)
    assert hits_sub[0].chunk.doc_id == "sub"

    # Removal updates index cleanly
    removed = index.remove_document("gpu")
    assert removed == 1
    assert len(index) == 2
    assert [d["doc_id"] for d in index.list_documents()] == ["py", "sub"]


def test_cosine_similarity_direct():
    q = hash_embed("pyodide numpy rag", dim=128)
    m = np.stack(
        [
            hash_embed("pyodide numpy rag", dim=128),
            hash_embed("completely unrelated banana recipe", dim=128),
        ],
        axis=0,
    )
    scores = cosine_similarity(q, m)
    assert scores[0] > 0.99
    assert scores[0] > scores[1]


def test_build_rag_prompt_enforces_token_budget_and_citations():
    index = VectorIndex(dim=128)
    for i in range(6):
        index.add_document(
            f"Section {i}: " + ("WebGPU shader kernel optimization detail. " * 20),
            doc_id=f"doc{i}",
            filename=f"doc{i}.md",
            chunk_size=1000,
            overlap=0,
        )

    hits = index.search("WebGPU shader kernel optimization", top_k=6)
    budget = 160
    rag_prompt = build_rag_prompt(
        "How do WebGPU kernels optimize?",
        hits,
        max_context_tokens=budget,
        count_tokens=estimate_tokens,
    )
    assert rag_prompt.used_tokens <= budget
    assert rag_prompt.truncated is True
    assert len(rag_prompt.citations) >= 1
    assert "[1]" in rag_prompt.prompt
    assert "Question: How do WebGPU kernels optimize?" in rag_prompt.prompt
