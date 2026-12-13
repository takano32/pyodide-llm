"""Unit tests for RAG zero-result (below relevance threshold) fallback behavior (T2825)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.rag import VectorIndex, build_rag_prompt

RAG_PANEL_PATH = ROOT / "src" / "page" / "rag-panel.ts"


def _orthogonal_embed(text: str) -> np.ndarray:
    """Deterministic unit-vector embedder where unrelated topics are orthogonal (score = 0.0)."""
    vec = np.zeros((8,), dtype=np.float32)
    lower = text.lower()
    if "webgpu" in lower or "shader" in lower:
        vec[0] = 1.0
    elif "pyodide" in lower or "wasm" in lower:
        vec[1] = 1.0
    elif "quantum" in lower or "astronomy" in lower:
        vec[2] = 1.0
    else:
        vec[7] = 1.0
    return vec


def test_below_min_score_returns_zero_chunks_orthogonal() -> None:
    index = VectorIndex(embed_fn=_orthogonal_embed, dim=8)
    index.add_document(
        "WebGPU compute shaders accelerate matrix multiplication in the browser.",
        doc_id="gpu-doc",
        filename="gpu.md",
    )
    index.add_document(
        "Pyodide initializes Python wheels inside a WebAssembly worker.",
        doc_id="py-doc",
        filename="pyodide.md",
    )

    # Out-of-scope query has cosine similarity 0.0 against all indexed chunks.
    unfiltered = index.search("Explain quantum astronomy phenomena", top_k=4)
    assert len(unfiltered) == 2
    assert all(hit.score == pytest.approx(0.0, abs=1e-6) for hit in unfiltered)

    filtered = index.search("Explain quantum astronomy phenomena", top_k=4, min_score=0.25)
    assert filtered == []


def test_below_min_score_returns_zero_chunks_hash_embed() -> None:
    index = VectorIndex(dim=256)
    index.add_document(
        "alpha_token beta_token gamma_token",
        doc_id="d1",
        filename="notes.txt",
    )

    # Completely disjoint vocabulary with hash_embed yields low similarity below high threshold.
    hits = index.search("zzzz_unrelated_12345 qqqq_missing_67890", top_k=3, min_score=0.5)
    assert hits == []


def test_min_score_filters_only_below_threshold_hits() -> None:
    index = VectorIndex(embed_fn=_orthogonal_embed, dim=8)
    index.add_document("WebGPU shader pipeline", doc_id="gpu", filename="gpu.md")
    index.add_document("Pyodide wasm worker", doc_id="py", filename="py.md")

    hits = index.search("WebGPU shader", top_k=4, min_score=0.5)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "gpu"
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)


def test_zero_hit_prompt_injects_no_chunks_or_citations() -> None:
    index = VectorIndex(embed_fn=_orthogonal_embed, dim=8)
    secret_chunk = "INTERNAL_UNRELATED_CHUNK_DO_NOT_LEAK_XYZ"
    index.add_document(
        f"WebGPU shader details: {secret_chunk}",
        doc_id="secret-doc",
        filename="secret_notes.md",
    )

    query = "What is the recipe for sourdough bread?"
    hits = index.search(query, top_k=4, min_score=0.2)
    assert hits == []

    rag_prompt = build_rag_prompt(query, hits, max_context_tokens=512)
    assert rag_prompt.citations == []
    assert rag_prompt.truncated is False
    assert 0 < rag_prompt.used_tokens <= rag_prompt.budget_tokens

    # Ensure zero chunk text, filename, or numbered citation blocks are injected.
    assert secret_chunk not in rag_prompt.prompt
    assert "secret_notes.md" not in rag_prompt.prompt
    assert "score=" not in rag_prompt.prompt

    # Prompt signals empty References section cleanly before Question/Answer.
    assert "References:\n\nQuestion: " in rag_prompt.prompt
    refs_section = rag_prompt.prompt.split("References:\n", 1)[1].split("\nQuestion:", 1)[0]
    assert refs_section == ""
    assert rag_prompt.prompt.endswith(f"\nQuestion: {query}\nAnswer:")


def test_empty_index_and_empty_query_edge_cases() -> None:
    empty_index = VectorIndex(dim=64)
    assert empty_index.search("any query", top_k=4, min_score=-1.0) == []
    assert empty_index.search("any query", top_k=4, min_score=0.5) == []

    # Removing the sole document returns the index to the empty 0-hit state.
    empty_index.add_document("Temporary content", doc_id="tmp", filename="tmp.txt")
    assert len(empty_index) == 1
    assert empty_index.remove_document("tmp") == 1
    assert len(empty_index) == 0
    assert empty_index.search("Temporary content", top_k=4) == []

    # Non-positive top_k always yields 0 hits even on a populated index.
    populated = VectorIndex(dim=64)
    populated.add_document("WebGPU kernels", doc_id="k1", filename="k.md")
    assert populated.search("WebGPU kernels", top_k=0) == []
    assert populated.search("WebGPU kernels", top_k=-2) == []

    # Empty/whitespace queries produce a zero embedding vector (cosine score 0.0),
    # which positive min_score rejects cleanly.
    assert populated.search("", top_k=3, min_score=0.05) == []
    assert populated.search("   \n\t  ", top_k=3, min_score=0.05) == []

    with pytest.raises(ValueError, match="max_context_tokens"):
        build_rag_prompt("hello", [], max_context_tokens=0)


def test_rag_panel_ts_zero_hit_ui_guards() -> None:
    text = RAG_PANEL_PATH.read_text(encoding="utf-8")

    # LocalRagStore.search guards empty chunks, whitespace query, and non-positive topK.
    assert re.search(
        r"search\([^)]*\):\s*RagCitation\[\]\s*\{\s*if\s*\(!this\.chunks\.length\s*\|\|\s*!query\.trim\(\)\s*\|\|\s*topK\s*<=\s*0\)\s*return\s*\[\];",
        text,
    )
    # renderRagCitationsCard returns empty string on 0 citations.
    assert re.search(
        r"renderRagCitationsCard\(citations:\s*readonly\s+RagCitation\[\]\):\s*string\s*\{\s*if\s*\(!citations\.length\)\s*return\s*\"\";",
        text,
    )
    # mountRagPanelUI skips updating/showing citation card when search yields 0 hits.
    assert re.search(
        r"const\s+hits\s*=\s*localRagStore\.search\(promptEl\.value,\s*3\);\s*if\s*\(!hits\.length\)\s*return;",
        text,
    )
