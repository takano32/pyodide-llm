"""Unit tests for T2823: incremental document addition and single-document removal in engine/rag.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.embeddings import hash_embed
from engine.rag import VectorIndex


def _make_counting_embed_fn(dim: int = 128) -> tuple[list[str], object]:
    recorded: list[str] = []

    def embed_fn(text: str) -> np.ndarray:
        recorded.append(text)
        return hash_embed(text, dim=dim)

    return recorded, embed_fn


def test_incremental_add_does_not_reembed_existing_document() -> None:
    recorded, embed_fn = _make_counting_embed_fn(dim=128)
    index = VectorIndex(embed_fn=embed_fn, dim=128)

    doc1_chunks = index.add_document(
        "WebGPU compute shaders accelerate quantized matrix multiplication. "
        "Workgroups share fast tile memory across lanes.",
        doc_id="doc-1",
        filename="webgpu.md",
        chunk_size=75,
        overlap=10,
    )
    assert len(doc1_chunks) >= 2
    assert len(recorded) == len(doc1_chunks)
    calls_after_doc1 = len(recorded)

    doc2_chunks = index.add_document(
        "Pyodide runs Python and NumPy inside WebAssembly in the browser.",
        doc_id="doc-2",
        filename="pyodide.md",
        chunk_size=200,
        overlap=0,
    )
    assert len(doc2_chunks) == 1
    # Only doc-2's chunks were embedded; doc-1 was never re-embedded.
    assert len(recorded) == calls_after_doc1 + len(doc2_chunks)
    assert recorded[calls_after_doc1:] == [c.text for c in doc2_chunks]
    assert len(index) == len(doc1_chunks) + len(doc2_chunks)


def test_remove_document_preserves_remaining_chunks_and_searchability() -> None:
    recorded, embed_fn = _make_counting_embed_fn(dim=128)
    index = VectorIndex(embed_fn=embed_fn, dim=128)

    index.add_document(
        "WebGPU compute shaders accelerate int8 GEMV kernels on local GPUs.",
        doc_id="doc-gpu",
        filename="gpu.md",
    )
    index.add_document(
        "Pyodide executes NumPy vector math inside WebAssembly locally.",
        doc_id="doc-py",
        filename="pyodide.md",
    )
    calls_before_remove = len(recorded)

    removed = index.remove_document("doc-gpu")
    assert removed == 1
    assert len(recorded) == calls_before_remove  # removal never re-embeds
    assert len(index) == 1
    assert [d["doc_id"] for d in index.list_documents()] == ["doc-py"]

    hits = index.search("Pyodide NumPy WebAssembly", top_k=4)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "doc-py"
    assert all(h.chunk.doc_id != "doc-gpu" for h in hits)


def test_remove_by_source_removes_matching_filename_without_reembedding() -> None:
    recorded, embed_fn = _make_counting_embed_fn(dim=128)
    index = VectorIndex(embed_fn=embed_fn, dim=128)

    index.add_document(
        "Alpha section about SRT subtitle timecode preservation.",
        doc_id="sub-1",
        filename="sources/subtitles.md",
    )
    index.add_document(
        "Beta section about WebGPU shader memory layout.",
        doc_id="gpu-1",
        filename="sources/webgpu.md",
    )
    calls_before_remove = len(recorded)

    removed = index.remove_by_source("sources/subtitles.md")
    assert removed == 1
    assert len(recorded) == calls_before_remove
    assert [d["filename"] for d in index.list_documents()] == ["sources/webgpu.md"]

    hits = index.search("WebGPU shader memory layout", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "gpu-1"


def test_removing_nonexistent_document_is_safe_noop() -> None:
    index = VectorIndex(dim=128)
    assert index.remove_document("missing-id") == 0
    assert index.remove_by_source("missing.md") == 0
    assert index.remove_by_source("") == 0

    index.add_document(
        "Persistent local document content.",
        doc_id="keep",
        filename="keep.md",
    )
    before_chunks = index.chunks
    before_bytes = index.estimated_memory_bytes()

    assert index.remove_document("does-not-exist") == 0
    assert index.remove_by_source("nope.md") == 0
    assert index.chunks == before_chunks
    assert index.estimated_memory_bytes() == before_bytes


def test_updating_one_doc_and_removing_last_doc_resets_cleanly() -> None:
    recorded, embed_fn = _make_counting_embed_fn(dim=128)
    index = VectorIndex(embed_fn=embed_fn, dim=128)

    index.add_document("Static doc one.", doc_id="d1", filename="d1.md")
    index.add_document("Mutable doc two v1.", doc_id="d2", filename="d2.md")
    calls_before_update = len(recorded)

    # Replacing d2 only embeds d2's new chunks, never d1.
    index.add_document("Mutable doc two v2 updated.", doc_id="d2", filename="d2.md")
    assert len(recorded) == calls_before_update + 1
    assert recorded[-1] == "Mutable doc two v2 updated."

    assert index.remove_document("d1") == 1
    assert index.remove_document("d2") == 1
    assert len(index) == 0
    assert index.estimated_memory_bytes() == 0
    assert index.search("anything", top_k=2) == []

    # Index remains usable after emptying.
    index.add_document("Fresh doc after clear.", doc_id="d3", filename="d3.md")
    assert len(index) == 1
    assert index.search("Fresh doc", top_k=1)[0].chunk.doc_id == "d3"
