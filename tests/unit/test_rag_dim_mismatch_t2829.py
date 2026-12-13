"""T2829: Unit tests for automatic re-indexing and notification on embedding
dimension mismatch in `src/python/engine/rag.py`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.embeddings import hash_embed
from engine.rag import IndexBudgetError, ReindexEvent, VectorIndex


def test_search_after_model_switch_auto_reindexes_and_notifies(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[ReindexEvent] = []
    index = VectorIndex(
        embed_fn=lambda s: hash_embed(s, dim=64),
        dim=64,
        on_reindex=events.append,
    )
    index.add_document(
        "WebGPU compute shaders accelerate int8 GEMV kernels in the browser.",
        doc_id="gpu",
        filename="gpu.md",
    )
    index.add_document(
        "Pyodide runs NumPy and Python locally inside WebAssembly.",
        doc_id="py",
        filename="py.md",
    )
    assert index.dim == 64
    assert index.last_reindex_event is None

    # Simulate switching to a new embedding model with dimension 128 without manual re-index.
    index.set_embed_fn(lambda s: hash_embed(s, dim=128))

    with caplog.at_level(logging.WARNING, logger="engine.rag"):
        hits = index.search("WebGPU int8 GEMV shader", top_k=2)

    assert len(hits) == 2
    assert hits[0].chunk.doc_id == "gpu"
    assert index.dim == 128
    assert len(events) == 1
    ev = events[0]
    assert ev.previous_dim == 64
    assert ev.new_dim == 128
    assert ev.reindexed_chunks == 2
    assert ev.reason == "search_dim_mismatch"
    assert "64 -> 128" in ev.message
    assert index.last_reindex_event == ev
    assert index.reindex_events == [ev]
    assert any("64 -> 128" in rec.message for rec in caplog.records)


def test_add_document_after_model_switch_auto_reindexes_existing_chunks() -> None:
    events: list[ReindexEvent] = []
    index = VectorIndex(
        embed_fn=lambda s: hash_embed(s, dim=32),
        dim=32,
        on_reindex=events.append,
    )
    index.add_document(
        "OPFS caches downloaded model weights across browser reloads.",
        doc_id="opfs",
        filename="opfs.md",
    )

    # Switch to a 96-dim embedder and add a new document.
    index.set_embed_fn(lambda s: hash_embed(s, dim=96))
    index.add_document(
        "Safari requires careful 32-bit WebAssembly memory management.",
        doc_id="safari",
        filename="safari.md",
    )

    assert index.dim == 96
    assert len(index) == 2
    assert len(events) == 1
    assert events[0].previous_dim == 32
    assert events[0].new_dim == 96
    assert events[0].reindexed_chunks == 1
    assert events[0].reason == "add_document_dim_mismatch"

    hits = index.search("OPFS downloaded model weights", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "opfs"


def test_set_embed_fn_reindex_immediately_and_snapshot_roundtrip() -> None:
    events: list[ReindexEvent] = []
    index = VectorIndex(
        embed_fn=lambda s: hash_embed(s, dim=48),
        dim=48,
        on_reindex=events.append,
    )
    index.add_document("Local RAG vector search with NumPy.", doc_id="rag", filename="rag.md")

    ev = index.set_embed_fn(
        lambda s: hash_embed(s, dim=64),
        dim=64,
        reindex_immediately=True,
    )
    assert ev is not None
    assert ev.previous_dim == 48
    assert ev.new_dim == 64
    assert ev.reason == "model_switched"
    assert len(events) == 1

    # Snapshot exported at dim=48 restored with a 96-dim embedder auto-reindexes on search.
    old_store = VectorIndex(embed_fn=lambda s: hash_embed(s, dim=48), dim=48)
    old_store.add_document("Snapshot portability check.", doc_id="snap", filename="snap.md")
    snap_json = old_store.export_snapshot()

    restored_events: list[ReindexEvent] = []
    restored = VectorIndex.from_snapshot(
        snap_json,
        embed_fn=lambda s: hash_embed(s, dim=96),
    )
    # Attach callback via set_embed_fn / reindex check
    restored._on_reindex = restored_events.append
    hits = restored.search("Snapshot portability", top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "snap"
    assert restored.dim == 96
    assert len(restored_events) == 1
    assert restored_events[0].previous_dim == 48
    assert restored_events[0].new_dim == 96


def test_auto_reindex_respects_memory_budget_and_inconsistent_embedder_error() -> None:
    # Budget allows 64-dim vector, but 4096-dim re-index exceeds max_index_bytes.
    tight = VectorIndex(
        embed_fn=lambda s: hash_embed(s, dim=64),
        dim=64,
        max_index_bytes=1024,
    )
    tight.add_document("Short note.", doc_id="d1", filename="d1.md")
    tight.set_embed_fn(lambda s: hash_embed(s, dim=4096))
    with pytest.raises(IndexBudgetError, match="during re-index"):
        tight.search("Short note", top_k=1)

    # An embedder whose output dimension varies per chunk fails cleanly during re-index.
    calls = 0

    def flaky_embed(text: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        d = 128 if calls == 1 else (128 if calls == 2 else 64)
        return hash_embed(text, dim=d)

    index = VectorIndex(embed_fn=lambda s: hash_embed(s, dim=32), dim=32)
    index.add_document("Chunk alpha.", doc_id="a", filename="a.md")
    index.add_document("Chunk beta.", doc_id="b", filename="b.md")
    index.set_embed_fn(flaky_embed)
    with pytest.raises(ValueError, match="Inconsistent embedder output during re-index"):
        index.search("query", top_k=1)
