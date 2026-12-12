"""T1284: Unit tests for near-duplicate chunk deduplication and MMR diversity evaluation."""

import pytest
from engine.rag import DocumentChunk, SearchHit
from engine.rag_hybrid import (
    HybridRagRetriever,
    deduplicate_near_duplicate_hits,
    evaluate_mmr_diversity,
    select_mmr_hits,
)


def _hit(doc_id: str, idx: int, text: str, score: float) -> SearchHit:
    return SearchHit(
        chunk=DocumentChunk(doc_id=doc_id, filename=f"{doc_id}.md", chunk_index=idx, text=text, start_char=0, end_char=len(text)),
        score=score,
        rank=idx + 1,
    )


def test_deduplicate_near_duplicate_hits_drops_exact_and_near_copies() -> None:
    hits = [
        _hit("d1", 0, "WebGPU KV cache uses FP16 ring buffers for long context.", 0.95),
        _hit("d2", 0, "WebGPU KV cache uses FP16 ring buffers for long context.", 0.92),
        _hit("d3", 0, "WebGPU KV cache uses FP16 ring buffers for long contexts.", 0.90),
        _hit("d4", 0, "OPFS checkpoint storage persists quantized weights offline.", 0.80),
    ]
    deduped = deduplicate_near_duplicate_hits(hits, similarity_threshold=0.85)
    assert [h.chunk.doc_id for h in deduped] == ["d1", "d4"]


def test_select_mmr_hits_and_diversity_evaluation_reduce_redundancy() -> None:
    hits = [
        _hit("a", 0, "WebGPU subgroup matmul accelerates Q4_0 decode throughput on Apple Silicon.", 0.98),
        _hit("b", 0, "WebGPU subgroup matmul accelerates Q4_0 decode throughput on mobile GPUs.", 0.96),
        _hit("c", 0, "WebGPU subgroup matmul accelerates Q4_0 decode throughput in Chrome.", 0.94),
        _hit("d", 0, "OPFS persistent storage caches converted Safetensors shards locally.", 0.85),
        _hit("e", 0, "Whisper ASR runs 16kHz mel-spectrogram encoding inside Pyodide.", 0.82),
    ]
    report = evaluate_mmr_diversity(hits, top_k=3, lambda_mult=0.55, dedup_threshold=0.95)
    assert report["mmr_count"] == 3
    assert report["mmr_redundancy"] < report["baseline_redundancy"]
    assert report["redundancy_reduction"] > 0.0

    selected = select_mmr_hits(hits, top_k=3, lambda_mult=0.55, dedup_threshold=0.95)
    doc_ids = {h.chunk.doc_id for h in selected}
    assert "a" in doc_ids
    assert ("d" in doc_ids) or ("e" in doc_ids)


def test_hybrid_retriever_use_mmr_eliminates_duplicate_documents() -> None:
    retriever = HybridRagRetriever()
    retriever.add_document(
        "WebGPU shader compilation warms up pipelines during worker startup.",
        doc_id="doc_orig",
        filename="orig.md",
    )
    retriever.add_document(
        "WebGPU shader compilation warms up pipelines during worker startup.",
        doc_id="doc_copy",
        filename="copy.md",
    )
    retriever.add_document(
        "OPFS checkpoint repair clears corrupted shard files safely.",
        doc_id="doc_opfs",
        filename="opfs.md",
    )

    hits = retriever.search("WebGPU shader startup", top_k=3, mode="hybrid", use_mmr=True)
    returned_ids = [h.chunk.doc_id for h in hits]
    assert not ("doc_orig" in returned_ids and "doc_copy" in returned_ids)


def test_invalid_mmr_parameters_rejected() -> None:
    with pytest.raises(ValueError, match="lambda_mult"):
        select_mmr_hits([], lambda_mult=1.5)
    with pytest.raises(ValueError, match="similarity_threshold"):
        deduplicate_near_duplicate_hits([], similarity_threshold=0.0)
