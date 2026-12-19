"""Consolidated unit tests for RAG pasted sources, MMR diversity, query expansion, and table chunking.

Consolidated from:
- test_rag_pasted_source_t1287.py (T1287)
- test_rag_mmr_t1284.py (T1284)
- test_rag_csv_tsv_chunker_t2826.py (T2826)
- test_rag_query_expansion_t2824.py (T2824)
"""

from __future__ import annotations

import csv
import io

import pytest
from engine.rag import (
    DocumentChunk,
    SearchHit,
    VectorIndex,
    normalize_pasted_source,
    strip_html_to_text,
)
from engine.rag_hybrid import (
    HybridRagRetriever,
    deduplicate_near_duplicate_hits,
    evaluate_mmr_diversity,
    expand_followup_query,
    select_mmr_hits,
)
from engine.structured_doc_parsers import chunk_delimited_table


def _hit(doc_id: str, idx: int, text: str, score: float) -> SearchHit:
    return SearchHit(
        chunk=DocumentChunk(
            doc_id=doc_id,
            filename=f"{doc_id}.md",
            chunk_index=idx,
            text=text,
            start_char=0,
            end_char=len(text),
        ),
        score=score,
        rank=idx + 1,
    )


# ---------------------------------------------------------------------------
# Pasted source normalization & offline snapshot roundtrip (T1287)
# ---------------------------------------------------------------------------


def test_add_pasted_plain_text_and_search() -> None:
    store = VectorIndex()
    chunks = store.add_pasted_source(
        "WebGPU compute shaders run matrix multiplication directly on the local GPU.\n"
        "OPFS stores quantized model weights for offline browser reuse.",
        title="WebGPU Notes",
    )
    assert len(chunks) >= 1
    assert chunks[0].doc_id.startswith("paste:")
    assert chunks[0].filename == "WebGPU Notes"

    hits = store.search("OPFS quantized model weights offline", top_k=2)
    assert len(hits) >= 1
    assert "OPFS" in hits[0].chunk.text


def test_url_prefixed_html_paste_normalization() -> None:
    raw = (
        "https://example.org/docs/webgpu\n"
        "<html><body><script>alert(1)</script>"
        "<p>WGSL subgroup reduction accelerates attention kernels.</p></body></html>"
    )
    doc_id, filename, cleaned = normalize_pasted_source(raw)
    assert doc_id.startswith("paste:")
    assert filename == "https://example.org/docs/webgpu"
    assert "alert" not in cleaned
    assert "WGSL subgroup reduction" in cleaned
    assert strip_html_to_text("<div>Hello &amp; world</div>") == "Hello & world"


def test_pasted_source_rejects_empty_and_unsafe_urls() -> None:
    with pytest.raises(ValueError, match="empty"):
        normalize_pasted_source("   \n  ")
    with pytest.raises(ValueError, match="body text"):
        normalize_pasted_source("https://example.org/only-url")
    with pytest.raises(ValueError, match="Unsupported source URL"):
        normalize_pasted_source("some text", source_url="javascript:alert(1)")
    with pytest.raises(ValueError, match="Unsupported source URL"):
        normalize_pasted_source("some text", source_url="file:///etc/passwd")


def test_offline_snapshot_roundtrip_and_re_search() -> None:
    store = VectorIndex()
    store.add_pasted_source(
        "Pyodide runs CPython compiled to WebAssembly inside a Web Worker.",
        title="Pyodide Runtime",
    )
    store.add_pasted_source(
        "https://example.com/rag-guide\n"
        "Hybrid BM25 and dense cosine retrieval improves Japanese technical search.",
    )
    baseline_hits = store.search("WebAssembly Pyodide Web Worker", top_k=2)
    assert baseline_hits

    snapshot = store.export_snapshot()
    restored = VectorIndex.from_snapshot(snapshot)
    offline_hits = restored.search("WebAssembly Pyodide Web Worker", top_k=2)

    assert len(offline_hits) == len(baseline_hits)
    assert offline_hits[0].chunk.doc_id == baseline_hits[0].chunk.doc_id
    assert offline_hits[0].chunk.filename == "Pyodide Runtime"
    assert abs(offline_hits[0].score - baseline_hits[0].score) < 1e-5


# ---------------------------------------------------------------------------
# Near-duplicate chunk deduplication & MMR diversity (T1284)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# CSV/TSV header-preserving table chunking (T2826)
# ---------------------------------------------------------------------------


def test_chunk_delimited_table_empty_and_whitespace() -> None:
    assert chunk_delimited_table("") == []
    assert chunk_delimited_table("   \n\t\r\n  ") == []


def test_chunk_delimited_table_header_only() -> None:
    assert chunk_delimited_table("id,name,score\n") == ["id,name,score"]
    assert chunk_delimited_table("id\tname\tscore") == ["id\tname\tscore"]


def test_chunk_delimited_table_preserves_header_across_csv_chunks() -> None:
    rows = ["id,city,note"] + [f"{i},City{i},Sample note number {i}" for i in range(1, 10)]
    csv_text = "\n".join(rows) + "\n"

    chunks = chunk_delimited_table(csv_text, max_chars=80)
    assert len(chunks) > 1

    reconstructed_data: list[list[str]] = []
    for chunk in chunks:
        lines = chunk.splitlines()
        assert lines[0] == "id,city,note"
        assert len(lines) >= 2
        parsed = list(csv.reader(io.StringIO(chunk)))
        assert parsed[0] == ["id", "city", "note"]
        reconstructed_data.extend(parsed[1:])

    assert len(reconstructed_data) == 9
    assert reconstructed_data[0] == ["1", "City1", "Sample note number 1"]
    assert reconstructed_data[-1] == ["9", "City9", "Sample note number 9"]


def test_chunk_delimited_table_auto_detects_tsv_and_preserves_header() -> None:
    rows = ["lang\tmodel\tparams"] + [f"ja\tmodel-{i}\t{i}B" for i in range(1, 7)]
    tsv_text = "\n".join(rows)

    chunks = chunk_delimited_table(tsv_text, max_chars=55)
    assert len(chunks) > 1
    for chunk in chunks:
        parsed = list(csv.reader(io.StringIO(chunk), delimiter="\t"))
        assert parsed[0] == ["lang", "model", "params"]
        assert len(parsed) >= 2


def test_chunk_delimited_table_handles_quoted_commas_and_oversized_row() -> None:
    csv_text = (
        "name,location,description\n"
        '"Alpha","Sakura, Chiba","Primary campus, East"\n'
        '"Beta","Tokyo, Japan","Secondary site with a very long description exceeding max_chars"\n'
        '"Gamma","Osaka, Japan","Short"\n'
    )
    chunks = chunk_delimited_table(csv_text, max_chars=75)
    assert len(chunks) == 3

    all_rows: list[list[str]] = []
    for chunk in chunks:
        parsed = list(csv.reader(io.StringIO(chunk)))
        assert parsed[0] == ["name", "location", "description"]
        assert len(parsed) == 2
        all_rows.extend(parsed[1:])

    assert all_rows[0] == ["Alpha", "Sakura, Chiba", "Primary campus, East"]
    assert all_rows[1][1] == "Tokyo, Japan"
    assert all_rows[2] == ["Gamma", "Osaka, Japan", "Short"]


def test_chunk_delimited_table_validates_arguments() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_delimited_table("a,b\n1,2\n", max_chars=0)
    with pytest.raises(ValueError, match="delimiter"):
        chunk_delimited_table("a,b\n1,2\n", delimiter="||")


# ---------------------------------------------------------------------------
# Lightweight conversational follow-up query expansion (T2824)
# ---------------------------------------------------------------------------


def test_followup_japanese_pronoun_expands_with_recent_history_keywords() -> None:
    history = [
        "昨日の天気はどうでしたか？",
        "WebGPU の KVキャッシュ量子化（int8）の仕組みを教えてください。",
    ]
    expanded = expand_followup_query("それについて詳しく", history)

    assert expanded.startswith("それについて詳しく ")
    assert "WebGPU" in expanded
    assert "KVキャッシュ" in expanded or "量子化" in expanded
    assert "int8" in expanded


def test_followup_english_pronoun_expands_and_improves_hybrid_retrieval() -> None:
    history = [
        "Explain Pyodide OPFS chunked caching for Qwen3-0.6B.",
    ]
    expanded = expand_followup_query("Explain that in detail", history)
    assert "Pyodide" in expanded
    assert "OPFS" in expanded
    assert "Qwen3-0.6B" in expanded

    retriever = HybridRagRetriever()
    retriever.add_document(
        "Pyodide OPFS chunked caching stores Qwen3-0.6B weights across 8 MiB shards.",
        doc_id="doc-opfs",
        filename="opfs.md",
    )
    retriever.add_document(
        "WebAudio microphone capture uses AudioWorklet ring buffers.",
        doc_id="doc-audio",
        filename="audio.md",
    )

    hits = retriever.search(expanded, top_k=2, mode="hybrid")
    assert len(hits) >= 1
    assert hits[0].chunk.doc_id == "doc-opfs"


def test_self_contained_query_without_pronouns_returns_unchanged() -> None:
    history = [
        "WebGPU の KVキャッシュ量子化について",
        "Pyodide OPFS chunked caching",
    ]
    query = "Llama2 tokenizer vocabulary size"
    assert expand_followup_query(query, history) == query

    jp_query = "Sarashina2.2 のコンテキスト長は?"
    assert expand_followup_query(jp_query, history) == jp_query


def test_edge_cases_empty_query_empty_history_and_max_terms_cap() -> None:
    assert expand_followup_query("", ["WebGPU"]) == ""
    assert expand_followup_query("   ", ["WebGPU"]) == ""
    assert expand_followup_query("explain that", None) == "explain that"
    assert expand_followup_query("explain that", []) == "explain that"
    assert expand_followup_query("explain that", ["   "]) == "explain that"
    assert expand_followup_query("explain that", ["WebGPU OPFS Pyodide"], max_terms=0) == "explain that"

    history = [
        "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta",
    ]
    expanded = expand_followup_query("Tell me more about it", history, max_terms=3)
    added = expanded.removeprefix("Tell me more about it ").split()
    assert len(added) == 3
    assert added == ["Alpha", "Beta", "Gamma"]


def test_recency_priority_and_case_insensitive_deduplication() -> None:
    history = [
        "OlderTopic LegacyKeyword",
        "WebGPU shaders and webgpu pipelines",
    ]
    expanded = expand_followup_query("How does it work?", history, max_terms=4)
    added = expanded.removeprefix("How does it work? ").split()
    # Most recent turn keywords come first, and "webgpu" is not duplicated.
    assert added[0] == "WebGPU"
    assert sum(1 for t in added if t.lower() == "webgpu") == 1
