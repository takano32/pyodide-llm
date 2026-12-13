"""T2824: Unit tests for lightweight conversational follow-up query expansion
(`expand_followup_query`) in `src/python/engine/rag_hybrid.py`."""
from __future__ import annotations

from engine.rag_hybrid import HybridRagRetriever, expand_followup_query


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
