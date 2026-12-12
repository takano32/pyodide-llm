"""Tests for T1287: URL/text direct paste knowledge source and offline re-search."""

from __future__ import annotations

import pytest
from engine.rag import VectorIndex, normalize_pasted_source, strip_html_to_text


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
