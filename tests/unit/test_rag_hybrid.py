"""T963.3 & T1262: Unit tests and latency/accuracy benchmarks for Hybrid RAG
(Japanese script-boundary/N-gram BM25 + Vector RRF weights + Cross-Encoder Reranker)."""
from __future__ import annotations

import time

import pytest
from engine.rag import DocumentChunk
from engine.rag_hybrid import (
    BM25Index,
    CrossEncoderReranker,
    HybridRagRetriever,
    evaluate_rrf_weights,
    normalize_rag_text,
    reciprocal_rank_fusion,
    tokenize_hybrid,
)


def _make_chunks(texts: list[str]) -> list[DocumentChunk]:
    return [
        DocumentChunk(doc_id=f"doc-{i}", filename=f"f{i}.md", chunk_index=0, text=t, start_char=0, end_char=len(t))
        for i, t in enumerate(texts)
    ]


def test_hybrid_rrf_improves_mrr_and_recall_on_jp_en_corpus():
    """T963.3.1: Bilingual JP/EN corpus with exact model codes & compound terms."""
    corpus = _make_chunks(
        [
            "The server rack uses standard cooling fans and power supplies in data centers.",
            "Qwen3-1.7B runs on Xiaomi 13T Pro with 12 GB RAM using int6 quantization.",
            "一般的なノートPCでのブラウザ推論ではWebAssemblyとSIMDが活用されます。",
            "DeepSeek-V3の圧縮KVキャッシュはMulti-Head Latent Attentionでメモリを大幅削減します。",
            "Model ZX-9420 supports 48 kHz audio input and outputs 16 kHz log-Mel features.",
            "This document explains CSS grid layout, flexbox wrapping, and responsive breakpoints.",
            "ブラウザのOPFSキャッシュはモデル変換済みバイナリを永続保存します。",
            "Pyodide allows running NumPy and Python directly inside a Web Worker sandbox.",
        ]
    )

    retriever = HybridRagRetriever()
    retriever.add_chunks(corpus)

    queries_and_gold = [
        ("Xiaomi 13T Pro Qwen3-1.7B", "doc-1"),
        ("圧縮KVキャッシュ DeepSeek-V3", "doc-3"),
        ("ZX-9420 log-Mel", "doc-4"),
        ("OPFSキャッシュ 永続保存", "doc-6"),
    ]

    def eval_mode(mode: str) -> tuple[float, float]:
        rr_sum = 0.0
        recall5 = 0
        for q, gold in queries_and_gold:
            hits = retriever.search(q, top_k=5, mode=mode)  # type: ignore[arg-type]
            ids = [h.chunk.doc_id for h in hits]
            if gold in ids:
                recall5 += 1
                rr_sum += 1.0 / (ids.index(gold) + 1)
        return rr_sum / len(queries_and_gold), recall5 / len(queries_and_gold)

    vec_mrr, vec_r5 = eval_mode("vector")
    hyb_mrr, hyb_r5 = eval_mode("hybrid")
    rer_mrr, rer_r5 = eval_mode("hybrid_rerank")

    assert hyb_mrr >= vec_mrr, f"Hybrid MRR {hyb_mrr:.3f} should be >= Vector MRR {vec_mrr:.3f}"
    assert hyb_r5 >= vec_r5
    assert hyb_mrr >= 0.95
    assert rer_mrr >= 0.95
    assert rer_r5 == 1.0


def test_cross_encoder_reranker_monotonicity_and_ranking():
    """T963.3.2: Reranker score monotonicity and rank improvement for exact-answer chunks."""
    reranker = CrossEncoderReranker()
    query = "WebGPU maxBufferSize 683 MiB"
    s_irrelevant = reranker.score_pair(query, "Today's weather is sunny with mild breeze.")
    s_partial = reranker.score_pair(query, "WebGPU adapters expose buffer limits on mobile browsers.")
    s_exact = reranker.score_pair(query, "Mobile Safari enforces WebGPU maxBufferSize 683 MiB limit.")

    assert 0.0 < s_irrelevant < s_partial < s_exact < 1.0

    chunks = _make_chunks(
        [
            "WebGPU adapters expose buffer limits on mobile browsers.",
            "Today's weather is sunny with mild breeze.",
            "Mobile Safari enforces WebGPU maxBufferSize 683 MiB limit.",
        ]
    )
    bm25 = BM25Index()
    bm25.add_chunks(chunks)
    initial = bm25.search("WebGPU", top_k=3)
    reranked = reranker.rerank(query, initial, top_k=3, max_candidates=3)
    assert reranked[0].chunk.doc_id == "doc-2"


def test_hybrid_latency_benchmark_100_and_1000_chunks():
    """T963.3.3: Measure BM25, RRF, and Reranker latency at 100 and 1,000 chunks."""
    for n_chunks in (100, 1000):
        texts = [
            f"Chunk {i}: local inference benchmark with Qwen3 model and 日本語テスト文書 {i % 17}"
            for i in range(n_chunks)
        ]
        texts[n_chunks // 2] = "Target chunk: Gemma 4 Audio Tower 16kHz 対数メルスペクトログラム仕様"
        chunks = _make_chunks(texts)
        retriever = HybridRagRetriever()
        retriever.add_chunks(chunks)

        t0 = time.perf_counter()
        bm25_hits = retriever.bm25_index.search("Gemma 4 対数メルスペクトログラム", top_k=15)
        t_bm25 = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        vec_hits = retriever.vector_index.search("Gemma 4 対数メルスペクトログラム", top_k=15)
        fused = reciprocal_rank_fusion(bm25_hits, vec_hits, k=60, alpha=0.5, top_k=15)
        t_rrf = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        reranked = retriever.reranker.rerank("Gemma 4 対数メルスペクトログラム", fused, top_k=5, max_candidates=15)
        t_rerank = (time.perf_counter() - t2) * 1000.0

        assert reranked[0].chunk.doc_id == f"doc-{n_chunks // 2}"
        # Sanity ceiling: interactive local search well under 2s even at 1,000 chunks
        assert t_bm25 < 1000.0
        assert t_rrf < 1500.0
        assert t_rerank < 500.0


def test_japanese_nfkc_script_boundary_tokenization_and_rrf_weight_sweep():
    """T1262: Verify NFKC normalization, Japanese script-boundary tokens, particle filtering, and RRF alpha sweep."""
    assert normalize_rag_text("Ｑｗｅｎ３－１．７Ｂ ﾊｲﾌﾞﾘｯﾄﾞ") == "Qwen3-1.7B ハイブリッド"
    toks = tokenize_hybrid("ブラウザの圧縮キャッシュを永続保存します")
    # Script-boundary compounds preserved without cross-particle bigrams
    assert "ブラウザ" in toks
    assert "圧縮" in toks
    assert "キャッシュ" in toks
    assert "永続保存" in toks
    assert "ザの" not in toks
    assert "の圧" not in toks
    assert "の" not in toks

    # Full-width / half-width query matches canonical Japanese/English corpus
    corpus = _make_chunks(
        [
            "量子化パラメータとブロックサイズの設定一覧。",
            "Qwen3-1.7Bのハイブリッド検索はBM25とベクトル検索をRRFで統合します。",
            "モバイルSafariのWebGPUバッファ上限は683MiBです。",
            "オフライン音声認識は16kHzモノラルPCMから対数メル特徴量を抽出します。",
            "構造化出力はJSON SchemaからGBNF文法を生成してトークンマスクを適用します。",
            "PyodideワーカーはOPFSにキャッシュされた量子化重みをストリーミング読込します。",
        ]
    )
    retriever = HybridRagRetriever()
    retriever.add_chunks(corpus)

    queries_and_gold = [
        ("Ｑｗｅｎ３ ﾊｲﾌﾞﾘｯﾄﾞ検索 RRF", "doc-1"),
        ("モバイルSafari バッファ上限 683MiB", "doc-2"),
        ("16kHz 対数メル特徴量 音声認識", "doc-3"),
        ("JSON Schema GBNF トークンマスク", "doc-4"),
        ("OPFS 量子化重み ストリーミング読込", "doc-5"),
    ]
    sweep = evaluate_rrf_weights(retriever, queries_and_gold, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), rrf_k=60, top_k=5)
    assert set(sweep.keys()) == {0.0, 0.25, 0.5, 0.75, 1.0}
    assert sweep[0.5]["mrr"] >= 0.95
    assert sweep[0.5]["recall_at_k"] == 1.0
    assert sweep[0.5]["ndcg_at_k"] >= 0.95
    assert sweep[0.5]["mrr"] >= sweep[1.0]["mrr"]

    # Boundary & error validation
    assert retriever.bm25_index.search("   ", top_k=5) == []
    assert retriever.bm25_index.search("テスト", top_k=0) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], alpha=1.5)
    with pytest.raises(ValueError):
        BM25Index(k1=-1.0)
