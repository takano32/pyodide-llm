"""T963 & T1262: Hybrid RAG retrieval (NFKC-normalized Japanese script-boundary + N-gram + English BM25,
Reciprocal Rank Fusion weight evaluation, proper-noun boost, and lightweight Cross-Encoder Reranker)."""
from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from engine.encoder import BidirectionalEncoder

from engine.rag import (
    DEFAULT_MAX_CHUNKS,
    DEFAULT_MAX_INDEX_BYTES,
    DocumentChunk,
    SearchHit,
    VectorIndex,
)
from engine.rag_hybrid_post import (
    _FOLLOWUP_EN_RE,
    _FOLLOWUP_JP_RE,
    _JP_KEYWORD_RE,
    _JP_STOPWORDS,
    _chunk_similarity,
    _cosine_counter,
    _cosine_dense,
    _extract_salient_terms,
    _hash_token_id,
    _needs_followup_expansion,
    deduplicate_near_duplicate_hits,
    default_encoder_tokenize,
    default_pair_tokenize,
    evaluate_mmr_diversity,
    expand_followup_query,
    make_encoder_embed_fn,
    pad_token_id_batch,
    select_mmr_hits,
)
from engine.rag_hybrid_text import (
    _CAMEL_SOURCE_RE,
    _CAMEL_SPLIT_RE,
    _EN_STOPWORDS,
    _EN_TOKEN_RE,
    _JP_PARTICLES,
    _JP_SEGMENT_RE,
    _PROPER_TERM_RE,
    _SYMBOL_DEF_PATTERNS,
    _chunk_key,
    extract_code_symbols,
    extract_proper_terms,
    extract_query_symbol_candidates,
    normalize_rag_text,
    split_identifier_parts,
    tokenize_hybrid,
)

RagSearchMode = Literal["vector", "hybrid", "hybrid_rerank"]

__all__ = [
    "BM25Index",
    "CrossEncoderReranker",
    "HybridRagRetriever",
    "RagSearchMode",
    "_CAMEL_SOURCE_RE",
    "_CAMEL_SPLIT_RE",
    "_EN_STOPWORDS",
    "_EN_TOKEN_RE",
    "_FOLLOWUP_EN_RE",
    "_FOLLOWUP_JP_RE",
    "_JP_KEYWORD_RE",
    "_JP_PARTICLES",
    "_JP_SEGMENT_RE",
    "_JP_STOPWORDS",
    "_PROPER_TERM_RE",
    "_SYMBOL_DEF_PATTERNS",
    "_chunk_key",
    "_chunk_similarity",
    "_cosine_counter",
    "_cosine_dense",
    "_default_cross_encoder_logit",
    "_extract_salient_terms",
    "_hash_token_id",
    "_needs_followup_expansion",
    "deduplicate_near_duplicate_hits",
    "default_encoder_tokenize",
    "default_pair_tokenize",
    "evaluate_mmr_diversity",
    "evaluate_rrf_weights",
    "expand_followup_query",
    "extract_code_symbols",
    "extract_proper_terms",
    "extract_query_symbol_candidates",
    "make_encoder_embed_fn",
    "make_neural_reranker",
    "normalize_rag_text",
    "pad_token_id_batch",
    "reciprocal_rank_fusion",
    "select_mmr_hits",
    "split_identifier_parts",
    "tokenize_hybrid",
]

class BM25Index:
    """T963.1.1: Pure-Python Okapi BM25 retriever with Japanese N-gram & proper-noun boost."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0 or not (0.0 <= b <= 1.0):
            raise ValueError("BM25 requires k1 >= 0 and 0 <= b <= 1.")
        self.k1 = k1
        self.b = b
        self._chunks: list[DocumentChunk] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        self._doc_lower: list[str] = []
        self._doc_symbols: list[set[str]] = []
        self._doc_symbol_parts: list[set[str]] = []
        self._avg_len: float = 0.0

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        for chunk in chunks:
            toks = tokenize_hybrid(chunk.text)
            tf = Counter(toks)
            syms = extract_code_symbols(chunk.text)
            sym_parts: set[str] = set()
            for sym in syms:
                sym_parts.update(split_identifier_parts(sym))
            self._chunks.append(chunk)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            self._doc_lower.append(normalize_rag_text(chunk.text).lower())
            self._doc_symbols.append(syms)
            self._doc_symbol_parts.append(sym_parts)
            for term in tf:
                self._doc_freq[term] += 1
        total = sum(self._doc_lens)
        self._avg_len = (total / len(self._doc_lens)) if self._doc_lens else 0.0

    def __len__(self) -> int:
        return len(self._chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        proper_noun_boost: float = 1.25,
        symbol_boost: float = 1.6,
    ) -> list[SearchHit]:
        if not self._chunks or top_k <= 0:
            return []
        q_tokens = tokenize_hybrid(query)
        if not q_tokens:
            return []
        proper_terms: set[str] = extract_proper_terms(query) if proper_noun_boost > 1.0 else set()
        query_symbols: set[str] = extract_query_symbol_candidates(query) if symbol_boost > 1.0 else set()
        query_sym_parts: set[str] = set()
        for qs in query_symbols:
            query_sym_parts.update(split_identifier_parts(qs))
        n_docs = len(self._chunks)
        avg_dl = max(self._avg_len, 1e-6)
        unique_q = list(dict.fromkeys(q_tokens))

        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in unique_q:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                df = self._doc_freq.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)
            if score > 0.0 and proper_terms:
                doc_l = self._doc_lower[idx]
                matched = sum(1 for pt in proper_terms if pt in doc_l)
                if matched:
                    score *= 1.0 + (proper_noun_boost - 1.0) * (matched / len(proper_terms))
            if score > 0.0 and query_symbols:
                doc_syms = self._doc_symbols[idx]
                if doc_syms:
                    exact_sym_hits = len(query_symbols & doc_syms)
                    if exact_sym_hits:
                        score *= 1.0 + (symbol_boost - 1.0) * (exact_sym_hits / len(query_symbols))
                    elif query_sym_parts:
                        part_hits = len(query_sym_parts & self._doc_symbol_parts[idx])
                        if part_hits:
                            score *= 1.0 + 0.5 * (symbol_boost - 1.0) * (
                                part_hits / len(query_sym_parts)
                            )
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            SearchHit(chunk=self._chunks[idx], score=float(score), rank=rank)
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]


def reciprocal_rank_fusion(
    bm25_hits: Sequence[SearchHit],
    vector_hits: Sequence[SearchHit],
    *,
    k: int = 60,
    alpha: float = 0.5,
    top_k: int = 5,
) -> list[SearchHit]:
    """T963.1.2 / T963.1.3: Weighted Reciprocal Rank Fusion combining BM25 and dense vector hits.

    ``alpha`` controls vector weight in ``[0.0, 1.0]`` (``1 - alpha`` for BM25).
    """
    if k <= 0:
        raise ValueError("RRF k must be a positive integer.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be within [0.0, 1.0].")
    if top_k <= 0:
        return []

    w_bm25 = 1.0 - alpha
    w_vec = alpha
    scores: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], DocumentChunk] = {}

    for rank, hit in enumerate(bm25_hits, start=1):
        key = _chunk_key(hit.chunk)
        chunks[key] = hit.chunk
        scores[key] = scores.get(key, 0.0) + w_bm25 / float(k + rank)

    for rank, hit in enumerate(vector_hits, start=1):
        key = _chunk_key(hit.chunk)
        chunks[key] = hit.chunk
        scores[key] = scores.get(key, 0.0) + w_vec / float(k + rank)

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [
        SearchHit(chunk=chunks[key], score=float(score), rank=rank)
        for rank, (key, score) in enumerate(ordered[:top_k], start=1)
    ]


def _default_cross_encoder_logit(query: str, text: str) -> float:
    """Lightweight deterministic cross-interaction scorer (fallback when neural bge/jina
    reranker weights are not loaded). Combines exact phrase match, proper-noun coverage,
    query term coverage, and proximity density."""
    q_clean = normalize_rag_text(query).strip().lower()
    t_clean = normalize_rag_text(text).strip().lower()
    if not q_clean or not t_clean:
        return -6.0

    q_toks = list(dict.fromkeys(tokenize_hybrid(q_clean)))
    t_toks = tokenize_hybrid(t_clean)
    if not q_toks or not t_toks:
        return -6.0

    t_set = set(t_toks)
    matched = [tok for tok in q_toks if tok in t_set]
    coverage = len(matched) / len(q_toks)

    # Exact substring phrase bonus
    phrase_bonus = 2.2 if q_clean in t_clean else 0.0

    # Proper-noun / exact ID coverage bonus
    proper = extract_proper_terms(query)
    proper_bonus = 0.0
    if proper:
        proper_hits = sum(1 for p in proper if p in t_clean)
        proper_bonus = 2.0 * (proper_hits / len(proper))

    # Minimum token span proximity bonus when >= 2 query tokens match
    proximity_bonus = 0.0
    if len(matched) >= 2:
        matched_set = set(matched)
        positions = [i for i, tok in enumerate(t_toks) if tok in matched_set]
        if len(positions) >= 2:
            span = max(1, positions[-1] - positions[0] + 1)
            proximity_bonus = min(1.5, len(matched) / float(span))

    # T2828: Symbolic definition coverage bonus for code chunks
    symbol_bonus = 0.0
    q_syms = extract_query_symbol_candidates(query)
    if q_syms:
        doc_syms = extract_code_symbols(text)
        if doc_syms:
            sym_hits = len(q_syms & doc_syms)
            if sym_hits:
                symbol_bonus = 1.5 * (sym_hits / len(q_syms))

    return -3.0 + 4.0 * coverage + phrase_bonus + proper_bonus + proximity_bonus + symbol_bonus


class CrossEncoderReranker:
    """T963.2.1 / T963.2.2: Lightweight Cross-Encoder Reranker with candidate & latency budget."""

    def __init__(self, score_fn: Callable[[str, str], float] | None = None) -> None:
        self._score_fn = score_fn or _default_cross_encoder_logit

    def score_pair(self, query: str, text: str) -> float:
        logit = float(self._score_fn(query, text))
        if logit >= 0.0:
            z = math.exp(-logit)
            return 1.0 / (1.0 + z)
        z = math.exp(logit)
        return z / (1.0 + z)

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int = 5,
        max_candidates: int = 20,
        latency_budget_ms: float | None = None,
    ) -> list[SearchHit]:
        if not hits or top_k <= 0:
            return []
        candidates = list(hits[: max(1, max_candidates)])
        t0 = time.perf_counter()
        scored: list[tuple[float, int, DocumentChunk]] = []
        for idx, hit in enumerate(candidates):
            if latency_budget_ms is not None and idx > 0:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms >= latency_budget_ms:
                    # Keep remaining candidates with decayed fallback score
                    scored.append((hit.score * 0.01, idx, hit.chunk))
                    continue
            s = self.score_pair(query, hit.chunk.text)
            scored.append((s, idx, hit.chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(chunk=chunk, score=float(score), rank=rank)
            for rank, (score, _, chunk) in enumerate(scored[:top_k], start=1)
        ]


class HybridRagRetriever:
    """Unified RAG retriever supporting vector-only, Hybrid RRF, and Hybrid + Cross-Encoder Reranker."""

    def __init__(
        self,
        *,
        vector_index: VectorIndex | None = None,
        bm25_index: BM25Index | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.vector_index = vector_index if vector_index is not None else VectorIndex()
        self.bm25_index = bm25_index if bm25_index is not None else BM25Index()
        self.reranker = reranker if reranker is not None else CrossEncoderReranker()

    @classmethod
    def from_encoder_and_reranker(
        cls,
        *,
        encoder: BidirectionalEncoder | None = None,
        reranker: Any | None = None,
        tokenize_fn: Callable[[str], Sequence[int]] | None = None,
        pair_tokenize_fn: Callable[[str, str], Sequence[int]] | None = None,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_index_bytes: int = DEFAULT_MAX_INDEX_BYTES,
    ) -> HybridRagRetriever:
        """T3092: Build a HybridRagRetriever backed by ``engine.encoder`` and/or ``engine.reranker``."""
        if encoder is not None:
            embed_fn = make_encoder_embed_fn(encoder, tokenize_fn=tokenize_fn)
            vector_index = VectorIndex(
                embed_fn=embed_fn,
                dim=encoder.config.hidden_size,
                max_chunks=max_chunks,
                max_index_bytes=max_index_bytes,
            )
        else:
            vector_index = VectorIndex(
                max_chunks=max_chunks,
                max_index_bytes=max_index_bytes,
            )

        if reranker is None:
            hybrid_reranker: CrossEncoderReranker | None = None
        elif isinstance(reranker, CrossEncoderReranker):
            hybrid_reranker = reranker
        else:
            hybrid_reranker = make_neural_reranker(reranker, pair_tokenize_fn=pair_tokenize_fn)

        return cls(vector_index=vector_index, reranker=hybrid_reranker)

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        for chunk in chunks:
            self.vector_index.add_document(
                chunk.text,
                doc_id=chunk.doc_id,
                filename=chunk.filename,
                chunk_size=max(len(chunk.text) + 1, 400),
                overlap=0,
            )
        self.bm25_index.add_chunks(chunks)

    def add_document(self, text: str, *, doc_id: str, filename: str, chunk_size: int = 400, overlap: int = 80) -> list[DocumentChunk]:
        added = self.vector_index.add_document(text, doc_id=doc_id, filename=filename, chunk_size=chunk_size, overlap=overlap)
        self.bm25_index.add_chunks(added)
        return added

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RagSearchMode = "hybrid",
        alpha: float = 0.5,
        rrf_k: int = 60,
        proper_noun_boost: float = 1.25,
        symbol_boost: float = 1.6,
        rerank_candidates: int = 15,
        latency_budget_ms: float | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.7,
        dedup_threshold: float = 0.92,
    ) -> list[SearchHit]:
        pool = max(top_k * 3, rerank_candidates)
        if mode == "vector":
            raw = self.vector_index.search(query, top_k=pool if use_mmr else top_k)
            return select_mmr_hits(raw, top_k=top_k, lambda_mult=mmr_lambda, dedup_threshold=dedup_threshold) if use_mmr else raw[:top_k]

        bm25_hits = self.bm25_index.search(
            query,
            top_k=pool,
            proper_noun_boost=proper_noun_boost,
            symbol_boost=symbol_boost,
        )
        vec_hits = self.vector_index.search(query, top_k=pool)
        fused = reciprocal_rank_fusion(
            bm25_hits,
            vec_hits,
            k=rrf_k,
            alpha=alpha,
            top_k=pool if (mode == "hybrid_rerank" or use_mmr) else top_k,
        )
        if mode == "hybrid_rerank":
            reranked = self.reranker.rerank(
                query,
                fused,
                top_k=pool if use_mmr else top_k,
                max_candidates=rerank_candidates,
                latency_budget_ms=latency_budget_ms,
            )
            return select_mmr_hits(reranked, top_k=top_k, lambda_mult=mmr_lambda, dedup_threshold=dedup_threshold) if use_mmr else reranked[:top_k]
        return select_mmr_hits(fused, top_k=top_k, lambda_mult=mmr_lambda, dedup_threshold=dedup_threshold) if use_mmr else fused[:top_k]


def evaluate_rrf_weights(
    retriever: HybridRagRetriever,
    queries_and_gold: Sequence[tuple[str, str]],
    *,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    rrf_k: int = 60,
    top_k: int = 5,
) -> dict[float, dict[str, float]]:
    """T1262: Benchmark RRF alpha weights (0.0=BM25-only .. 1.0=vector-only) on MRR, Recall@k, and NDCG@k."""
    if not queries_and_gold:
        return {float(a): {"mrr": 0.0, "recall_at_k": 0.0, "ndcg_at_k": 0.0} for a in alphas}
    report: dict[float, dict[str, float]] = {}
    n = float(len(queries_and_gold))
    for alpha in alphas:
        rr_sum = 0.0
        recall_hits = 0
        ndcg_sum = 0.0
        for query, gold_id in queries_and_gold:
            hits = retriever.search(query, top_k=top_k, mode="hybrid", alpha=alpha, rrf_k=rrf_k)
            ids = [h.chunk.doc_id for h in hits]
            if gold_id in ids:
                rank = ids.index(gold_id) + 1
                recall_hits += 1
                rr_sum += 1.0 / rank
                ndcg_sum += 1.0 / math.log2(rank + 1)
        report[float(alpha)] = {
            "mrr": round(rr_sum / n, 4),
            "recall_at_k": round(recall_hits / n, 4),
            "ndcg_at_k": round(ndcg_sum / n, 4),
        }
    return report


def make_neural_reranker(
    reranker: Any,
    *,
    pair_tokenize_fn: Callable[[str, str], Sequence[int]] | None = None,
) -> CrossEncoderReranker:
    """T3092: Adapt ``engine.reranker.CrossEncoderReranker`` or ``Qwen3Reranker`` to ``rag_hybrid.CrossEncoderReranker``."""
    from engine.reranker import CrossEncoderReranker as NeuralCrossEncoderReranker
    from engine.reranker import Qwen3Reranker

    if isinstance(reranker, NeuralCrossEncoderReranker):
        cfg = reranker.encoder.config
        safe_max_len = max(
            1,
            cfg.max_position_embeddings - (cfg.padding_idx + 1 if cfg.arch == "xlm-roberta" else 0),
        )

        def _score_cross_encoder(query: str, text: str) -> float:
            if pair_tokenize_fn is not None:
                raw_ids = list(pair_tokenize_fn(query, text))
                ids = raw_ids[:safe_max_len] if raw_ids else [0]
            else:
                ids = default_pair_tokenize(
                    query,
                    text,
                    vocab_size=cfg.vocab_size,
                    max_length=safe_max_len,
                )
            logits = reranker.score_logits([ids])
            return float(logits[0])

        return CrossEncoderReranker(score_fn=_score_cross_encoder)

    if isinstance(reranker, Qwen3Reranker):
        if reranker.logit_fn is None:
            raise ValueError("Qwen3Reranker requires logit_fn to integrate with HybridRagRetriever.")

        logit_fn = reranker.logit_fn
        yes_id = reranker.yes_token_id
        no_id = reranker.no_token_id
        fallback_vocab = max(yes_id, no_id, 64) + 1

        def _score_qwen3(query: str, text: str) -> float:
            if pair_tokenize_fn is not None:
                raw_ids = list(pair_tokenize_fn(query, text))
                ids = raw_ids if raw_ids else [0]
            else:
                ids = default_pair_tokenize(query, text, vocab_size=fallback_vocab)
            logits = np.asarray(logit_fn(ids), dtype=np.float32).reshape(-1)
            return float(logits[yes_id] - logits[no_id])

        return CrossEncoderReranker(score_fn=_score_qwen3)

    raise TypeError(
        "reranker must be engine.reranker.CrossEncoderReranker or Qwen3Reranker, "
        f"got {type(reranker).__name__}"
    )
