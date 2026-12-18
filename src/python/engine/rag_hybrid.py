"""T963 & T1262: Hybrid RAG retrieval (NFKC-normalized Japanese script-boundary + N-gram + English BM25,
Reciprocal Rank Fusion weight evaluation, proper-noun boost, and lightweight Cross-Encoder Reranker)."""
from __future__ import annotations

import hashlib
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from engine.rag import (
    DEFAULT_MAX_CHUNKS,
    DEFAULT_MAX_INDEX_BYTES,
    DocumentChunk,
    SearchHit,
    VectorIndex,
)

if TYPE_CHECKING:
    from engine.encoder import BidirectionalEncoder, PoolingMode

RagSearchMode = Literal["vector", "hybrid", "hybrid_rerank"]

_EN_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*")
_CAMEL_SOURCE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")
_JP_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff々〆ヵヶ]+|[\u30a0-\u30ffー]+|[\u3040-\u309f]+")
_PROPER_TERM_RE = re.compile(
    r"(?:[A-Z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+|[A-Z]{2,}[0-9]*|[a-zA-Z]+-\d+[a-zA-Z0-9.]*|[\u30a0-\u30ffー]{3,}|[\u4e00-\u9fff]{3,})"
)
_JP_PARTICLES = frozenset({"の", "は", "が", "を", "に", "で", "と", "も", "へ", "や", "か", "ね", "よ"})

# T2828: Symbolic index patterns for Python, JS/TS, and Rust definitions
_SYMBOL_DEF_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Python: def / async def / class
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE),
    re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|:)", re.MULTILINE),
    # JS/TS: function / class / interface / type / enum / arrow-const
    re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*[<(]",
        re.MULTILINE,
    ),
    re.compile(
        r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
        re.MULTILINE,
    ),
    re.compile(
        r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b",
        re.MULTILINE,
    ),
    re.compile(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][A-Za-z0-9_$]*\s*=>)",
        re.MULTILINE,
    ),
    # Rust: fn / struct / enum / trait / mod / type / impl
    re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]",
        re.MULTILINE,
    ),
    re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|mod|type)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        re.MULTILINE,
    ),
    re.compile(
        r"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z_][A-Za-z0-9_:]*\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)\b",
        re.MULTILINE,
    ),
)


def normalize_rag_text(text: str) -> str:
    """Apply NFKC normalization so full-width ASCII and half-width katakana match canonical forms."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", text)


def tokenize_hybrid(text: str) -> list[str]:
    """T963.1.1 / T1262: Tokenize mixed English/code and Japanese text using NFKC normalization,
    script-boundary segmentation (Kanji/Katakana/Hiragana), compound terms, and CJK N-grams."""
    if not text:
        return []
    norm = normalize_rag_text(text)
    lower = norm.lower()
    tokens: list[str] = []
    for m in _EN_TOKEN_RE.finditer(lower):
        tok = m.group(0).strip("._-")
        if tok:
            tokens.append(tok)
            # Also split hyphen/dot/underscore compounds so both exact IDs and parts match
            if "-" in tok or "." in tok or "_" in tok:
                tokens.extend(sub for sub in re.split(r"[-._]", tok) if sub and sub != tok)
    # Emit camelCase / PascalCase sub-tokens for code identifier recall
    for m in _CAMEL_SOURCE_RE.finditer(norm):
        raw_ident = m.group(0).strip("_")
        if not raw_ident:
            continue
        parts = [p.lower() for p in _CAMEL_SPLIT_RE.findall(raw_ident) if p]
        if len(parts) > 1:
            tokens.extend(p for p in parts if p != raw_ident.lower())
    for m in _JP_SEGMENT_RE.finditer(lower):
        seg = m.group(0)
        if len(seg) == 1:
            if seg not in _JP_PARTICLES:
                tokens.append(seg)
            continue
        is_hiragana = "\u3040" <= seg[0] <= "\u309f"
        # Whole compound token for Kanji / Katakana runs (2..16 chars)
        if not is_hiragana and 2 <= len(seg) <= 16:
            tokens.append(seg)
        # Bigrams for Japanese compound precision
        tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        # Unigrams for Kanji/Katakana recall (skip Hiragana unigram noise)
        if not is_hiragana:
            tokens.extend(seg)
    return tokens


def extract_proper_terms(text: str) -> set[str]:
    """Extract proper-noun / model-ID / Japanese compound candidates for exact-match boost."""
    if not text:
        return set()
    norm = normalize_rag_text(text)
    return {m.group(0).lower() for m in _PROPER_TERM_RE.finditer(norm) if len(m.group(0)) >= 2}


def split_identifier_parts(identifier: str) -> list[str]:
    """T2828: Split camelCase, PascalCase, and snake_case identifiers into lowercase sub-tokens."""
    norm = normalize_rag_text(identifier).strip()
    if not norm:
        return []
    parts: list[str] = []
    for seg in re.split(r"[_.\-]+", norm):
        if not seg:
            continue
        for p in _CAMEL_SPLIT_RE.findall(seg):
            low = p.lower()
            if low:
                parts.append(low)
    return parts


def extract_code_symbols(text: str) -> set[str]:
    """T2828: Extract declared function, class, type, and struct symbol names from source code."""
    if not text:
        return set()
    norm = normalize_rag_text(text)
    symbols: set[str] = set()
    for pat in _SYMBOL_DEF_PATTERNS:
        for match in pat.finditer(norm):
            sym = match.group(1).strip().lower()
            if len(sym) >= 2:
                symbols.add(sym)
    return symbols


def extract_query_symbol_candidates(query: str) -> set[str]:
    """T2828: Extract candidate code symbol identifiers from a user search query."""
    if not query:
        return set()
    norm = normalize_rag_text(query)
    candidates: set[str] = set()
    for match in _CAMEL_SOURCE_RE.finditer(norm):
        ident = match.group(0).strip("_")
        low = ident.lower()
        if len(low) < 2 or low.isdigit() or low in _EN_STOPWORDS:
            continue
        candidates.add(low)
    return candidates


def _chunk_key(chunk: DocumentChunk) -> tuple[str, int]:
    return (chunk.doc_id, chunk.chunk_index)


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
        proper_terms = extract_proper_terms(query) if proper_noun_boost > 1.0 else set()
        query_symbols = extract_query_symbol_candidates(query) if symbol_boost > 1.0 else set()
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
def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = a.keys() & b.keys()
    if not common:
        return 0.0
    dot_val = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    denom = norm_a * norm_b
    return float(dot_val / denom) if denom > 1e-12 else 0.0


def _cosine_dense(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot_val = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for i in range(n):
        va = float(a[i])
        vb = float(b[i])
        dot_val += va * vb
        norm_a += va * va
        norm_b += vb * vb
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return float(dot_val / denom) if denom > 1e-12 else 0.0


def _chunk_similarity(
    a: DocumentChunk,
    b: DocumentChunk,
    *,
    tf_cache: dict[tuple[str, int], Counter[str]],
    vector_lookup: Callable[[DocumentChunk], Sequence[float] | None] | None = None,
) -> float:
    if normalize_rag_text(a.text).strip().lower() == normalize_rag_text(b.text).strip().lower():
        return 1.0
    if vector_lookup is not None:
        va = vector_lookup(a)
        vb = vector_lookup(b)
        if va is not None and vb is not None:
            return max(0.0, min(1.0, _cosine_dense(va, vb)))
    ka = _chunk_key(a)
    kb = _chunk_key(b)
    if ka not in tf_cache:
        tf_cache[ka] = Counter(tokenize_hybrid(a.text))
    if kb not in tf_cache:
        tf_cache[kb] = Counter(tokenize_hybrid(b.text))
    return _cosine_counter(tf_cache[ka], tf_cache[kb])


def deduplicate_near_duplicate_hits(
    hits: Sequence[SearchHit],
    *,
    similarity_threshold: float = 0.92,
    vector_lookup: Callable[[DocumentChunk], Sequence[float] | None] | None = None,
) -> list[SearchHit]:
    """T1284: Remove exact and high-cosine near-duplicate chunks while keeping top-ranked representatives."""
    if not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be in (0.0, 1.0].")
    if not hits:
        return []
    tf_cache: dict[tuple[str, int], Counter[str]] = {}
    kept: list[SearchHit] = []
    for cand in sorted(hits, key=lambda h: h.score, reverse=True):
        is_dup = any(
            _chunk_similarity(cand.chunk, prev.chunk, tf_cache=tf_cache, vector_lookup=vector_lookup)
            >= similarity_threshold
            for prev in kept
        )
        if not is_dup:
            kept.append(cand)
    return kept


def select_mmr_hits(
    hits: Sequence[SearchHit],
    *,
    top_k: int = 5,
    lambda_mult: float = 0.7,
    dedup_threshold: float = 0.92,
    vector_lookup: Callable[[DocumentChunk], Sequence[float] | None] | None = None,
) -> list[SearchHit]:
    """T1284: Maximal Marginal Relevance (MMR) selection with near-duplicate suppression."""
    if not (0.0 <= lambda_mult <= 1.0):
        raise ValueError("lambda_mult must be in [0.0, 1.0].")
    if top_k <= 0 or not hits:
        return []
    deduped = deduplicate_near_duplicate_hits(
        hits,
        similarity_threshold=dedup_threshold,
        vector_lookup=vector_lookup,
    )
    if len(deduped) <= 1 or top_k == 1:
        return deduped[:top_k]

    scores = [h.score for h in deduped]
    s_min = min(scores)
    s_max = max(scores)
    span = s_max - s_min
    norm_rel = [1.0 if span <= 1e-12 else (s - s_min) / span for s in scores]

    tf_cache: dict[tuple[str, int], Counter[str]] = {}
    selected_idx: list[int] = [0]
    remaining = set(range(1, len(deduped)))

    while remaining and len(selected_idx) < top_k:
        best_idx = -1
        best_mmr = -1e18
        for idx in sorted(remaining):
            max_sim = max(
                _chunk_similarity(
                    deduped[idx].chunk,
                    deduped[sel].chunk,
                    tf_cache=tf_cache,
                    vector_lookup=vector_lookup,
                )
                for sel in selected_idx
            )
            mmr_score = lambda_mult * norm_rel[idx] - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected_idx.append(best_idx)
        remaining.remove(best_idx)

    return [deduped[i] for i in selected_idx]


def evaluate_mmr_diversity(
    hits: Sequence[SearchHit],
    *,
    top_k: int = 5,
    lambda_mult: float = 0.7,
    dedup_threshold: float = 0.92,
    vector_lookup: Callable[[DocumentChunk], Sequence[float] | None] | None = None,
) -> dict[str, float | int]:
    """T1284: Quantitatively compare baseline top-k vs MMR redundancy and unique document coverage."""
    baseline = sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]
    mmr_sel = select_mmr_hits(
        hits,
        top_k=top_k,
        lambda_mult=lambda_mult,
        dedup_threshold=dedup_threshold,
        vector_lookup=vector_lookup,
    )
    tf_cache: dict[tuple[str, int], Counter[str]] = {}

    def _mean_pairwise_sim(items: Sequence[SearchHit]) -> float:
        if len(items) < 2:
            return 0.0
        total = 0.0
        pairs = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                total += _chunk_similarity(
                    items[i].chunk,
                    items[j].chunk,
                    tf_cache=tf_cache,
                    vector_lookup=vector_lookup,
                )
                pairs += 1
        return round(total / pairs, 4) if pairs else 0.0

    base_red = _mean_pairwise_sim(baseline)
    mmr_red = _mean_pairwise_sim(mmr_sel)
    return {
        "baseline_count": len(baseline),
        "mmr_count": len(mmr_sel),
        "baseline_redundancy": base_red,
        "mmr_redundancy": mmr_red,
        "redundancy_reduction": round(base_red - mmr_red, 4),
        "unique_docs_baseline": len({h.chunk.doc_id for h in baseline}),
        "unique_docs_mmr": len({h.chunk.doc_id for h in mmr_sel}),
    }


_FOLLOWUP_EN_RE = re.compile(
    r"\b(?:it|its|it's|that|those|this|these|they|them|their|theirs|such|former|latter|same)\b",
    re.IGNORECASE,
)
_FOLLOWUP_JP_RE = re.compile(
    r"(?:それら|これら|あれら|それ|これ|あれ|その|この|あの|そこ|ここ|あそこ|さっき|先ほど|前述|上記)"
)
_EN_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "just", "me", "more", "my", "no", "not", "of", "on", "or",
        "our", "out", "please", "same", "she", "so", "some", "such", "tell",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "up", "us", "very", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "would",
        "you", "your", "about", "above", "detail", "details", "explain",
    }
)
_JP_KEYWORD_RE = re.compile(r"[\u4e00-\u9fff々〆ヵヶ]{2,16}|[\u30a0-\u30ffー]{2,16}")
_JP_STOPWORDS = frozenset(
    {
        "それ", "これ", "あれ", "どれ", "その", "この", "あの", "そこ", "ここ", "あそこ",
        "それら", "これら", "あれら", "さっき", "先ほど", "前述", "上記", "同じ",
        "詳しく", "教えて", "ください", "お願い", "について", "とは", "ですか", "ます",
    }
)


def _needs_followup_expansion(query: str) -> bool:
    return bool(_FOLLOWUP_EN_RE.search(query) or _FOLLOWUP_JP_RE.search(query))


def _extract_salient_terms(text: str) -> list[str]:
    norm = normalize_rag_text(text)
    terms: list[str] = []
    # Preserve original casing for proper IDs while filtering stopwords case-insensitively.
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", norm):
        tok = m.group(0).strip("._-")
        if len(tok) < 2 or tok.isdigit():
            continue
        if tok.lower() in _EN_STOPWORDS:
            continue
        terms.append(tok)
    for m in _JP_KEYWORD_RE.finditer(norm):
        seg = m.group(0)
        if seg in _JP_STOPWORDS:
            continue
        terms.append(seg)
    return terms


def expand_followup_query(
    query: str,
    history: Sequence[str] | None = None,
    *,
    max_terms: int = 6,
) -> str:
    """T2824: Expand conversational follow-up queries containing pronouns/demonstratives
    using deterministic keyword extraction from recent history (no LLM/network calls)."""
    clean_query = normalize_rag_text(query).strip()
    if not clean_query or not history or max_terms <= 0:
        return clean_query
    if not _needs_followup_expansion(clean_query):
        return clean_query

    q_lower = clean_query.lower()
    seen: set[str] = {tok.lower() for tok in _extract_salient_terms(clean_query)}
    selected: list[str] = []

    # Walk recent history turns newest-first so immediate context takes priority.
    recent_turns = [t for t in history[-6:] if t and t.strip()]
    for turn in reversed(recent_turns):
        for term in _extract_salient_terms(turn):
            low = term.lower()
            if low in seen or low in q_lower:
                continue
            seen.add(low)
            selected.append(term)
            if len(selected) >= max_terms:
                return f"{clean_query} {' '.join(selected)}"

    if not selected:
        return clean_query
    return f"{clean_query} {' '.join(selected)}"


def _hash_token_id(token: str, vocab_size: int, *, reserve_low: int = 4) -> int:
    """Deterministically map a string token into ``[low, vocab_size - 1]``."""
    if vocab_size <= 1:
        return 0
    low = min(reserve_low, vocab_size - 1)
    span = max(1, vocab_size - low)
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return low + (int.from_bytes(digest, "little") % span)


def default_encoder_tokenize(
    text: str,
    *,
    vocab_size: int,
    max_length: int = 512,
    cls_token_id: int = 1,
    sep_token_id: int = 2,
) -> list[int]:
    """Deterministic fallback tokenizer mapping text into valid encoder token IDs."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    cls_id = min(cls_token_id, vocab_size - 1)
    sep_id = min(sep_token_id, vocab_size - 1)
    tokens = tokenize_hybrid(text)
    if not tokens:
        return [cls_id]
    reserve = 4 if vocab_size > 4 else 0
    body_limit = max(1, max_length - 2) if max_length >= 3 else max_length
    body = [_hash_token_id(tok, vocab_size, reserve_low=reserve) for tok in tokens[:body_limit]]
    if max_length >= 3:
        return [cls_id, *body, sep_id]
    return body[:max_length]


def default_pair_tokenize(
    query: str,
    document: str,
    *,
    vocab_size: int,
    max_length: int = 512,
    cls_token_id: int = 1,
    sep_token_id: int = 2,
) -> list[int]:
    """Deterministic fallback pair tokenizer ``[CLS] query [SEP] document [SEP]``."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    cls_id = min(cls_token_id, vocab_size - 1)
    sep_id = min(sep_token_id, vocab_size - 1)
    reserve = 4 if vocab_size > 4 else 0
    q_toks = [_hash_token_id(t, vocab_size, reserve_low=reserve) for t in tokenize_hybrid(query)]
    d_toks = [_hash_token_id(t, vocab_size, reserve_low=reserve) for t in tokenize_hybrid(document)]
    if max_length < 4:
        combined = (q_toks + d_toks)[:max_length]
        return combined if combined else [cls_id]
    budget = max_length - 3
    q_budget = min(len(q_toks), max(1, budget // 3))
    d_budget = max(0, budget - q_budget)
    return [cls_id, *q_toks[:q_budget], sep_id, *d_toks[:d_budget], sep_id]


def pad_token_id_batch(
    sequences: Sequence[Sequence[int]],
    *,
    pad_token_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad variable-length token ID sequences into ``(input_ids, attention_mask)`` int64 matrices."""
    if not sequences:
        return np.zeros((0, 0), dtype=np.int64), np.zeros((0, 0), dtype=np.int64)
    max_len = max(len(seq) for seq in sequences)
    if max_len == 0:
        raise ValueError("Token ID sequences must be non-empty.")
    batch = len(sequences)
    ids = np.full((batch, max_len), int(pad_token_id), dtype=np.int64)
    mask = np.zeros((batch, max_len), dtype=np.int64)
    for i, seq in enumerate(sequences):
        if len(seq) == 0:
            raise ValueError(f"Token ID sequence at index {i} is empty.")
        n = len(seq)
        ids[i, :n] = np.asarray(seq, dtype=np.int64)
        mask[i, :n] = 1
    return ids, mask


def make_encoder_embed_fn(
    encoder: BidirectionalEncoder,
    *,
    tokenize_fn: Callable[[str], Sequence[int]] | None = None,
    pooling: PoolingMode | None = None,
    normalize: bool | None = None,
) -> Callable[[str], np.ndarray]:
    """T3092: Adapt ``engine.encoder.BidirectionalEncoder`` into a ``VectorIndex`` embed_fn."""
    cfg = encoder.config
    # XLM-RoBERTa shifts positions past padding_idx, so keep max_length within safe bounds.
    safe_max_len = max(
        1,
        cfg.max_position_embeddings - (cfg.padding_idx + 1 if cfg.arch == "xlm-roberta" else 0),
    )

    def _embed(text: str) -> np.ndarray:
        if tokenize_fn is not None:
            raw_ids = list(tokenize_fn(text))
            ids = raw_ids[:safe_max_len] if raw_ids else [0]
        else:
            ids = default_encoder_tokenize(
                text,
                vocab_size=cfg.vocab_size,
                max_length=safe_max_len,
            )
        vec = encoder.encode(ids, pooling=pooling, normalize=normalize)
        return np.asarray(vec, dtype=np.float32).reshape(-1)

    return _embed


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
