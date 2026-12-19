"""Post-retrieval diversity (dedup/MMR), follow-up query expansion, and encoder adapter helpers for Hybrid RAG."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from engine.rag import DocumentChunk, SearchHit
from engine.rag_hybrid_text import _EN_STOPWORDS, _chunk_key, normalize_rag_text, tokenize_hybrid

if TYPE_CHECKING:
    from engine.encoder import BidirectionalEncoder, PoolingMode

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
) -> tuple[NDArray[Any], NDArray[Any]]:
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
) -> Callable[[str], NDArray[Any]]:
    """T3092: Adapt ``engine.encoder.BidirectionalEncoder`` into a ``VectorIndex`` embed_fn."""
    cfg = encoder.config
    # XLM-RoBERTa shifts positions past padding_idx, so keep max_length within safe bounds.
    safe_max_len = max(
        1,
        cfg.max_position_embeddings - (cfg.padding_idx + 1 if cfg.arch == "xlm-roberta" else 0),
    )

    def _embed(text: str) -> NDArray[Any]:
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

__all__ = [
    "_FOLLOWUP_EN_RE",
    "_FOLLOWUP_JP_RE",
    "_JP_KEYWORD_RE",
    "_JP_STOPWORDS",
    "_chunk_similarity",
    "_cosine_counter",
    "_cosine_dense",
    "_extract_salient_terms",
    "_hash_token_id",
    "_needs_followup_expansion",
    "deduplicate_near_duplicate_hits",
    "default_encoder_tokenize",
    "default_pair_tokenize",
    "evaluate_mmr_diversity",
    "expand_followup_query",
    "make_encoder_embed_fn",
    "pad_token_id_batch",
    "select_mmr_hits",
]
