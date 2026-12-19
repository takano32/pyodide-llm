"""engine/reranker.py (T3075): Cross-Encoder & Qwen3-Reranker (yes/no logit) reranking helpers.

Provides:
- ``CrossEncoderReranker``: scores ``(query, document)`` token sequences using a
  ``BidirectionalEncoder`` plus a linear classification head.
- ``qwen3_reranker_score`` / ``Qwen3Reranker``: computes calibrated relevance
  probabilities ``P(yes | yes, no) = sigmoid(logit_yes - logit_no)`` from causal LM logits.
- ``rerank_by_cosine``: bi-encoder ranking wrapper over ``engine.embeddings.cosine_similarity``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.embeddings import cosine_similarity
from engine.encoder import BidirectionalEncoder

__all__ = [
    "DEFAULT_QWEN3_RERANKER_INSTRUCTION",
    "CrossEncoderReranker",
    "Qwen3Reranker",
    "RankedDocument",
    "format_qwen3_reranker_prompt",
    "qwen3_reranker_score",
    "rerank_by_cosine",
    "sigmoid",
]

DEFAULT_QWEN3_RERANKER_INSTRUCTION: str = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


@dataclass(frozen=True)
class RankedDocument:
    """Single reranked candidate entry."""

    index: int
    score: float
    text: str | None = None
    logit: float | None = None


def sigmoid(x: NDArray[Any]) -> NDArray[Any]:
    """Numerically stable element-wise sigmoid in float32."""
    x64 = np.asarray(x, dtype=np.float64)
    out = np.where(
        x64 >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x64, -80.0, 80.0))),
        np.exp(np.clip(x64, -80.0, 80.0)) / (1.0 + np.exp(np.clip(x64, -80.0, 80.0))),
    )
    return out.astype(np.float32)


def _rank_scores(
    scores: NDArray[Any],
    *,
    logits: NDArray[Any] | None = None,
    texts: Sequence[str] | None = None,
    top_k: int | None = None,
) -> list[RankedDocument]:
    if texts is not None and len(texts) != scores.shape[0]:
        raise ValueError(f"texts length {len(texts)} != number of candidates {scores.shape[0]}")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be non-negative")
    order = np.argsort(-scores, kind="stable")
    if top_k is not None:
        order = order[:top_k]
    return [
        RankedDocument(
            index=int(idx),
            score=float(scores[idx]),
            text=None if texts is None else texts[int(idx)],
            logit=None if logits is None else float(logits[idx]),
        )
        for idx in order
    ]


class CrossEncoderReranker:
    """Cross-encoder reranker backed by a ``BidirectionalEncoder`` and linear head."""

    def __init__(
        self,
        encoder: BidirectionalEncoder,
        head_weight: NDArray[Any],
        head_bias: float | NDArray[Any] = 0.0,
    ) -> None:
        self.encoder = encoder
        w = np.asarray(head_weight, dtype=np.float32)
        if w.ndim == 2 and w.shape[0] == 1:
            w = w[0]
        if w.ndim != 1 or w.shape[0] != encoder.config.hidden_size:
            raise ValueError(
                f"head_weight must have shape ({encoder.config.hidden_size},) or (1, {encoder.config.hidden_size}), "
                f"got {w.shape}"
            )
        self.head_weight = w
        self.head_bias = float(np.asarray(head_bias, dtype=np.float32).reshape(-1)[0])

    @classmethod
    def from_random(cls, encoder: BidirectionalEncoder, *, seed: int = 0) -> CrossEncoderReranker:
        """Create a cross-encoder with a deterministically initialized linear head."""
        rng = np.random.default_rng(seed)
        w = rng.normal(0.0, 0.02, size=(encoder.config.hidden_size,)).astype(np.float32)
        return cls(encoder, w, 0.0)

    def score_logits(
        self,
        pair_input_ids: Sequence[Sequence[int]] | NDArray[Any],
        *,
        attention_mask: NDArray[Any] | None = None,
        token_type_ids: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        """Compute raw scalar relevance logits for one or more ``(query, doc)`` pairs."""
        pooled = self.encoder.encode(
            pair_input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            normalize=False,
        )
        if pooled.ndim == 1:
            return np.asarray([float(pooled @ self.head_weight + self.head_bias)], dtype=np.float32)
        return (pooled @ self.head_weight + self.head_bias).astype(np.float32)

    def score(
        self,
        pair_input_ids: Sequence[Sequence[int]] | NDArray[Any],
        *,
        attention_mask: NDArray[Any] | None = None,
        token_type_ids: NDArray[Any] | None = None,
        apply_sigmoid: bool = True,
    ) -> NDArray[Any]:
        """Return relevance scores (probabilities when ``apply_sigmoid=True``)."""
        logits = self.score_logits(
            pair_input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return sigmoid(logits) if apply_sigmoid else logits

    def rerank(
        self,
        pair_input_ids: Sequence[Sequence[int]] | NDArray[Any],
        *,
        texts: Sequence[str] | None = None,
        attention_mask: NDArray[Any] | None = None,
        token_type_ids: NDArray[Any] | None = None,
        top_k: int | None = None,
        apply_sigmoid: bool = True,
    ) -> list[RankedDocument]:
        """Score and sort candidate ``(query, doc)`` pairs in descending relevance order."""
        logits = self.score_logits(
            pair_input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        scores = sigmoid(logits) if apply_sigmoid else logits
        return _rank_scores(scores, logits=logits, texts=texts, top_k=top_k)


def format_qwen3_reranker_prompt(
    query: str,
    document: str,
    *,
    instruction: str = DEFAULT_QWEN3_RERANKER_INSTRUCTION,
) -> str:
    """Format a query/document pair using the standard Qwen3-Reranker instruction prompt."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


def qwen3_reranker_score(
    logits: NDArray[Any],
    yes_token_id: int,
    no_token_id: int,
) -> NDArray[Any]:
    """Compute Qwen3-Reranker probability ``P(yes | yes, no) = sigmoid(logit_yes - logit_no)``.

    Supports 1D ``(vocab,)`` -> ``(1,)`` and 2D ``(batch, vocab)`` -> ``(batch,)`` logits.
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("logits contain non-finite values (NaN/Inf).")
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"logits must be 1D (vocab,) or 2D (batch, vocab), got shape {arr.shape}")

    vocab_size = arr.shape[1]
    if not (0 <= yes_token_id < vocab_size):
        raise ValueError(f"yes_token_id {yes_token_id} out of range for vocab_size {vocab_size}")
    if not (0 <= no_token_id < vocab_size):
        raise ValueError(f"no_token_id {no_token_id} out of range for vocab_size {vocab_size}")

    diff = arr[:, yes_token_id] - arr[:, no_token_id]
    return sigmoid(diff)


class Qwen3Reranker:
    """Qwen3-Reranker wrapper using yes/no token logit scoring."""

    def __init__(
        self,
        *,
        yes_token_id: int,
        no_token_id: int,
        logit_fn: Callable[[Sequence[int]], NDArray[Any]] | None = None,
    ) -> None:
        if yes_token_id < 0 or no_token_id < 0:
            raise ValueError("yes_token_id and no_token_id must be non-negative")
        if yes_token_id == no_token_id:
            raise ValueError("yes_token_id and no_token_id must be distinct")
        self.yes_token_id = yes_token_id
        self.no_token_id = no_token_id
        self.logit_fn = logit_fn

    def score_from_logits(self, logits: NDArray[Any]) -> NDArray[Any]:
        """Compute calibrated ``P(yes | yes, no)`` scores directly from final-token logits."""
        return qwen3_reranker_score(logits, self.yes_token_id, self.no_token_id)

    def rerank_logits(
        self,
        logits: NDArray[Any],
        *,
        texts: Sequence[str] | None = None,
        top_k: int | None = None,
    ) -> list[RankedDocument]:
        """Rank candidates from a 2D ``(num_docs, vocab)`` logit matrix."""
        arr = np.asarray(logits, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"rerank_logits expects 2D (num_docs, vocab), got shape {arr.shape}")
        if arr.shape[0] == 0:
            return []
        scores = self.score_from_logits(arr)
        diffs = (arr[:, self.yes_token_id] - arr[:, self.no_token_id]).astype(np.float32)
        return _rank_scores(scores, logits=diffs, texts=texts, top_k=top_k)

    def rerank(
        self,
        batch_input_ids: Sequence[Sequence[int]],
        *,
        texts: Sequence[str] | None = None,
        top_k: int | None = None,
    ) -> list[RankedDocument]:
        """Score each token sequence via ``logit_fn`` and return candidates sorted by score."""
        if self.logit_fn is None:
            raise ValueError("logit_fn must be provided to call rerank().")
        if not batch_input_ids:
            return []
        rows = [np.asarray(self.logit_fn(ids), dtype=np.float32) for ids in batch_input_ids]
        matrix = np.stack(rows, axis=0)
        return self.rerank_logits(matrix, texts=texts, top_k=top_k)


def rerank_by_cosine(
    query_embedding: NDArray[Any],
    document_embeddings: NDArray[Any],
    *,
    texts: Sequence[str] | None = None,
    top_k: int | None = None,
) -> list[RankedDocument]:
    """Rank document embeddings by descending cosine similarity to ``query_embedding``."""
    sims = cosine_similarity(query_embedding, document_embeddings)
    return _rank_scores(sims, texts=texts, top_k=top_k)
