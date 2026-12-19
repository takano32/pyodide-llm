"""engine/embeddings.py (T928.1.1, T1618): Local embeddings via hidden-state mean pooling & L2 norm.

Provides pure-NumPy mean pooling over token hidden states with optional attention masks,
L2 normalization, cosine similarity, and a deterministic lightweight n-gram hash fallback
embedder for browser-local RAG when no neural hidden-state extractor is attached.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "MAX_EMBEDDING_DIM",
    "MAX_HASH_TEXT_CHARS",
    "MAX_TOKEN_IDS",
    "cosine_similarity",
    "extract_embedding",
    "extract_model_embedding",
    "hash_embed",
    "l2_normalize",
    "mean_pool",
]

MAX_EMBEDDING_DIM: int = 65_536
MAX_TOKEN_IDS: int = 1_048_576
MAX_HASH_TEXT_CHARS: int = 1_000_000

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]")


def _require_finite_array(arr: NDArray[Any], label: str) -> None:
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values (NaN/Inf).")


def _validate_token_ids(token_ids: Sequence[int] | NDArray[Any]) -> list[int]:
    if isinstance(token_ids, (str, bytes, bytearray)):
        raise TypeError(f"token_ids must be a 1D sequence of integers, got {type(token_ids).__name__}")
    if isinstance(token_ids, np.ndarray):
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids array must be 1D, got shape {token_ids.shape}")
        if token_ids.dtype == np.bool_ or not np.issubdtype(token_ids.dtype, np.integer):
            raise ValueError(f"token_ids array must contain integers, got dtype {token_ids.dtype}")
        if token_ids.size > MAX_TOKEN_IDS:
            raise ValueError(f"token_ids length {token_ids.size} exceeds MAX_TOKEN_IDS ({MAX_TOKEN_IDS})")
        ids = [int(t) for t in token_ids.tolist()]
    elif isinstance(cast(object, token_ids), Sequence):
        if len(token_ids) > MAX_TOKEN_IDS:
            raise ValueError(f"token_ids length {len(token_ids)} exceeds MAX_TOKEN_IDS ({MAX_TOKEN_IDS})")
        ids: list[int] = []
        for idx, tok in enumerate(token_ids):
            if isinstance(tok, bool) or not isinstance(cast(object, tok), (int, np.integer)):
                raise ValueError(f"token_ids[{idx}] must be an integer, got {tok!r}")
            ids.append(int(tok))
    else:
        raise TypeError(f"token_ids must be a 1D sequence or ndarray of integers, got {type(token_ids).__name__}")

    for idx, tok in enumerate(ids):
        if tok < 0:
            raise ValueError(f"Negative token ID {tok} at index {idx} is not allowed.")
    return ids


def l2_normalize(vectors: NDArray[Any], *, eps: float = 1e-12) -> NDArray[Any]:
    """L2-normalize a 1D (D,) or 2D (N, D) float32 array without producing NaNs."""
    if isinstance(eps, bool) or not isinstance(cast(object, eps), (int, float)) or not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError(f"eps must be a finite non-negative float, got {eps!r}")
    eps_f64 = float(eps)

    arr = np.asarray(vectors, dtype=np.float32)
    _require_finite_array(arr, "l2_normalize input")
    if arr.ndim == 1:
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)
        arr64 = arr.astype(np.float64)
        norm = float(np.linalg.norm(arr64))
        if norm <= eps_f64:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr64 / norm).astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return np.zeros_like(arr, dtype=np.float32)
        arr64 = arr.astype(np.float64)
        norms = np.linalg.norm(arr64, axis=1, keepdims=True)
        safe = np.where(norms > eps_f64, norms, 1.0)
        out = arr64 / safe
        zero_mask = (norms <= eps_f64).reshape(-1)
        if np.any(zero_mask):
            out[zero_mask] = 0.0
        return out.astype(np.float32)
    raise ValueError(f"l2_normalize expects 1D or 2D array, got shape {arr.shape}")


def mean_pool(
    hidden_states: NDArray[Any],
    attention_mask: NDArray[Any] | None = None,
) -> NDArray[Any]:
    """Mean-pool token hidden states with optional binary/float attention mask.

    Supports shapes:
    - (seq_len, hidden_dim) -> (hidden_dim,)
    - (batch, seq_len, hidden_dim) -> (batch, hidden_dim)
    """
    hs = np.asarray(hidden_states, dtype=np.float32)
    _require_finite_array(hs, "hidden_states")
    if hs.ndim == 2:
        if hs.shape[0] == 0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        if attention_mask is None:
            return hs.mean(axis=0, dtype=np.float64).astype(np.float32)
        raw_mask = np.asarray(attention_mask, dtype=np.float32)
        _require_finite_array(raw_mask, "attention_mask")
        if raw_mask.size > 0 and float(np.min(raw_mask)) < 0.0:
            raise ValueError("attention_mask must contain non-negative values.")
        if raw_mask.ndim == 1:
            mask = raw_mask[:, None]
        elif raw_mask.ndim == 2 and raw_mask.shape[1] == 1:
            mask = raw_mask
        else:
            raise ValueError(f"attention_mask for 2D hidden_states must be 1D or (seq, 1), got shape {raw_mask.shape}")
        if mask.shape[0] != hs.shape[0]:
            raise ValueError(f"attention_mask length {mask.shape[0]} != seq_len {hs.shape[0]}")
        mask64 = mask.astype(np.float64)
        denom = float(mask64.sum())
        if denom <= 0.0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        return ((hs.astype(np.float64) * mask64).sum(axis=0) / denom).astype(np.float32)

    if hs.ndim == 3:
        if hs.shape[1] == 0:
            return np.zeros((hs.shape[0], hs.shape[2]), dtype=np.float32)
        if attention_mask is None:
            return hs.mean(axis=1, dtype=np.float64).astype(np.float32)
        raw_mask = np.asarray(attention_mask, dtype=np.float32)
        _require_finite_array(raw_mask, "attention_mask")
        if raw_mask.size > 0 and float(np.min(raw_mask)) < 0.0:
            raise ValueError("attention_mask must contain non-negative values.")
        if raw_mask.ndim == 2:
            mask = raw_mask[:, :, None]
        elif raw_mask.ndim == 3 and raw_mask.shape[2] == 1:
            mask = raw_mask
        else:
            raise ValueError(
                f"attention_mask for 3D hidden_states must be 2D or (batch, seq, 1), got shape {raw_mask.shape}"
            )
        if mask.shape[:2] != hs.shape[:2]:
            raise ValueError(f"attention_mask shape {mask.shape[:2]} != hidden_states {hs.shape[:2]}")
        mask64 = mask.astype(np.float64)
        mask_sums = mask64.sum(axis=1)
        denom = np.maximum(mask_sums, 1e-12)
        pooled = (hs.astype(np.float64) * mask64).sum(axis=1) / denom
        empty_rows = mask_sums.reshape(-1) <= 0.0
        if np.any(empty_rows):
            pooled[empty_rows] = 0.0
        return pooled.astype(np.float32)

    raise ValueError(f"mean_pool expects 2D or 3D hidden_states, got shape {hs.shape}")


def extract_embedding(
    hidden_states: NDArray[Any],
    *,
    attention_mask: NDArray[Any] | None = None,
    normalize: bool = True,
) -> NDArray[Any]:
    """Extract L2-normalized mean-pooled embedding(s) from hidden states."""
    pooled = mean_pool(hidden_states, attention_mask=attention_mask)
    if normalize:
        return l2_normalize(pooled)
    return pooled


def extract_model_embedding(
    model: Any,
    token_ids: Sequence[int] | NDArray[Any],
    *,
    attention_mask: NDArray[Any] | None = None,
    normalize: bool = True,
) -> NDArray[Any]:
    """Extract an embedding from a local model exposing hidden states or token embeddings."""
    ids = _validate_token_ids(token_ids)
    if hasattr(model, "encode_hidden") and callable(model.encode_hidden):
        hidden = np.asarray(model.encode_hidden(ids), dtype=np.float32)
        return extract_embedding(hidden, attention_mask=attention_mask, normalize=normalize)
    if hasattr(model, "hidden_states") and callable(model.hidden_states):
        hidden = np.asarray(model.hidden_states(ids), dtype=np.float32)
        return extract_embedding(hidden, attention_mask=attention_mask, normalize=normalize)
    if hasattr(model, "embed_tokens"):
        table = np.asarray(model.embed_tokens, dtype=np.float32)
        if table.ndim != 2 or table.shape[0] == 0 or table.shape[1] == 0:
            raise ValueError(f"embed_tokens must be a non-empty 2D weight table, got shape {table.shape}")
        if not ids:
            return np.zeros((table.shape[1],), dtype=np.float32)
        vocab_size = int(table.shape[0])
        for idx, tok in enumerate(ids):
            if tok >= vocab_size:
                raise ValueError(f"Token ID {tok} at index {idx} out of bounds for vocab size {vocab_size}.")
        hidden = table[np.asarray(ids, dtype=np.int64)]
        return extract_embedding(hidden, attention_mask=attention_mask, normalize=normalize)
    raise TypeError("Model must provide encode_hidden(), hidden_states(), or embed_tokens")


def hash_embed(text: str, *, dim: int = 256) -> NDArray[Any]:
    """Deterministic pure-NumPy hashed word + char-trigram embedding (L2-normalized).

    Works for both Latin and Japanese/CJK text without requiring external weights.
    """
    if not isinstance(cast(object, text), str):
        raise TypeError(f"hash_embed expects str text, got {type(text).__name__}")
    if isinstance(dim, bool) or not isinstance(cast(object, dim), int) or dim <= 0:
        raise ValueError("dim must be positive")
    if dim > MAX_EMBEDDING_DIM:
        raise ValueError(f"dim {dim} exceeds MAX_EMBEDDING_DIM ({MAX_EMBEDDING_DIM})")
    if len(text) > MAX_HASH_TEXT_CHARS:
        raise ValueError(f"text length {len(text)} exceeds MAX_HASH_TEXT_CHARS ({MAX_HASH_TEXT_CHARS})")
    vec = np.zeros((dim,), dtype=np.float32)
    lower = text.lower().strip()
    if not lower:
        return vec

    tokens = _WORD_RE.findall(lower)
    features: list[tuple[str, float]] = [(f"w:{tok}", 2.0) for tok in tokens]
    # Character bigrams & trigrams capture CJK compounds and morphological variants
    compact = re.sub(r"\s+", " ", lower)
    for n in (2, 3):
        if len(compact) >= n:
            for i in range(len(compact) - n + 1):
                gram = compact[i : i + n]
                if gram.strip():
                    features.append((f"g{n}:{gram}", 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[h % dim] += np.float32(sign * weight)

    return l2_normalize(vec)


def cosine_similarity(query: NDArray[Any], matrix: NDArray[Any]) -> NDArray[Any]:
    """Compute cosine similarity between a 1D query vector and a 2D (N, D) matrix."""
    q_raw = np.asarray(query, dtype=np.float32)
    if q_raw.ndim != 1:
        raise ValueError(f"Expected 1D query vector, got shape {q_raw.shape}")
    q = l2_normalize(q_raw)
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {m.shape}")
    if q.shape[0] != m.shape[1]:
        raise ValueError(f"Query dim {q.shape[0]} != matrix dim {m.shape[1]}")
    if m.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    m_norm = l2_normalize(m)
    return (m_norm @ q).astype(np.float32)
