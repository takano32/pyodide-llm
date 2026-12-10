"""engine/embeddings.py (T928.1.1): Local embeddings via hidden-state mean pooling & L2 norm.

Provides pure-NumPy mean pooling over token hidden states with optional attention masks,
L2 normalization, cosine similarity, and a deterministic lightweight n-gram hash fallback
embedder for browser-local RAG when no neural hidden-state extractor is attached.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]")


def l2_normalize(vectors: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D (D,) or 2D (N, D) float32 array without producing NaNs."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm <= eps:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / np.float32(norm)).astype(np.float32, copy=False)
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe = np.where(norms > eps, norms, np.float32(1.0))
        out = arr / safe
        zero_mask = (norms <= eps).reshape(-1)
        if np.any(zero_mask):
            out[zero_mask] = 0.0
        return out.astype(np.float32, copy=False)
    raise ValueError(f"l2_normalize expects 1D or 2D array, got shape {arr.shape}")


def mean_pool(
    hidden_states: np.ndarray,
    attention_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mean-pool token hidden states with optional binary/float attention mask.

    Supports shapes:
    - (seq_len, hidden_dim) -> (hidden_dim,)
    - (batch, seq_len, hidden_dim) -> (batch, hidden_dim)
    """
    hs = np.asarray(hidden_states, dtype=np.float32)
    if hs.ndim == 2:
        if hs.shape[0] == 0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        if attention_mask is None:
            return hs.mean(axis=0, dtype=np.float32)
        mask = np.asarray(attention_mask, dtype=np.float32).reshape(-1, 1)
        if mask.shape[0] != hs.shape[0]:
            raise ValueError(
                f"attention_mask length {mask.shape[0]} != seq_len {hs.shape[0]}"
            )
        denom = float(mask.sum())
        if denom <= 0.0:
            return np.zeros((hs.shape[1],), dtype=np.float32)
        return ((hs * mask).sum(axis=0) / np.float32(denom)).astype(np.float32)

    if hs.ndim == 3:
        if hs.shape[1] == 0:
            return np.zeros((hs.shape[0], hs.shape[2]), dtype=np.float32)
        if attention_mask is None:
            return hs.mean(axis=1, dtype=np.float32)
        mask = np.asarray(attention_mask, dtype=np.float32)
        if mask.ndim == 2:
            mask = mask[:, :, None]
        if mask.shape[:2] != hs.shape[:2]:
            raise ValueError(
                f"attention_mask shape {mask.shape[:2]} != hidden_states {hs.shape[:2]}"
            )
        denom = np.maximum(mask.sum(axis=1), np.float32(1e-12))
        pooled = (hs * mask).sum(axis=1) / denom
        empty_rows = (mask.sum(axis=1).reshape(-1) <= 0.0)
        if np.any(empty_rows):
            pooled[empty_rows] = 0.0
        return pooled.astype(np.float32)

    raise ValueError(f"mean_pool expects 2D or 3D hidden_states, got shape {hs.shape}")


def extract_embedding(
    hidden_states: np.ndarray,
    *,
    attention_mask: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Extract L2-normalized mean-pooled embedding(s) from hidden states."""
    pooled = mean_pool(hidden_states, attention_mask=attention_mask)
    if normalize:
        return l2_normalize(pooled)
    return pooled


def extract_model_embedding(
    model: Any,
    token_ids: list[int] | np.ndarray,
    *,
    attention_mask: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Extract an embedding from a local model exposing hidden states or token embeddings."""
    ids = [int(t) for t in token_ids]
    if hasattr(model, "encode_hidden") and callable(model.encode_hidden):
        hidden = np.asarray(model.encode_hidden(ids), dtype=np.float32)
        return extract_embedding(hidden, attention_mask=attention_mask, normalize=normalize)
    if hasattr(model, "hidden_states") and callable(model.hidden_states):
        hidden = np.asarray(model.hidden_states(ids), dtype=np.float32)
        return extract_embedding(hidden, attention_mask=attention_mask, normalize=normalize)
    if hasattr(model, "embed_tokens"):
        table = np.asarray(model.embed_tokens, dtype=np.float32)
        if not ids:
            return np.zeros((table.shape[-1],), dtype=np.float32)
        hidden = table[np.asarray(ids, dtype=np.int64)]
        return extract_embedding(hidden, attention_mask=attention_mask, normalize=normalize)
    raise TypeError("Model must provide encode_hidden(), hidden_states(), or embed_tokens")


def hash_embed(text: str, *, dim: int = 256) -> np.ndarray:
    """Deterministic pure-NumPy hashed word + char-trigram embedding (L2-normalized).

    Works for both Latin and Japanese/CJK text without requiring external weights.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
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


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and a 2D (N, D) matrix."""
    q = l2_normalize(np.asarray(query, dtype=np.float32).reshape(-1))
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {m.shape}")
    if m.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    m_norm = l2_normalize(m)
    return (m_norm @ q).astype(np.float32)
