"""engine/rag.py (T928.1.2 - T928.1.4, T1264): Lightweight NumPy local document RAG.

Provides:
- Overlapping boundary-aware document chunking (chunk_text)
- Pure-NumPy vector index & cosine top-k search with memory/chunk caps & incremental cancellation (VectorIndex)
- Context-budget-enforced RAG prompt assembly with inline citations (build_rag_prompt)
"""

from __future__ import annotations

import hashlib
import html as _html
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

from engine.embeddings import cosine_similarity, hash_embed, l2_normalize

DEFAULT_MAX_CHUNKS: int = 20_000
DEFAULT_MAX_INDEX_BYTES: int = 32 * 1024 * 1024  # 32 MiB soft ceiling for browser tab safety

_LOGGER = logging.getLogger(__name__)


class IndexCancelledError(RuntimeError):
    """Raised when incremental RAG indexing is cancelled by the caller."""


class IndexBudgetError(MemoryError):
    """Raised when adding a document would exceed VectorIndex memory or chunk limits."""


@dataclass(frozen=True)
class ReindexEvent:
    """Notification metadata emitted when VectorIndex re-indexes after an embedding dimension change (T2829)."""

    previous_dim: int
    new_dim: int
    reindexed_chunks: int
    reason: str
    message: str


@dataclass(frozen=True)
class IndexProgress:
    """Progress snapshot emitted during multi-document batch indexing (T1264)."""

    doc_index: int
    total_docs: int
    doc_id: str
    filename: str
    chunks_indexed: int
    estimated_bytes: int
    cancelled: bool = False


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk extracted from a local document."""

    doc_id: str
    filename: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk paired with its cosine similarity score and 1-based rank."""

    chunk: DocumentChunk
    score: float
    rank: int


@dataclass(frozen=True)
class RagPrompt:
    """Assembled RAG prompt with citation metadata and token budget accounting."""

    prompt: str
    citations: list[dict[str, Any]]
    used_tokens: int
    budget_tokens: int
    truncated: bool


def estimate_tokens(text: str) -> int:
    """Conservative mixed-language (Japanese/English/code) token count estimator."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Prefer splitting on paragraph, newline, sentence, or space near target_end."""
    if target_end >= len(text):
        return len(text)
    min_cut = start + max(1, (target_end - start) // 2)
    window = text[min_cut:target_end]
    for sep in ("\n\n", "\n", "。", ". ", "! ", "? ", " "):
        pos = window.rfind(sep)
        if pos >= 0:
            return min_cut + pos + len(sep)
    return target_end


def chunk_text(
    text: str,
    *,
    chunk_size: int = 400,
    overlap: int = 80,
    doc_id: str = "doc",
    filename: str = "document.txt",
) -> list[DocumentChunk]:
    """Split text into overlapping chunks while respecting natural boundaries when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not text or not text.strip():
        return []

    chunks: list[DocumentChunk] = []
    n = len(text)
    start = 0
    idx = 0

    while start < n:
        raw_end = min(n, start + chunk_size)
        end = _find_split_point(text, start, raw_end) if raw_end < n else n
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    filename=filename,
                    chunk_index=idx,
                    text=piece,
                    start_char=start,
                    end_char=end,
                )
            )
            idx += 1
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


class VectorIndex:
    """In-memory NumPy vector index for local document chunks with memory/chunk bounds & cancellation."""

    def __init__(
        self,
        *,
        embed_fn: Callable[[str], NDArray[Any]] | None = None,
        dim: int = 256,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_index_bytes: int = DEFAULT_MAX_INDEX_BYTES,
        on_reindex: Callable[[ReindexEvent], None] | None = None,
    ) -> None:
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive")
        if max_index_bytes <= 0:
            raise ValueError("max_index_bytes must be positive")
        self._dim = dim
        self._max_chunks = max_chunks
        self._max_index_bytes = max_index_bytes
        self._embed_fn: Callable[[str], NDArray[Any]] = (
            embed_fn if embed_fn is not None else (lambda s: hash_embed(s, dim=dim))
        )
        self._on_reindex = on_reindex
        self._last_reindex_event: ReindexEvent | None = None
        self._reindex_events: list[ReindexEvent] = []
        self._chunks: list[DocumentChunk] = []
        self._vectors: NDArray[Any] | None = None
        self._text_bytes: int = 0

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def last_reindex_event(self) -> ReindexEvent | None:
        return self._last_reindex_event

    @property
    def reindex_events(self) -> list[ReindexEvent]:
        return list(self._reindex_events)

    @property
    def chunks(self) -> list[DocumentChunk]:
        return list(self._chunks)

    @property
    def max_chunks(self) -> int:
        return self._max_chunks

    @property
    def max_index_bytes(self) -> int:
        return self._max_index_bytes

    def estimated_memory_bytes(self) -> int:
        """Estimate live RAM footprint of stored chunk text + float32 embedding matrix."""
        vec_bytes = int(self._vectors.nbytes) if self._vectors is not None else 0
        return self._text_bytes + vec_bytes + len(self._chunks) * 96

    def __len__(self) -> int:
        return len(self._chunks)

    def _estimate_incoming_bytes(self, new_chunks: Sequence[DocumentChunk], vec_dim: int) -> int:
        text_bytes = sum(len(c.text.encode("utf-8")) for c in new_chunks)
        vec_bytes = len(new_chunks) * vec_dim * 4
        return text_bytes + vec_bytes + len(new_chunks) * 96

    def _embed_normalized(self, text: str) -> NDArray[Any]:
        return l2_normalize(np.asarray(self._embed_fn(text), dtype=np.float32).reshape(-1))

    def _auto_reindex(self, new_dim: int, *, reason: str) -> ReindexEvent:
        prev_dim = int(self._vectors.shape[1]) if self._vectors is not None and self._vectors.ndim == 2 else self._dim
        if self._chunks:
            re_vecs: list[NDArray[Any]] = []
            for chunk in self._chunks:
                vec = self._embed_normalized(chunk.text)
                if vec.shape[0] != new_dim:
                    raise ValueError(
                        f"Inconsistent embedder output during re-index: expected {new_dim}, got {vec.shape[0]}"
                    )
                re_vecs.append(vec)
            new_mat = np.stack(re_vecs, axis=0).astype(np.float32)
            projected_bytes = self._text_bytes + int(new_mat.nbytes) + len(self._chunks) * 96
            if projected_bytes > self._max_index_bytes:
                raise IndexBudgetError(
                    f"Index memory budget exceeded ({projected_bytes} B > {self._max_index_bytes} B) during re-index."
                )
            self._vectors = new_mat
        else:
            self._vectors = None
        self._dim = new_dim
        event = ReindexEvent(
            previous_dim=prev_dim,
            new_dim=new_dim,
            reindexed_chunks=len(self._chunks),
            reason=reason,
            message=(
                f"Embedding dimension mismatch ({prev_dim} -> {new_dim}); "
                f"automatically re-indexed {len(self._chunks)} chunk(s)."
            ),
        )
        self._last_reindex_event = event
        self._reindex_events.append(event)
        _LOGGER.warning("%s", event.message)
        if self._on_reindex is not None:
            self._on_reindex(event)
        return event

    def set_embed_fn(
        self,
        embed_fn: Callable[[str], NDArray[Any]],
        *,
        dim: int | None = None,
        reindex_immediately: bool = False,
    ) -> ReindexEvent | None:
        """Switch the active embedding function and optionally re-index existing chunks immediately (T2829)."""
        self._embed_fn = embed_fn
        if reindex_immediately and self._chunks:
            probe_dim = dim if dim is not None else int(self._embed_normalized(self._chunks[0].text).shape[0])
            if self._vectors is None or self._vectors.shape[1] != probe_dim:
                return self._auto_reindex(probe_dim, reason="model_switched")
            self._dim = probe_dim
            return None
        if dim is not None:
            self._dim = dim
        return None

    def reindex(self, *, reason: str = "manual") -> ReindexEvent | None:
        """Explicitly re-embed all currently stored chunks with the active embed_fn."""
        if not self._chunks:
            return None
        probe_dim = int(self._embed_normalized(self._chunks[0].text).shape[0])
        return self._auto_reindex(probe_dim, reason=reason)

    def add_document(
        self,
        text: str,
        *,
        doc_id: str,
        filename: str,
        chunk_size: int = 400,
        overlap: int = 80,
        on_progress: Callable[[int, int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> list[DocumentChunk]:
        """Chunk a document, compute normalized embeddings, and append to the NumPy index."""
        if is_cancelled is not None and is_cancelled():
            raise IndexCancelledError(f"Indexing cancelled before starting '{filename}'.")

        new_chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            doc_id=doc_id,
            filename=filename,
        )
        if not new_chunks:
            self.remove_document(doc_id)
            return []

        # Compute post-replacement projected chunk & memory totals before mutating the index.
        existing_doc_chunks = [c for c in self._chunks if c.doc_id == doc_id]
        existing_doc_count = len(existing_doc_chunks)
        existing_doc_bytes = (
            sum(len(c.text.encode("utf-8")) for c in existing_doc_chunks)
            + existing_doc_count * self._dim * 4
            + existing_doc_count * 96
        )
        projected_chunks = len(self._chunks) - existing_doc_count + len(new_chunks)
        if projected_chunks > self._max_chunks:
            raise IndexBudgetError(
                f"Index chunk limit exceeded ({projected_chunks} > {self._max_chunks}) while adding '{filename}'."
            )
        projected_bytes = (
            max(0, self.estimated_memory_bytes() - existing_doc_bytes)
            + self._estimate_incoming_bytes(new_chunks, self._dim)
        )
        if projected_bytes > self._max_index_bytes:
            raise IndexBudgetError(
                f"Index memory budget exceeded ({projected_bytes} B > {self._max_index_bytes} B) while adding '{filename}'."
            )

        vecs: list[NDArray[Any]] = []
        total = len(new_chunks)
        for i, chunk in enumerate(new_chunks):
            if is_cancelled is not None and is_cancelled():
                raise IndexCancelledError(
                    f"Indexing cancelled during '{filename}' at chunk {i}/{total}."
                )
            vec = l2_normalize(np.asarray(self._embed_fn(chunk.text), dtype=np.float32).reshape(-1))
            vecs.append(vec)
            if on_progress is not None:
                on_progress(i + 1, total)

        mat = np.stack(vecs, axis=0).astype(np.float32)
        if self._vectors is not None and self._vectors.shape[0] > 0 and mat.shape[1] != self._vectors.shape[1]:
            self._auto_reindex(int(mat.shape[1]), reason="add_document_dim_mismatch")

        # Atomic commit: replace existing doc_id only after all embeddings succeed.
        self.remove_document(doc_id)
        if self._vectors is None or self._vectors.shape[0] == 0:
            self._vectors = mat
            self._dim = int(mat.shape[1])
        else:
            self._vectors = np.concatenate([self._vectors, mat], axis=0)
        self._chunks.extend(new_chunks)
        self._text_bytes += sum(len(c.text.encode("utf-8")) for c in new_chunks)
        return new_chunks

    def add_documents_batch(
        self,
        documents: Sequence[tuple[str, str, str]],
        *,
        chunk_size: int = 400,
        overlap: int = 80,
        on_progress: Callable[[IndexProgress], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """T1264: Incrementally index many documents with memory bounds, progress snapshots, and cancellation."""
        total_docs = len(documents)
        indexed_docs = 0
        cancelled = False

        for doc_idx, (doc_id, filename, text) in enumerate(documents, start=1):
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                if on_progress is not None:
                    on_progress(
                        IndexProgress(
                            doc_index=doc_idx - 1,
                            total_docs=total_docs,
                            doc_id=doc_id,
                            filename=filename,
                            chunks_indexed=len(self._chunks),
                            estimated_bytes=self.estimated_memory_bytes(),
                            cancelled=True,
                        )
                    )
                break
            try:
                self.add_document(
                    text,
                    doc_id=doc_id,
                    filename=filename,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    is_cancelled=is_cancelled,
                )
            except IndexCancelledError:
                cancelled = True
                if on_progress is not None:
                    on_progress(
                        IndexProgress(
                            doc_index=indexed_docs,
                            total_docs=total_docs,
                            doc_id=doc_id,
                            filename=filename,
                            chunks_indexed=len(self._chunks),
                            estimated_bytes=self.estimated_memory_bytes(),
                            cancelled=True,
                        )
                    )
                break
            indexed_docs += 1
            if on_progress is not None:
                on_progress(
                    IndexProgress(
                        doc_index=indexed_docs,
                        total_docs=total_docs,
                        doc_id=doc_id,
                        filename=filename,
                        chunks_indexed=len(self._chunks),
                        estimated_bytes=self.estimated_memory_bytes(),
                        cancelled=False,
                    )
                )

        return {
            "indexed_docs": indexed_docs,
            "total_docs": total_docs,
            "total_chunks": len(self._chunks),
            "estimated_bytes": self.estimated_memory_bytes(),
            "cancelled": cancelled,
        }

    def _remove_matching(self, predicate: Callable[[DocumentChunk], bool]) -> int:
        if not self._chunks:
            return 0
        keep_indices = [i for i, c in enumerate(self._chunks) if not predicate(c)]
        removed = len(self._chunks) - len(keep_indices)
        if removed == 0:
            return 0
        removed_bytes = sum(
            len(self._chunks[i].text.encode("utf-8"))
            for i, c in enumerate(self._chunks)
            if predicate(c)
        )
        self._text_bytes = max(0, self._text_bytes - removed_bytes)
        self._chunks = [self._chunks[i] for i in keep_indices]
        if self._vectors is not None:
            if keep_indices:
                self._vectors = self._vectors[keep_indices]
            else:
                self._vectors = None
        return removed

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and return count removed."""
        return self._remove_matching(lambda c: c.doc_id == doc_id)

    def remove_by_source(self, source: str) -> int:
        """Remove all chunks whose filename/source matches source and return count removed."""
        if not source:
            return 0
        return self._remove_matching(lambda c: c.filename == source)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for all indexed documents."""
        counts: dict[str, dict[str, Any]] = {}
        for chunk in self._chunks:
            if chunk.doc_id not in counts:
                counts[chunk.doc_id] = {
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "chunk_count": 0,
                }
            counts[chunk.doc_id]["chunk_count"] += 1
        return list(counts.values())

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = -1.0,
    ) -> list[SearchHit]:
        """Return top-k chunks ranked by cosine similarity."""
        if top_k <= 0 or not self._chunks or self._vectors is None:
            return []
        q_vec = self._embed_normalized(query)
        if self._vectors.shape[0] > 0 and q_vec.shape[0] != self._vectors.shape[1]:
            self._auto_reindex(int(q_vec.shape[0]), reason="search_dim_mismatch")
        scores = cosine_similarity(q_vec, self._vectors)
        k = min(top_k, len(self._chunks))
        order = np.argsort(-scores, kind="stable")[:k]
        hits: list[SearchHit] = []
        for rank, idx in enumerate(order, start=1):
            score = float(scores[int(idx)])
            if score < min_score:
                continue
            hits.append(SearchHit(chunk=self._chunks[int(idx)], score=score, rank=rank))
        return hits

    def add_pasted_source(
        self,
        raw_text: str,
        *,
        title: str | None = None,
        source_url: str | None = None,
        doc_id: str | None = None,
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> list[DocumentChunk]:
        """T1287: Add directly pasted text or URL+content as a knowledge source."""
        derived_id, filename, cleaned = normalize_pasted_source(
            raw_text,
            title=title,
            source_url=source_url,
        )
        return self.add_document(
            cleaned,
            doc_id=doc_id or derived_id,
            filename=filename,
            chunk_size=chunk_size,
            overlap=overlap,
        )

    def export_snapshot(self) -> str:
        """T1287: Export chunks and embedding vectors to a JSON snapshot for offline reload."""
        chunks_payload = [
            {
                "doc_id": c.doc_id,
                "filename": c.filename,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in self._chunks
        ]
        vectors_payload: list[Any] = self._vectors.tolist() if self._vectors is not None else []
        return json.dumps(
            {
                "version": 1,
                "dim": self._dim,
                "chunks": chunks_payload,
                "vectors": vectors_payload,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_snapshot(
        cls,
        snapshot_json: str,
        *,
        embed_fn: Callable[[str], NDArray[Any]] | None = None,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_index_bytes: int = DEFAULT_MAX_INDEX_BYTES,
    ) -> VectorIndex:
        """T1287: Restore an offline-searchable VectorIndex from a JSON snapshot."""
        payload_obj: Any = json.loads(snapshot_json)
        if not isinstance(payload_obj, dict):
            raise ValueError("Unsupported RAG snapshot version")
        payload = cast(dict[str, Any], payload_obj)
        if payload.get("version") != 1:
            raise ValueError("Unsupported RAG snapshot version")
        dim = int(payload.get("dim", 256))
        raw_chunks_obj = payload.get("chunks", [])
        raw_vectors_obj = payload.get("vectors", [])
        if not isinstance(raw_chunks_obj, list) or not isinstance(raw_vectors_obj, list):
            raise ValueError("Malformed RAG snapshot chunks or vectors")
        raw_chunks = cast(list[dict[str, Any]], raw_chunks_obj)
        raw_vectors = cast(list[Any], raw_vectors_obj)
        if len(raw_chunks) != len(raw_vectors):
            raise ValueError("RAG snapshot chunk/vector count mismatch")

        store = cls(
            embed_fn=embed_fn,
            dim=dim,
            max_chunks=max_chunks,
            max_index_bytes=max_index_bytes,
        )
        if not raw_chunks:
            return store

        chunks = [
            DocumentChunk(
                doc_id=str(item["doc_id"]),
                filename=str(item["filename"]),
                chunk_index=int(item["chunk_index"]),
                text=str(item["text"]),
                start_char=int(item["start_char"]),
                end_char=int(item["end_char"]),
            )
            for item in raw_chunks
        ]
        mat = np.asarray(raw_vectors, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(chunks):
            raise ValueError("RAG snapshot vectors must be a 2D matrix matching chunks")
        store._chunks = chunks
        store._vectors = mat
        store._text_bytes = sum(len(c.text.encode("utf-8")) for c in chunks)
        return store


_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_html_to_text(raw: str) -> str:
    """T1287: Strip HTML tags, scripts, and styles to clean plain text."""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _html.unescape(cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def normalize_pasted_source(
    raw: str,
    *,
    title: str | None = None,
    source_url: str | None = None,
) -> tuple[str, str, str]:
    """T1287: Normalize clipboard text or URL+content paste into (doc_id, filename, text)."""
    body = raw.strip()
    if not body:
        raise ValueError("Pasted source text must not be empty")

    detected_url = source_url.strip() if source_url else ""
    lines = body.splitlines()
    if not detected_url and lines:
        first = lines[0].strip()
        if re.match(r"^https?://\S+$", first, re.IGNORECASE):
            detected_url = first
            body = "\n".join(lines[1:]).strip()
            if not body:
                raise ValueError("URL paste must include body text for offline indexing")

    if detected_url:
        parsed = urlparse(detected_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Unsupported source URL scheme or host: {detected_url!r}")

    if "<html" in body.lower() or "<p>" in body.lower() or "<div" in body.lower():
        body = strip_html_to_text(body)
    if not body:
        raise ValueError("Pasted source produced empty text after normalization")

    if title and title.strip():
        filename = title.strip()
    elif detected_url:
        filename = detected_url
    else:
        first_line = body.splitlines()[0].strip()[:48]
        filename = f"pasted:{first_line}" if first_line else "pasted:note"

    digest = hashlib.sha256(f"{detected_url}\n{body}".encode()).hexdigest()[:12]
    doc_id = f"paste:{digest}"
    return doc_id, filename, body


def build_rag_prompt(
    query: str,
    hits: Sequence[SearchHit],
    *,
    max_context_tokens: int = 1024,
    count_tokens: Callable[[str], int] | None = None,
) -> RagPrompt:
    """Assemble a citation-grounded RAG prompt strictly within max_context_tokens."""
    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be positive")

    counter = count_tokens if count_tokens is not None else estimate_tokens
    header = (
        "Answer the question using the local reference excerpts below. "
        "Cite sources inline as [1], [2], etc.\n\nReferences:\n"
    )
    footer = f"\nQuestion: {query}\nAnswer:"
    base_tokens = counter(header + footer)
    remaining = max(0, max_context_tokens - base_tokens)

    selected_blocks: list[str] = []
    citations: list[dict[str, Any]] = []
    used_for_refs = 0
    truncated = False

    for cite_num, hit in enumerate(hits, start=1):
        prefix = f"[{cite_num}] {hit.chunk.filename} (chars {hit.chunk.start_char}-{hit.chunk.end_char}, score={hit.score:.2f}):\n"
        block = f"{prefix}{hit.chunk.text}\n"
        cost = counter(block)
        if used_for_refs + cost <= remaining:
            selected_blocks.append(block)
            used_for_refs += cost
            citations.append(
                {
                    "index": cite_num,
                    "doc_id": hit.chunk.doc_id,
                    "filename": hit.chunk.filename,
                    "chunk_index": hit.chunk.chunk_index,
                    "score": round(hit.score, 4),
                    "snippet": hit.chunk.text,
                }
            )
            continue

        # Try fitting a truncated prefix of this chunk if room remains
        left = remaining - used_for_refs
        prefix_cost = counter(prefix) + 2
        if left > prefix_cost + 4:
            # Conservative character budget based on remaining tokens
            max_chars = max(12, (left - prefix_cost) * 3)
            clipped = hit.chunk.text[:max_chars].rstrip() + "..."
            clipped_block = f"{prefix}{clipped}\n"
            while counter(clipped_block) > left and len(clipped) > 16:
                clipped = clipped[:-12].rstrip() + "..."
                clipped_block = f"{prefix}{clipped}\n"
            if counter(clipped_block) <= left:
                selected_blocks.append(clipped_block)
                used_for_refs += counter(clipped_block)
                citations.append(
                    {
                        "index": cite_num,
                        "doc_id": hit.chunk.doc_id,
                        "filename": hit.chunk.filename,
                        "chunk_index": hit.chunk.chunk_index,
                        "score": round(hit.score, 4),
                        "snippet": clipped,
                    }
                )
        truncated = True
        break

    full_prompt = header + "".join(selected_blocks) + footer
    return RagPrompt(
        prompt=full_prompt,
        citations=citations,
        used_tokens=counter(full_prompt),
        budget_tokens=max_context_tokens,
        truncated=truncated,
    )
