"""Pure Python SSOT for RAG chunk planning, search ranking, and UI snippet formatting (T3157.1.2).

Mirrors the synchronous browser glue in ``src/page/rag-panel.ts`` for ``ui.zip`` without
pulling in ``engine.rag_hybrid`` or causing cross-package circular imports.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Mapping, Sequence
from typing import Final, cast

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_EMBED_DIM",
    "PDF_SCAN_MIN_CHARS_PER_PAGE",
    "VALID_PDF_INGEST_MODES",
    "VALID_SEARCH_MODES",
    "cosine_dot",
    "decide_pdf_ingest_mode",
    "embed_lightweight",
    "estimate_rag_tokens",
    "extract_pdf_plain_text",
    "fnv1a_32",
    "format_citation_line_range",
    "format_rag_byte_size",
    "format_rag_doc_summary",
    "is_pdf_file",
    "plan_chunks",
    "plan_rag_doc_list_key_action",
    "rank_chunks",
    "render_rag_citation_preview_html",
    "render_rag_citations_card_html",
    "render_rag_doc_chips_html",
    "split_chunks_with_lines",
    "tokenize_hybrid",
]

PDF_SCAN_MIN_CHARS_PER_PAGE: Final[int] = 24
DEFAULT_EMBED_DIM: Final[int] = 128
DEFAULT_CHUNK_SIZE: Final[int] = 400
DEFAULT_CHUNK_OVERLAP: Final[int] = 80
VALID_SEARCH_MODES: Final[frozenset[str]] = frozenset({"vector", "hybrid", "hybrid_rerank"})
VALID_PDF_INGEST_MODES: Final[frozenset[str]] = frozenset({"auto", "rag", "vision"})

_PDF_PAGE_RE: Final[re.Pattern[str]] = re.compile(r"/Type\s*/Page\b(?!s)")
_PDF_TJ_RE: Final[re.Pattern[str]] = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj")
_PDF_TJ_ARRAY_RE: Final[re.Pattern[str]] = re.compile(r"\[([^\]]+)\]\s*TJ")
_PDF_PAREN_RE: Final[re.Pattern[str]] = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)")
_EMBED_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]")
_HYBRID_ASCII_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_HYBRID_CJK_RE: Final[re.Pattern[str]] = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
_WS_RE: Final[re.Pattern[str]] = re.compile(r"\s+")


def _escape_html(text: str) -> str:
    return html.escape(text, quote=True).replace("&#x27;", "&#39;")


def _as_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            return int(stripped)
        except ValueError:
            return default
    return default


def _as_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else default
    if isinstance(value, str):
        try:
            out = float(value.strip())
            return out if math.isfinite(out) else default
        except ValueError:
            return default
    return default


def _as_optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _as_float_list(value: object) -> list[float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return None
    out: list[float] = []
    for item in cast("Sequence[object]", value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        fval = float(item)
        out.append(fval if math.isfinite(fval) else 0.0)
    return out


def is_pdf_file(*, name: str = "", mime_type: str = "") -> bool:
    """Return True when a file is a PDF by MIME type or ``.pdf`` extension."""
    if mime_type.strip().lower() == "application/pdf":
        return True
    return name.strip().lower().endswith(".pdf")


def _unescape_pdf_literal(raw: str, *, expand_controls: bool) -> str:
    text = raw.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
    if expand_controls:
        text = text.replace("\\n", "\n").replace("\\r", " ").replace("\\t", " ")
    return text


def extract_pdf_plain_text(raw_bytes: bytes) -> dict[str, object]:
    """Lightweight zero-dependency PDF literal text extractor for scan vs text detection."""
    latin = raw_bytes.decode("latin-1")
    page_count = max(1, len(_PDF_PAGE_RE.findall(latin)))
    chunks: list[str] = []
    for match in _PDF_TJ_RE.finditer(latin):
        unescaped = _unescape_pdf_literal(match.group(1), expand_controls=True).strip()
        if unescaped:
            chunks.append(unescaped)
    for match in _PDF_TJ_ARRAY_RE.finditer(latin):
        parts = [
            seg
            for p in _PDF_PAREN_RE.finditer(match.group(1))
            if (seg := _unescape_pdf_literal(p.group(1), expand_controls=False))
        ]
        joined = "".join(parts).strip()
        if joined:
            chunks.append(joined)
    return {"text": "\n".join(chunks), "page_count": page_count}


def decide_pdf_ingest_mode(
    extracted_text: str,
    page_count: int = 1,
    *,
    preferred_mode: str = "auto",
    has_vision_model: bool = True,
    min_chars_per_page: int = PDF_SCAN_MIN_CHARS_PER_PAGE,
) -> dict[str, object]:
    """Decide whether an attached PDF routes to Vision page-image input or RAG text indexing."""
    safe_pages = max(1, int(page_count))
    threshold = max(1, int(min_chars_per_page))
    preferred = preferred_mode if preferred_mode in VALID_PDF_INGEST_MODES else "auto"
    non_ws_chars = len(_WS_RE.sub("", extracted_text))
    chars_per_page = round((non_ws_chars / safe_pages) * 100.0) / 100.0
    is_scanned = non_ws_chars == 0 or chars_per_page < threshold

    if preferred == "vision":
        msg = (
            "Routing PDF pages as Vision image input."
            if has_vision_model
            else "Vision input selected for PDF, but the active model does not support Vision. Switch to a Vision model."
        )
        return {
            "selected_mode": "vision",
            "recommended_mode": "vision",
            "is_scanned": is_scanned,
            "non_ws_chars": non_ws_chars,
            "chars_per_page": chars_per_page,
            "needs_vision_model": not has_vision_model,
            "message": msg,
        }
    if preferred == "rag":
        msg = (
            "PDF has little extractable text (likely scanned). Switch PDF mode to Vision for page-image OCR."
            if is_scanned
            else "Indexing PDF text into RAG."
        )
        return {
            "selected_mode": "rag",
            "recommended_mode": "vision" if is_scanned else "rag",
            "is_scanned": is_scanned,
            "non_ws_chars": non_ws_chars,
            "chars_per_page": chars_per_page,
            "needs_vision_model": False,
            "message": msg,
        }
    if is_scanned:
        msg = (
            "Scanned PDF detected (no extractable text) — switch to Vision page-image attachment for accurate OCR."
            if has_vision_model
            else "Scanned PDF detected (no extractable text) — select a Vision-capable model to read pages as images."
        )
        return {
            "selected_mode": "vision",
            "recommended_mode": "vision",
            "is_scanned": True,
            "non_ws_chars": non_ws_chars,
            "chars_per_page": chars_per_page,
            "needs_vision_model": not has_vision_model,
            "message": msg,
        }
    return {
        "selected_mode": "rag",
        "recommended_mode": "rag",
        "is_scanned": False,
        "non_ws_chars": non_ws_chars,
        "chars_per_page": chars_per_page,
        "needs_vision_model": False,
        "message": "Text PDF detected — indexing extracted text into RAG.",
    }


def estimate_rag_tokens(text: str) -> int:
    """Estimate approximate LLM tokens for a RAG chunk/doc (CJK ~1 tok/char, Latin ~1 tok/4 chars)."""
    trimmed = text.strip()
    if not trimmed:
        return 0
    cjk = 0
    other = 0
    for ch in trimmed:
        cp = ord(ch)
        if (
            (0x3040 <= cp <= 0x30FF)
            or (0x3400 <= cp <= 0x9FFF)
            or (0xAC00 <= cp <= 0xD7AF)
        ):
            cjk += 1
        elif not ch.isspace():
            other += 1
    return max(1, cjk + math.ceil(other / 4))


def fnv1a_32(text: str) -> int:
    """Compute unsigned 32-bit FNV-1a hash matching JS ``charCodeAt`` iteration."""
    h = 2166136261
    for ch in text:
        h ^= ord(ch) & 0xFFFF
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def embed_lightweight(text: str, dim: int = DEFAULT_EMBED_DIM) -> list[float]:
    """Build a deterministic L2-normalized hashed feature embedding for local UI search."""
    size = max(1, int(dim))
    vec = [0.0] * size
    lower = text.lower().strip()
    if not lower:
        return vec
    for word in _EMBED_WORD_RE.findall(lower):
        h = fnv1a_32(f"w:{word}")
        vec[h % size] += 2.0 if (h & 1) == 0 else -2.0
    compact = _WS_RE.sub(" ", lower)
    for i in range(max(0, len(compact) - 1)):
        gram = compact[i : i + 2]
        if gram.strip():
            h = fnv1a_32(f"g2:{gram}")
            vec[h % size] += 1.0 if (h & 1) == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-12:
        vec = [v / norm for v in vec]
    return vec


def cosine_dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product over the overlapping prefix of two vectors."""
    return sum(x * y for x, y in zip(a, b, strict=False))


def _count_lines_before(text: str, offset: int) -> int:
    return 1 + text.count("\n", 0, min(max(0, offset), len(text)))


def split_chunks_with_lines(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, object]]:
    """Split text into overlapping character chunks with 1-based inclusive line spans."""
    if not text.strip():
        return []
    size = max(32, int(chunk_size))
    step_overlap = max(0, min(int(overlap), size - 1))
    out: list[dict[str, object]] = []
    start = 0
    total_len = len(text)
    while start < total_len:
        end = min(total_len, start + size)
        raw = text[start:end]
        piece = raw.strip()
        if piece:
            lead_trim = len(raw) - len(raw.lstrip())
            trail_trim = len(raw) - len(raw.rstrip())
            piece_start = start + lead_trim
            piece_end = max(piece_start, end - trail_trim - 1)
            out.append(
                {
                    "text": piece,
                    "start_line": _count_lines_before(text, piece_start),
                    "end_line": _count_lines_before(text, piece_end),
                }
            )
        if end >= total_len:
            break
        start = max(start + 1, end - step_overlap)
    return out


def plan_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Return chunk text slices without line metadata."""
    return [str(span["text"]) for span in split_chunks_with_lines(text, chunk_size, overlap)]


def tokenize_hybrid(text: str) -> list[str]:
    """Tokenize ASCII identifiers and CJK bigrams/unigrams for local BM25 + RRF ranking."""
    lower = text.lower()
    out: list[str] = []
    for m in _HYBRID_ASCII_RE.finditer(lower):
        tok = m.group(0).strip("._-")
        if tok:
            out.append(tok)
    for m in _HYBRID_CJK_RE.finditer(lower):
        run = m.group(0)
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
            out.extend(run)
    return out


def _bm25_scores(query_tokens: list[str], doc_tokens: list[list[str]]) -> list[float]:
    n_docs = len(doc_tokens)
    if n_docs == 0:
        return []
    df: dict[str, int] = {}
    total_len = 0
    for toks in doc_tokens:
        total_len += len(toks)
        for tok in set(toks):
            df[tok] = df.get(tok, 0) + 1
    avg_dl = max(total_len / max(1, n_docs), 1.0)
    scores: list[float] = []
    for toks in doc_tokens:
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        score = 0.0
        for qt in query_tokens:
            freq = tf.get(qt, 0)
            if freq <= 0:
                continue
            doc_freq = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + 1.5 * (1.0 - 0.75 + 0.75 * (len(toks) / avg_dl))
            score += (idf * freq * 2.5) / max(denom, 1e-9)
        scores.append(score)
    return scores


def _hybrid_rrf_order(
    query: str,
    chunks: Sequence[Mapping[str, object]],
    vec_ranked: list[tuple[int, float]],
    *,
    rerank: bool,
    top_k: int,
) -> list[tuple[int, float]]:
    q_toks = list(dict.fromkeys(tokenize_hybrid(query)))
    doc_toks = [tokenize_hybrid(str(c.get("text", ""))) for c in chunks]
    bm25_list = _bm25_scores(q_toks, doc_toks)
    bm25_ranked = sorted(enumerate(bm25_list), key=lambda item: item[1], reverse=True)
    rrf: dict[int, float] = {}
    k = 60.0
    for rank, (idx, score) in enumerate(bm25_ranked):
        if score > 0.0:
            rrf[idx] = rrf.get(idx, 0.0) + 0.5 / (k + rank + 1)
    for rank, (idx, _score) in enumerate(vec_ranked):
        rrf[idx] = rrf.get(idx, 0.0) + 0.5 / (k + rank + 1)
    ordered = sorted(((idx, rrf.get(idx, 0.0)) for idx in range(len(chunks))), key=lambda item: item[1], reverse=True)
    if not rerank:
        return ordered
    q_lower = query.strip().lower()
    pool = ordered[: max(top_k * 3, 10)]
    reranked: list[tuple[int, float]] = []
    for idx, _score in pool:
        c_lower = str(chunks[idx].get("text", "")).lower()
        c_set = set(doc_toks[idx])
        cov = (sum(1 for t in q_toks if t in c_set) / len(q_toks)) if q_toks else 0.0
        phrase = 2.0 if q_lower and q_lower in c_lower else 0.0
        logit = -2.5 + 4.0 * cov + phrase
        prob = 1.0 / (1.0 + math.exp(-logit))
        reranked.append((idx, prob))
    reranked.sort(key=lambda item: item[1], reverse=True)
    return reranked


def rank_chunks(
    query: str,
    chunks: Sequence[Mapping[str, object]],
    *,
    top_k: int = 3,
    mode: str = "hybrid",
) -> list[dict[str, object]]:
    """Rank chunks using ``vector``, ``hybrid`` (BM25+RRF), or ``hybrid_rerank``."""
    if not chunks or not query.strip() or top_k <= 0:
        return []
    active_mode = mode if mode in VALID_SEARCH_MODES else "hybrid"
    q_vec = embed_lightweight(query)
    vec_ranked: list[tuple[int, float]] = []
    for idx, chunk in enumerate(chunks):
        raw_vec = _as_float_list(chunk.get("vector"))
        c_vec = raw_vec if raw_vec is not None else embed_lightweight(str(chunk.get("text", "")))
        vec_ranked.append((idx, cosine_dot(q_vec, c_vec)))
    vec_ranked.sort(key=lambda item: item[1], reverse=True)

    if active_mode == "vector":
        ordered = vec_ranked
    else:
        ordered = _hybrid_rrf_order(
            query,
            chunks,
            vec_ranked,
            rerank=(active_mode == "hybrid_rerank"),
            top_k=top_k,
        )

    citations: list[dict[str, object]] = []
    for rank, (idx, score) in enumerate(ordered[:top_k], start=1):
        chunk = chunks[idx]
        citations.append(
            {
                "index": rank,
                "doc_id": str(chunk.get("doc_id", chunk.get("docId", ""))),
                "filename": str(chunk.get("filename", "")),
                "chunk_index": _as_int(chunk.get("chunk_index", chunk.get("chunkIndex", 0))),
                "score": round(score * 10000.0) / 10000.0,
                "snippet": str(chunk.get("text", "")),
                "start_line": _as_optional_int(chunk.get("start_line", chunk.get("startLine"))),
                "end_line": _as_optional_int(chunk.get("end_line", chunk.get("endLine"))),
            }
        )
    return citations


def format_citation_line_range(start_line: int | None, end_line: int | None) -> str:
    """Format a 1-based line range label (e.g. ``L1–L5`` or ``L3``)."""
    if start_line is None or start_line <= 0:
        return ""
    if end_line is None or end_line <= start_line:
        return f"L{start_line}"
    return f"L{start_line}–L{end_line}"


def format_rag_byte_size(num_bytes: int | float) -> str:
    """Format byte sizes for attached RAG documents (B, KB, MB)."""
    if isinstance(num_bytes, bool):
        return "0 B"
    val = float(num_bytes)
    if not math.isfinite(val) or val <= 0.0:
        return "0 B"
    if val < 1024.0:
        return f"{round(val)} B"
    if val < 1024.0 * 1024.0:
        kb = math.floor((val / 1024.0) * 10.0 + 0.5) / 10.0
        return f"{kb:.1f} KB"
    mb = math.floor((val / (1024.0 * 1024.0)) * 10.0 + 0.5) / 10.0
    return f"{mb:.1f} MB"


def format_rag_doc_summary(docs: Sequence[Mapping[str, object]]) -> str:
    """Format aggregate attached document summary (docs, chunks, bytes, tokens)."""
    if not docs:
        return ""
    total_chunks = sum(_as_int(d.get("chunk_count", d.get("chunkCount", 0))) for d in docs)
    total_tokens = sum(_as_int(d.get("estimated_tokens", d.get("estimatedTokens", 0))) for d in docs)
    total_bytes = sum(_as_int(d.get("byte_size", d.get("byteSize", 0))) for d in docs)
    doc_word = "doc" if len(docs) == 1 else "docs"
    chunk_word = "chunk" if total_chunks == 1 else "chunks"
    parts = [f"{len(docs)} {doc_word}", f"{total_chunks} {chunk_word}"]
    if total_bytes > 0:
        parts.append(format_rag_byte_size(total_bytes))
    if total_tokens > 0:
        parts.append(f"~{total_tokens} tok")
    return " · ".join(parts)


def plan_rag_doc_list_key_action(
    key: str,
    current_index: int,
    item_count: int,
    is_remove_button: bool,
) -> dict[str, object]:
    """Compute keyboard navigation or removal action for attached RAG document controls."""
    if item_count <= 0 or current_index < 0 or current_index >= item_count:
        return {"handled": False, "action": "none"}
    if key in {"ArrowRight", "ArrowDown"}:
        return {"handled": True, "action": "focus", "target_index": (current_index + 1) % item_count}
    if key in {"ArrowLeft", "ArrowUp"}:
        return {"handled": True, "action": "focus", "target_index": (current_index - 1 + item_count) % item_count}
    if key == "Home":
        return {"handled": True, "action": "focus", "target_index": 0}
    if key == "End":
        return {"handled": True, "action": "focus", "target_index": item_count - 1}
    if key in {"Delete", "Backspace"} and is_remove_button:
        return {"handled": True, "action": "remove", "target_index": current_index}
    return {"handled": False, "action": "none"}


def render_rag_doc_chips_html(docs: Sequence[Mapping[str, object]]) -> str:
    """Render XSS-safe attached document chip HTML with ARIA listitem semantics and clear-all button."""
    if not docs:
        return ""
    chips: list[str] = []
    for doc in docs:
        tok = _as_int(doc.get("estimated_tokens", doc.get("estimatedTokens", 0)))
        byte_count = _as_int(doc.get("byte_size", doc.get("byteSize", 0)))
        chunk_count = _as_int(doc.get("chunk_count", doc.get("chunkCount", 0)))
        size_label = f" · {format_rag_byte_size(byte_count)}" if byte_count > 0 else ""
        token_label = f" · ~{tok} tok" if tok > 0 else ""
        safe_name = _escape_html(str(doc.get("filename", "")))
        safe_id = _escape_html(str(doc.get("doc_id", doc.get("docId", ""))))
        chips.append(
            f'<span class="rag-chip" role="listitem" data-doc-id="{safe_id}">'
            f'<span class="rag-chip-name" title="{safe_name}">{safe_name}</span>'
            f'<span class="rag-chip-count">{chunk_count} chunks{size_label}{token_label}</span>'
            f'<button type="button" class="rag-chip-remove" data-rag-remove="{safe_id}" '
            f'aria-label="Remove {safe_name}" aria-keyshortcuts="Delete Backspace" '
            f'title="Remove {safe_name} (Delete)">×</button></span>'
        )
    summary = _escape_html(format_rag_doc_summary(docs))
    return (
        "".join(chips)
        + '<span class="rag-doc-summary" role="status" aria-live="polite" '
        + f'aria-label="Attached documents summary">{summary}</span>'
        + '<button type="button" class="rag-clear-all" data-rag-clear-all="1" '
        + f'aria-label="Clear all attached documents" title="Clear all {len(docs)} attached documents">'
        + "Clear all</button>"
    )


def render_rag_citation_preview_html(cite: Mapping[str, object]) -> str:
    """Render XSS-safe interactive source chunk preview HTML."""
    index = _as_int(cite.get("index", 1))
    chunk_index = _as_int(cite.get("chunk_index", cite.get("chunkIndex", 0)))
    score = _as_float(cite.get("score", 0.0))
    filename = _escape_html(str(cite.get("filename", "")))
    snippet = _escape_html(str(cite.get("snippet", "")))
    line_range = format_citation_line_range(
        _as_optional_int(cite.get("start_line", cite.get("startLine"))),
        _as_optional_int(cite.get("end_line", cite.get("endLine"))),
    )
    line_meta = f'<span class="rag-line-badge">{_escape_html(line_range)}</span>' if line_range else ""
    return "\n".join(
        [
            '<div class="rag-preview-head">',
            f'  <div class="rag-preview-title"><strong>[{index}] {filename}</strong>{line_meta}'
            f'<span class="rag-score">chunk #{chunk_index + 1} · score {score:.2f}</span></div>',
            '  <button type="button" class="rag-preview-close" data-rag-preview-close="1" aria-label="Close citation preview">×</button>',
            "</div>",
            f'<pre class="rag-preview-body">{snippet}</pre>',
        ]
    )


def render_rag_citations_card_html(citations: Sequence[Mapping[str, object]]) -> str:
    """Render XSS-safe collapsible citation card HTML."""
    if not citations:
        return ""
    items: list[str] = []
    for idx, cite in enumerate(citations):
        c_index = _as_int(cite.get("index", idx + 1))
        score = _as_float(cite.get("score", 0.0))
        filename = _escape_html(str(cite.get("filename", "")))
        snippet = _escape_html(str(cite.get("snippet", "")))
        line_range = format_citation_line_range(
            _as_optional_int(cite.get("start_line", cite.get("startLine"))),
            _as_optional_int(cite.get("end_line", cite.get("endLine"))),
        )
        line_badge = f'<span class="rag-line-badge">{_escape_html(line_range)}</span>' if line_range else ""
        items.append(
            '<li class="rag-citation-item">'
            f'<button type="button" class="rag-citation-toggle" data-rag-cite-idx="{idx}" aria-expanded="false">'
            f'<span class="rag-citation-head"><strong>[{c_index}] {filename}</strong>'
            f'<span class="rag-citation-meta">{line_badge}<span class="rag-score">score {score:.2f}</span></span></span>'
            "</button>"
            f'<pre class="rag-snippet">{snippet}</pre>'
            "</li>"
        )
    return "\n".join(
        [
            '<details class="rag-citations-card">',
            f"  <summary>Referenced local chunks ({len(citations)})</summary>",
            f'  <ol class="rag-citations-list">{"".join(items)}</ol>',
            '  <div class="rag-citation-preview" role="region" aria-label="Citation source preview" aria-live="polite" hidden></div>',
            "</details>",
        ]
    )
