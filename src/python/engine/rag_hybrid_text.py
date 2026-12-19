"""Text normalization, Japanese/English hybrid tokenization, and code symbol extraction for Hybrid RAG."""
from __future__ import annotations

import re
import unicodedata

from engine.rag import DocumentChunk

_EN_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*")
_CAMEL_SOURCE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")
_JP_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff々〆ヵヶ]+|[\u30a0-\u30ffー]+|[\u3040-\u309f]+")
_PROPER_TERM_RE = re.compile(
    r"(?:[A-Z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+|[A-Z]{2,}[0-9]*|[a-zA-Z]+-\d+[a-zA-Z0-9.]*|[\u30a0-\u30ffー]{3,}|[\u4e00-\u9fff]{3,})"
)
_JP_PARTICLES = frozenset({"の", "は", "が", "を", "に", "で", "と", "も", "へ", "や", "か", "ね", "よ"})

# T2828: Symbolic index patterns for Python, JS/TS, and Rust definitions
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

__all__ = [
    "_CAMEL_SOURCE_RE",
    "_CAMEL_SPLIT_RE",
    "_EN_STOPWORDS",
    "_EN_TOKEN_RE",
    "_JP_PARTICLES",
    "_JP_SEGMENT_RE",
    "_PROPER_TERM_RE",
    "_SYMBOL_DEF_PATTERNS",
    "_chunk_key",
    "extract_code_symbols",
    "extract_proper_terms",
    "extract_query_symbol_candidates",
    "normalize_rag_text",
    "split_identifier_parts",
    "tokenize_hybrid",
]
