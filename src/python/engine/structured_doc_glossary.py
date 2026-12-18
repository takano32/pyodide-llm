"""engine/structured_doc_glossary.py (T1196): glossary parsing, prompt formatting, and term replacement."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence

from engine.structured_doc_types import GLOSSARY_HEADERS as _GLOSSARY_HEADERS
from engine.structured_doc_types import make_token as _make_token

# ---------------------------------------------------------------------------
# Glossary parsing, pre-replacement, and prompt injection (T955.1.4)
# ---------------------------------------------------------------------------


def parse_glossary(text: str, delimiter: str | None = None) -> list[tuple[str, str]]:
    """Parse glossary entries from CSV, TSV, or 'term = translation' text."""
    raw = text.lstrip("\ufeff")
    if not raw.strip():
        return []

    lines = [
        line
        for line in raw.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return []

    pairs: list[tuple[str, str]] = []

    if delimiter is None:
        # Detect TSV / CSV vs arrow/equals format
        sample = lines[0]
        if "\t" in sample:
            delimiter = "\t"
        elif "," in sample and "=" not in sample and "→" not in sample:
            delimiter = ","

    if delimiter in (",", "\t"):
        reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
        for idx, row in enumerate(reader):
            if len(row) < 2:
                continue
            src = row[0].strip()
            tgt = row[1].strip()
            if not src or not tgt:
                continue
            if idx == 0 and (src.lower(), tgt.lower()) in _GLOSSARY_HEADERS:
                continue
            pairs.append((src, tgt))
        return pairs

    # Fallback: tanakh / PLaMo glossary separators ('\t', '=>', '→', '=')
    separators = ("\t", "=>", "→", "=")
    for line in lines:
        best_pos = -1
        best_width = 0
        for sep in separators:
            pos = line.find(sep)
            if pos >= 0 and (best_pos < 0 or pos < best_pos):
                best_pos = pos
                best_width = len(sep)
        if best_pos < 0:
            continue
        src = line[:best_pos].strip()
        tgt = line[best_pos + best_width :].strip()
        if src and tgt:
            pairs.append((src, tgt))
    return pairs


def format_glossary_prompt(pairs: Sequence[tuple[str, str]]) -> str:
    """Format glossary pairs as a concise instruction block for prompt injection."""
    if not pairs:
        return ""
    lines = ["Use the following glossary translations consistently:"]
    for src, tgt in pairs:
        lines.append(f"- {src} => {tgt}")
    return "\n".join(lines)


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def pre_replace_glossary(
    text: str,
    pairs: Sequence[tuple[str, str]],
    *,
    case_sensitive: bool = False,
    start_index: int = 0,
) -> tuple[str, dict[str, str], int]:
    """Replace source glossary terms with sentinel tokens mapped to target terms.

    Matches longest terms first and respects ASCII word boundaries so short terms
    (e.g. 'AI') do not corrupt longer words (e.g. 'WAIT').
    Returns (masked_text, token_to_target, replacement_count).
    """
    if not pairs or not text:
        return text, {}, 0

    ordered = sorted(
        [(src, tgt) for src, tgt in pairs if src and tgt],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    mapping: dict[str, str] = {}
    counter = start_index
    total_hits = 0
    result = text

    for src, tgt in ordered:
        flags = 0 if case_sensitive else re.IGNORECASE
        escaped = re.escape(src)
        left_bound = r"(?<![A-Za-z0-9_])" if _is_ascii_word_char(src[0]) else ""
        right_bound = r"(?![A-Za-z0-9_])" if _is_ascii_word_char(src[-1]) else ""
        # Avoid matching inside existing ⟪...⟫ sentinel tokens
        pat = re.compile(f"{left_bound}{escaped}{right_bound}", flags)

        # Split around existing sentinel tokens so we never replace inside them
        parts = re.split(r"(⟪[^⟫]+⟫)", result)
        rebuilt: list[str] = []
        for part in parts:
            if part.startswith("⟪") and part.endswith("⟫"):
                rebuilt.append(part)
                continue

            def _repl(_m: re.Match[str], target_term: str = tgt) -> str:
                nonlocal counter, total_hits
                token = _make_token("GL", counter)
                counter += 1
                total_hits += 1
                mapping[token] = target_term
                return token

            rebuilt.append(pat.sub(_repl, part))
        result = "".join(rebuilt)

    return result, mapping, total_hits


def apply_glossary_post(
    text: str,
    pairs: Sequence[tuple[str, str]],
    *,
    case_sensitive: bool = False,
) -> tuple[str, int]:
    """Replace any remaining raw source glossary terms directly with target terms."""
    if not pairs or not text:
        return text, 0
    ordered = sorted(
        [(src, tgt) for src, tgt in pairs if src and tgt],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    result = text
    hits = 0
    for src, tgt in ordered:
        flags = 0 if case_sensitive else re.IGNORECASE
        escaped = re.escape(src)
        left_bound = r"(?<![A-Za-z0-9_])" if _is_ascii_word_char(src[0]) else ""
        right_bound = r"(?![A-Za-z0-9_])" if _is_ascii_word_char(src[-1]) else ""
        pat = re.compile(f"{left_bound}{escaped}{right_bound}", flags)
        result, n = pat.subn(lambda _m, target_term=tgt: target_term, result)
        hits += n
    return result, hits

