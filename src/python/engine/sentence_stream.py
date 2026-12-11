"""Streaming Japanese/English sentence splitter for Web Speech API readout (T934.1)."""

from __future__ import annotations

import re

ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "e.g.",
        "i.e.",
        "etc.",
        "fig.",
        "no.",
        "vol.",
        "inc.",
        "ltd.",
        "u.s.",
        "u.k.",
        "u.s.a.",
        "ph.d.",
        "a.m.",
        "p.m.",
        "approx.",
        "dept.",
        "est.",
        "al.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "jun.",
        "jul.",
        "aug.",
        "sep.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
    }
)

_FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_URL_RE = re.compile(r"https?://\S+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

_OPEN_TO_CLOSE = {"(": ")", "（": "）", "「": "」", "『": "』", "[": "]"}
_CLOSE_CHARS = frozenset(_OPEN_TO_CLOSE.values())
_JP_END = frozenset({"。", "！", "？"})
_EN_END = frozenset({".", "!", "?"})


def strip_for_speech(text: str) -> str:
    """Remove fenced code blocks, URLs, and Markdown formatting for natural TTS readout."""
    cleaned = _FENCE_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _EMPHASIS_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _is_decimal_dot(buf: str, idx: int) -> bool:
    if buf[idx] != ".":
        return False
    prev_digit = idx > 0 and buf[idx - 1].isdigit()
    next_digit = idx + 1 < len(buf) and buf[idx + 1].isdigit()
    return prev_digit and next_digit


def _is_ellipsis(buf: str, idx: int) -> bool:
    if buf[idx] != ".":
        return False
    prev_dot = idx > 0 and buf[idx - 1] == "."
    next_dot = idx + 1 < len(buf) and buf[idx + 1] == "."
    return prev_dot or next_dot


def _is_initialism(buf: str, idx: int) -> bool:
    """Detect dotted single-letter initialisms like U.S., U.K., A.I., U.S.A. (T1351)."""
    if buf[idx] != ".":
        return False
    start = idx
    while start > 0 and (buf[start - 1].isalpha() or buf[start - 1] == "."):
        start -= 1
    token = buf[start : idx + 1]
    parts = token.split(".")
    # e.g. "U.S." -> ["U", "S", ""] (at least two 1-letter segments)
    if len(parts) >= 3 and parts[-1] == "" and all(len(p) == 1 and p.isalpha() for p in parts[:-1]):
        return True
    return False


def _is_numbered_list_marker(buf: str, idx: int) -> bool:
    """Prevent splitting numbered list prefixes like '1. First item' (T1351)."""
    if buf[idx] != ".":
        return False
    line_start = buf.rfind("\n", 0, idx) + 1
    prefix = buf[line_start:idx].lstrip(" \t")
    return bool(prefix) and prefix.isdigit()


def _is_inside_url(buf: str, idx: int) -> bool:
    """Prevent splitting on periods inside http:// or https:// URLs (T1351)."""
    if buf[idx] != ".":
        return False
    # Find start of current whitespace-delimited token
    start = idx
    while start > 0 and not buf[start - 1].isspace():
        start -= 1
    token_prefix = buf[start : idx + 1].lower()
    if not token_prefix.startswith(("http://", "https://", "www.")):
        return False
    # If followed by a non-space character, it's strictly inside the URL
    return idx + 1 < len(buf) and not buf[idx + 1].isspace()


def _is_abbreviation(buf: str, idx: int) -> bool:
    if buf[idx] != ".":
        return False
    start = idx
    while start > 0 and (buf[start - 1].isalpha() or buf[start - 1] == "."):
        start -= 1
    token = buf[start : idx + 1].lower()
    return token in ABBREVIATIONS or _is_initialism(buf, idx)


class SentenceStreamSplitter:
    """Incrementally buffers streamed tokens and emits speech-ready sentences."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_code_fence = False

    def push(self, chunk: str) -> list[str]:
        """Append a streamed text chunk and return any completed speech-ready sentences."""
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(final=False)

    def flush(self) -> list[str]:
        """Flush any remaining buffered text at end of generation."""
        return self._drain(final=True)

    def reset(self) -> None:
        self._buf = ""
        self._in_code_fence = False

    def _drain(self, *, final: bool) -> list[str]:
        emitted: list[str] = []
        while self._buf:
            # Handle fenced code blocks across chunk boundaries
            fence_idx = self._buf.find("```")
            if self._in_code_fence:
                if fence_idx == -1:
                    if final:
                        self._buf = ""
                        self._in_code_fence = False
                    break
                self._buf = self._buf[fence_idx + 3 :]
                self._in_code_fence = False
                continue

            if fence_idx == 0:
                self._buf = self._buf[3:]
                self._in_code_fence = True
                continue

            scan_limit = fence_idx if fence_idx != -1 else len(self._buf)
            split_at = self._find_boundary(self._buf[:scan_limit], final=final or fence_idx != -1)
            if split_at is None:
                if fence_idx != -1:
                    # Emit text before opening code fence
                    before = strip_for_speech(self._buf[:fence_idx])
                    if before:
                        emitted.append(before)
                    self._buf = self._buf[fence_idx + 3 :]
                    self._in_code_fence = True
                    continue
                if final:
                    tail = strip_for_speech(self._buf)
                    if tail:
                        emitted.append(tail)
                    self._buf = ""
                break

            raw_sentence = self._buf[:split_at]
            self._buf = self._buf[split_at:].lstrip(" \t\r\n")
            cleaned = strip_for_speech(raw_sentence)
            if cleaned:
                emitted.append(cleaned)
        return emitted

    @staticmethod
    def find_boundary(segment: str, *, final: bool) -> int | None:
        return SentenceStreamSplitter._find_boundary(segment, final=final)

    @staticmethod
    def _find_boundary(segment: str, *, final: bool) -> int | None:
        stack: list[str] = []
        in_double_quote = False
        n = len(segment)
        for i, ch in enumerate(segment):
            if ch == '"':
                in_double_quote = not in_double_quote
                continue
            if ch in _OPEN_TO_CLOSE:
                stack.append(_OPEN_TO_CLOSE[ch])
                continue
            if ch in _CLOSE_CHARS and stack and stack[-1] == ch:
                stack.pop()
                continue
            if stack or in_double_quote:
                continue

            if ch == "\n":
                # Split on newline when there is non-empty text before it
                if segment[:i].strip():
                    return i + 1
                continue

            if ch in _JP_END:
                return i + 1

            if ch in _EN_END:
                if (
                    _is_decimal_dot(segment, i)
                    or _is_ellipsis(segment, i)
                    or _is_abbreviation(segment, i)
                    or _is_numbered_list_marker(segment, i)
                    or _is_inside_url(segment, i)
                ):
                    continue
                # Need whitespace/newline after English terminator unless finalizing
                if i + 1 < n:
                    nxt = segment[i + 1]
                    if nxt.isspace():
                        return i + 1
                    continue
                if final:
                    return i + 1
        return None


def split_sentences_preserve(text: str) -> list[str]:
    """Split English/Japanese text into sentences while preserving every character,
    newline, bullet marker, URL, and punctuation symbol verbatim (T1351).

    Guarantees ``"".join(split_sentences_preserve(text)) == text``, matching
    ``engine.translating.Translation``'s ``sentences`` callback contract.
    """
    if not text:
        return []
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        segment = text[pos:]
        split_at = SentenceStreamSplitter.find_boundary(segment, final=True)
        if split_at is None or split_at <= 0:
            out.append(segment)
            break
        end = pos + split_at
        # Attach trailing horizontal spaces (or a single newline run) to the preceding chunk
        # so joining chunks reproduces the exact original whitespace and paragraph breaks.
        if text[end - 1] == "\n":
            while end < n and text[end] == "\n":
                end += 1
        else:
            while end < n and text[end] in (" ", "\t"):
                end += 1
            if end < n and text[end] == "\n":
                while end < n and text[end] == "\n":
                    end += 1
        out.append(text[pos:end])
        pos = end
    return out
