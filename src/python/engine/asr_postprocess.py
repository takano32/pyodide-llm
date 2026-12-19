"""ASR transcript types, timestamp decoding, SRT/VTT formatting, hallucination guards, and post-processing."""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from engine.structured_doc import TranslationResult, translate_structured

DEFAULT_COMPRESSION_RATIO_THRESHOLD: float = 2.4


@dataclass(frozen=True)
class AsrSegment:
    """Single timestamped transcription cue."""

    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class AsrTranscript:
    """Completed offline ASR output with plain text, cues, and `.srt`/`.vtt` renderings."""

    text: str
    segments: tuple[AsrSegment, ...]
    token_ids: tuple[int, ...]
    srt: str
    vtt: str


def text_compression_ratio(text: str) -> float:
    """Compute Whisper-style zlib compression ratio to spot runaway repetitive hallucinations."""
    raw = text.encode("utf-8")
    if not raw:
        return 1.0
    compressed = zlib.compress(raw)
    return len(raw) / float(max(1, len(compressed)))


def suppress_hallucinated_text(
    text: str,
    *,
    max_phrase_repeats: int = 3,
    compression_ratio_threshold: float = DEFAULT_COMPRESSION_RATIO_THRESHOLD,
) -> str:
    """Trim or reject repetitive Whisper hallucination text (T1237)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""

    # Collapse repeated word/phrase n-grams (1..6 words) occurring >= max_phrase_repeats times in a row.
    words = cleaned.split(" ")
    i = 0
    out_words: list[str] = []
    while i < len(words):
        collapsed = False
        for k in range(1, min(7, (len(words) - i) // max_phrase_repeats + 1)):
            phrase = words[i : i + k]
            reps = 1
            while i + (reps + 1) * k <= len(words) and words[i + reps * k : i + (reps + 1) * k] == phrase:
                reps += 1
            if reps >= max_phrase_repeats:
                out_words.extend(phrase)
                i += reps * k
                collapsed = True
                break
        if not collapsed:
            out_words.append(words[i])
            i += 1
    cleaned = " ".join(out_words).strip()

    # If the original text was long and overwhelmingly repetitive (high zlib ratio), drop it as hallucination.
    if len(text.encode("utf-8")) >= 40 and text_compression_ratio(text) > compression_ratio_threshold:
        if len(cleaned) * 2 <= len(text.strip()):
            return ""
    return cleaned


def deduplicate_overlap_segments(segments: Sequence[AsrSegment]) -> list[AsrSegment]:
    """Enforce strictly monotonic timestamps and drop duplicate text at chunk overlap boundaries."""
    out: list[AsrSegment] = []
    last_end = 0.0
    for seg in segments:
        cleaned = suppress_hallucinated_text(seg.text)
        if not cleaned:
            continue
        if out and out[-1].text.strip().lower() == cleaned.lower() and seg.start_sec <= out[-1].end_sec + 1.5:
            # Overlap duplicate cue: extend end_sec slightly if needed and skip duplicate text.
            merged_end = max(out[-1].end_sec, seg.end_sec)
            out[-1] = AsrSegment(start_sec=out[-1].start_sec, end_sec=round(merged_end, 3), text=out[-1].text)
            last_end = out[-1].end_sec
            continue
        start = max(last_end, round(seg.start_sec, 3))
        end = max(start + 0.02, round(seg.end_sec, 3))
        out.append(AsrSegment(start_sec=start, end_sec=end, text=cleaned))
        last_end = end
    return out


# ------------------------------------------------------------------ Timestamp decoding & SRT/VTT (T958.1.3)


def decode_timestamp_segments(
    token_ids: Sequence[int],
    token_to_text: Callable[[int], str],
    *,
    timestamp_begin_id: int = 50364,
    timestamp_resolution_sec: float = 0.02,
    eos_token_id: int | None = None,
    fallback_duration_sec: float = 2.0,
) -> list[AsrSegment]:
    """Decode Whisper-style timestamped token sequences into strictly monotonic `AsrSegment` cues."""
    segments: list[AsrSegment] = []
    cur_start: float | None = None
    buf_parts: list[str] = []
    last_end = 0.0

    for tok in token_ids:
        tid = int(tok)
        if eos_token_id is not None and tid == eos_token_id:
            break
        if tid >= timestamp_begin_id:
            ts = max(last_end, round((tid - timestamp_begin_id) * timestamp_resolution_sec, 3))
            if cur_start is None:
                cur_start = ts
            else:
                text = "".join(buf_parts).strip()
                end_ts = max(ts, cur_start + timestamp_resolution_sec)
                if text:
                    segments.append(AsrSegment(start_sec=cur_start, end_sec=end_ts, text=text))
                    last_end = end_ts
                buf_parts.clear()
                cur_start = None
        else:
            piece = token_to_text(tid)
            if piece:
                buf_parts.append(piece)

    trailing = "".join(buf_parts).strip()
    if trailing:
        start_ts = cur_start if cur_start is not None else last_end
        end_ts = max(start_ts + timestamp_resolution_sec, round(max(fallback_duration_sec, start_ts + 0.5), 3))
        segments.append(AsrSegment(start_sec=start_ts, end_sec=end_ts, text=trailing))

    return segments


def _format_ts(seconds: float, *, sep: str) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def format_srt(segments: Sequence[AsrSegment]) -> str:
    """Render timestamped segments as standard SubRip (`.srt`)."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(
            f"{idx}\n{_format_ts(seg.start_sec, sep=',')} --> {_format_ts(seg.end_sec, sep=',')}\n{seg.text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(segments: Sequence[AsrSegment]) -> str:
    """Render timestamped segments as standard WebVTT (`.vtt`)."""
    blocks: list[str] = [
        "WEBVTT",
        *(f"{_format_ts(seg.start_sec, sep='.')} --> {_format_ts(seg.end_sec, sep='.')}\n{seg.text}" for seg in segments),
    ]
    return "\n\n".join(blocks) + "\n"


_SRT_CUE_RE = re.compile(
    r"(\d+)\r?\n(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})\r?\n(.+?)(?=\r?\n\r?\n|\Z)",
    re.DOTALL,
)
_VTT_CUE_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\r?\n(.+?)(?=\r?\n\r?\n|\Z)",
    re.DOTALL,
)


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def validate_subtitles(content: str, fmt: str) -> tuple[bool, list[str]]:
    """Validate `.srt` or `.vtt` syntax and monotonic cue timestamps (T958.3.2)."""
    errors: list[str] = []
    kind = fmt.strip().lower().lstrip(".")
    if kind == "vtt":
        if not content.lstrip().startswith("WEBVTT"):
            errors.append("WebVTT file must start with 'WEBVTT' header.")
        matches = list(_VTT_CUE_RE.finditer(content))
        prev_end = -1.0
        for idx, m in enumerate(matches, start=1):
            start = _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
            end = _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
            if end < start:
                errors.append(f"VTT cue {idx}: end {end:.3f}s < start {start:.3f}s")
            if start < prev_end - 1e-6:
                errors.append(f"VTT cue {idx}: non-monotonic start {start:.3f}s < prev end {prev_end:.3f}s")
            prev_end = end
        if not matches:
            errors.append("VTT contains no valid cues.")
        return len(errors) == 0, errors

    if kind == "srt":
        matches = list(_SRT_CUE_RE.finditer(content))
        prev_end = -1.0
        for expected_idx, m in enumerate(matches, start=1):
            cue_num = int(m.group(1))
            if cue_num != expected_idx:
                errors.append(f"SRT cue number {cue_num} != expected {expected_idx}")
            start = _to_seconds(m.group(2), m.group(3), m.group(4), m.group(5))
            end = _to_seconds(m.group(6), m.group(7), m.group(8), m.group(9))
            if end < start:
                errors.append(f"SRT cue {cue_num}: end {end:.3f}s < start {start:.3f}s")
            if start < prev_end - 1e-6:
                errors.append(f"SRT cue {cue_num}: non-monotonic start {start:.3f}s < prev end {prev_end:.3f}s")
            prev_end = end
        if not matches:
            errors.append("SRT contains no valid cues.")
        return len(errors) == 0, errors

    return False, [f"Unsupported subtitle format: {fmt!r}"]


def handoff_to_structured_translation(
    transcript: AsrTranscript | Sequence[AsrSegment],
    translate_fn: Callable[[str], str],
    *,
    fmt: str = "srt",
    glossary: str | Sequence[tuple[str, str]] | None = None,
) -> TranslationResult:
    """Hand off generated `.srt` or `.vtt` subtitles directly to T955 structured document translation (T958.2.3)."""
    kind = fmt.strip().lower().lstrip(".")
    if kind not in ("srt", "vtt"):
        raise ValueError(f"Subtitle handoff format must be 'srt' or 'vtt', got {fmt!r}")
    if isinstance(transcript, AsrTranscript):
        raw = transcript.srt if kind == "srt" else transcript.vtt
    else:
        raw = format_srt(transcript) if kind == "srt" else format_vtt(transcript)
    return translate_structured(
        raw,
        translate_fn,
        fmt=kind,
        filename=f"transcript.{kind}",
        glossary=glossary if glossary is not None else (),
    )


# ------------------------------------------------------------------ Optional ASR post-processing (T2883)

_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_TERMINAL_PUNCT_RE = re.compile(r"[。！？.!?…」』)）\"]$")
_JP_FILLER_RE = re.compile(
    r"(?:^|(?<=[\s、。，,！？!?]))"
    r"(?:えーっと|えーと|えっと|えー|あのー|あのう|あの|そのー|そのう|えと|うーん|んー|まぁ|まあ)"
    r"(?:[、，,]\s*|(?=$|[\s、。，,！？!?]))"
)
_EN_FILLER_RE = re.compile(
    r"(?i)(?:^|(?<=[\s,;.!?]))"
    r"(?:umm?|uhh?|uh-huh|erm|er|hmm+)"
    r"(?:,\s*|(?=$|[\s,.;!?]))"
)


def strip_asr_fillers(text: str) -> str:
    """Remove common Japanese/English hesitation fillers without altering surrounding content words."""
    if not text or not text.strip():
        return ""
    cleaned = _JP_FILLER_RE.sub(" ", text)
    cleaned = _EN_FILLER_RE.sub(" ", cleaned)
    # Collapse repeated spaces and stray leading/duplicate separators left behind by filler removal.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^[、，,;:\-]+\s*", "", cleaned)
    cleaned = re.sub(r"([、，,])\s*(?:[、，,])+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([、。，,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([、。，,])\s+(?=[\u3040-\u30ff\u4e00-\u9fff])", r"\1", cleaned)
    return cleaned.strip()


def restore_asr_punctuation(text: str) -> str:
    """Restore terminal punctuation (`。` for Japanese/CJK, `.` for Latin text) if missing."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"\s+([、。，,.!?;:])", r"\1", cleaned)
    if _TERMINAL_PUNCT_RE.search(cleaned):
        return cleaned
    if _JP_CHAR_RE.search(cleaned):
        return f"{cleaned}。"
    return f"{cleaned}."


def postprocess_asr_text(
    text: str,
    *,
    remove_fillers: bool = False,
    restore_punctuation: bool = False,
) -> str:
    """Apply optional filler removal and punctuation restoration; returns `text` verbatim when both are False."""
    if not remove_fillers and not restore_punctuation:
        return text
    out = text
    if remove_fillers:
        out = strip_asr_fillers(out)
    if restore_punctuation:
        out = restore_asr_punctuation(out)
    return out


def postprocess_asr_segments(
    segments: Sequence[AsrSegment],
    *,
    remove_fillers: bool = False,
    restore_punctuation: bool = False,
) -> list[AsrSegment]:
    """Apply optional post-processing across `AsrSegment` cues, dropping cues that become empty."""
    if not remove_fillers and not restore_punctuation:
        return list(segments)
    out: list[AsrSegment] = []
    for seg in segments:
        processed = postprocess_asr_text(
            seg.text,
            remove_fillers=remove_fillers,
            restore_punctuation=restore_punctuation,
        )
        if processed:
            out.append(AsrSegment(start_sec=seg.start_sec, end_sec=seg.end_sec, text=processed))
    return out
