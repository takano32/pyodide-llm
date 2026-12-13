"""tests/unit/test_asr_postprocess_t2883.py (T2883):
Unit tests for optional ASR Japanese/English filler removal and automatic
punctuation restoration in `src/python/engine/asr.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from engine.asr import (
    AsrConfig,
    AsrModel,
    AsrSegment,
    postprocess_asr_segments,
    postprocess_asr_text,
    restore_asr_punctuation,
    strip_asr_fillers,
)


def test_disabled_flags_preserve_raw_text_and_segments_verbatim() -> None:
    raw_jp = "えーと、あのー 今日はいい天気ですね"
    raw_en = "  Um,  uh  this is raw output  "

    assert postprocess_asr_text(raw_jp) == raw_jp
    assert postprocess_asr_text(raw_en) == raw_en
    assert postprocess_asr_text(raw_jp, remove_fillers=False, restore_punctuation=False) == raw_jp

    segs = [
        AsrSegment(start_sec=0.0, end_sec=1.2, text="えーと"),
        AsrSegment(start_sec=1.2, end_sec=2.5, text="Um, hello"),
    ]
    out_segs = postprocess_asr_segments(segs, remove_fillers=False, restore_punctuation=False)
    assert out_segs == segs


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("えーと、今日は会議があります", "今日は会議があります"),
        ("あのー、えっと、よろしくお願いします", "よろしくお願いします"),
        ("明日は、えー、東京に行きます", "明日は、東京に行きます"),
        ("えーと あのー うーん", ""),
        ("あの人は昨日来ました", "あの人は昨日来ました"),
        ("その通りだと思います", "その通りだと思います"),
    ],
)
def test_japanese_filler_removal_preserves_content_words(raw: str, expected: str) -> None:
    assert strip_asr_fillers(raw) == expected
    assert postprocess_asr_text(raw, remove_fillers=True) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Um, uh, I think we should start", "I think we should start"),
        ("Well, erm, let us check the umbrella", "Well, let us check the umbrella"),
        ("Uh-huh, hmm, okay", "okay"),
        ("UMM UH ER", ""),
        ("The earth orbits the sun", "The earth orbits the sun"),
    ],
)
def test_english_filler_removal_preserves_content_words(raw: str, expected: str) -> None:
    assert strip_asr_fillers(raw) == expected
    assert postprocess_asr_text(raw, remove_fillers=True) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("今日は晴れです", "今日は晴れです。"),
        ("明日の予定を確認します。", "明日の予定を確認します。"),
        ("本当に大丈夫ですか？", "本当に大丈夫ですか？"),
        ("This is a test", "This is a test."),
        ("Is it ready?", "Is it ready?"),
        ("Already done!", "Already done!"),
        ("   ", ""),
    ],
)
def test_automatic_punctuation_restoration(raw: str, expected: str) -> None:
    assert restore_asr_punctuation(raw) == expected
    assert postprocess_asr_text(raw, restore_punctuation=True) == expected


def test_combined_filler_removal_and_punctuation_restoration() -> None:
    jp_out = postprocess_asr_text(
        "えーと、あのー、明日の会議は10時からです",
        remove_fillers=True,
        restore_punctuation=True,
    )
    assert jp_out == "明日の会議は10時からです。"

    en_out = postprocess_asr_text(
        "Um, uh, the build succeeded",
        remove_fillers=True,
        restore_punctuation=True,
    )
    assert en_out == "the build succeeded."


def test_postprocess_asr_segments_drops_empty_cues_and_keeps_timestamps() -> None:
    segs = [
        AsrSegment(start_sec=0.0, end_sec=0.8, text="えーと、あのー"),
        AsrSegment(start_sec=0.8, end_sec=2.1, text="えっと、今日は晴れです"),
        AsrSegment(start_sec=2.1, end_sec=3.4, text="Um, see you tomorrow"),
    ]
    processed = postprocess_asr_segments(segs, remove_fillers=True, restore_punctuation=True)
    assert processed == [
        AsrSegment(start_sec=0.8, end_sec=2.1, text="今日は晴れです。"),
        AsrSegment(start_sec=2.1, end_sec=3.4, text="see you tomorrow."),
    ]


def test_asr_model_transcribe_optional_postprocess_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AsrConfig(vocab_size=64, timestamp_begin_id=50, eos_token_id=2, bos_token_id=1)
    model = AsrModel(cfg=cfg, weights={})

    # Synthetic 1s speech-like signal (non-silent)
    t = np.linspace(0.0, 1.0, 16_000, endpoint=False, dtype=np.float32)
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    token_map = {
        10: "えーと、",
        11: "今日は",
        12: "晴れです",
    }

    def fake_single_chunk(*_args: object, **_kwargs: object) -> tuple[list[AsrSegment], list[int]]:
        return [
            AsrSegment(start_sec=0.0, end_sec=0.4, text="えーと"),
            AsrSegment(start_sec=0.4, end_sec=1.0, text="えっと、今日は晴れです"),
        ], [50, 10, 11, 12, 55]

    monkeypatch.setattr(model, "_transcribe_single_chunk", fake_single_chunk)

    raw_res = model.transcribe(pcm, 16_000, lambda tid: token_map.get(tid, ""))
    assert raw_res.text == "えーと えっと、今日は晴れです"
    assert len(raw_res.segments) == 2

    clean_res = model.transcribe(
        pcm,
        16_000,
        lambda tid: token_map.get(tid, ""),
        remove_fillers=True,
        restore_punctuation=True,
    )
    assert clean_res.text == "今日は晴れです。"
    assert clean_res.segments == (AsrSegment(start_sec=0.4, end_sec=1.0, text="今日は晴れです。"),)
    assert "今日は晴れです。" in clean_res.srt
    assert "今日は晴れです。" in clean_res.vtt
