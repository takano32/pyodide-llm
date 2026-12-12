"""T1260: Fast Python multimodal integration tests covering Vision, OCR tiles, PDF routing, and ASR."""

import numpy as np
from engine.asr import (
    AsrSegment,
    chunk_audio_samples,
    deduplicate_overlap_segments,
    format_srt,
    format_vtt,
    is_silent_or_noise,
    suppress_hallucinated_text,
    validate_subtitles,
)
from engine.mmproj_budget import (
    classify_pdf_ingest_mode,
    plan_ocr_tile_grid,
    plan_vision_batch_budget,
    resize_with_exif,
)


def test_vision_exif_ocr_tile_and_pdf_pipeline() -> None:
    mock_rgb = np.full((1200, 900, 3), 128.0, dtype=np.float32)
    resized = resize_with_exif(mock_rgb, orientation=6, max_side=768)
    assert max(resized.shape[0], resized.shape[1]) == 768

    ocr_plan = plan_ocr_tile_grid(1800, 2400, preset="ocr_document", device_memory_gb=8.0)
    assert ocr_plan["tile_count"] >= 2
    assert ocr_plan["total_memory_mb"] <= ocr_plan["memory_ceiling_mb"]

    batch = plan_vision_batch_budget([(768, 768), (640, 480)], device_memory_gb=8.0)
    assert batch["fits"] is True
    assert batch["total_tokens"] > 0

    pdf_scan = classify_pdf_ingest_mode("", page_count=2, has_vision_model=True)
    assert pdf_scan["selected_mode"] == "vision"


def test_asr_mock_audio_chunking_hallucination_and_subtitle_pipeline() -> None:
    sr = 16_000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    speech = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    silence = np.zeros(sr, dtype=np.float32)

    assert is_silent_or_noise(silence, sr)[0] is True
    assert is_silent_or_noise(speech, sr)[0] is False

    chunks = chunk_audio_samples(speech, sample_rate=sr, chunk_seconds=1.0, overlap_seconds=0.2)
    assert len(chunks) >= 2

    assert suppress_hallucinated_text("Thank you for watching. " * 12) == ""
    assert suppress_hallucinated_text("Quarterly metrics look solid.") == "Quarterly metrics look solid."

    segs = deduplicate_overlap_segments(
        [
            AsrSegment(start_sec=0.0, end_sec=1.5, text="Hello world"),
            AsrSegment(start_sec=1.2, end_sec=2.5, text="world this is local ASR"),
        ]
    )
    assert len(segs) == 2

    srt = format_srt(segs)
    vtt = format_vtt(segs)
    ok_srt, errs_srt = validate_subtitles(srt, "srt")
    ok_vtt, errs_vtt = validate_subtitles(vtt, "vtt")
    assert ok_srt is True and errs_srt == []
    assert ok_vtt is True and errs_vtt == []
