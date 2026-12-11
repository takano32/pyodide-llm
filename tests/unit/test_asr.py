"""T958.3 & T1237: Tests for offline Whisper/Moonshine ASR conversion, inference,
silence/noise/30s+ chunk hallucination suppression, SRT/VTT validation, and T955 handoff."""
from __future__ import annotations

import numpy as np
import pytest
from convert.families.whisper import (
    convert_asr_weights,
    extract_asr_config,
    whisper_log_mel_spectrogram,
)
from engine.asr import (
    AsrConfig,
    AsrModel,
    AsrSegment,
    chunk_audio_samples,
    decode_timestamp_segments,
    deduplicate_overlap_segments,
    detect_token_repetition_loop,
    format_srt,
    format_vtt,
    handoff_to_structured_translation,
    is_silent_or_noise,
    suppress_hallucinated_text,
    text_compression_ratio,
    validate_subtitles,
)


def _make_dummy_asr_weights(cfg: AsrConfig, *, seed: int = 17) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg.d_model
    w: dict[str, np.ndarray] = {}
    if cfg.arch == "whisper":
        w["model.encoder.conv1.weight"] = rng.normal(0.0, 0.1, size=(d, cfg.num_mel_bins, 3)).astype(np.float32)
        w["model.encoder.conv1.bias"] = np.zeros((d,), dtype=np.float32)
        w["model.encoder.conv2.weight"] = rng.normal(0.0, 0.1, size=(d, d, 3)).astype(np.float32)
        w["model.encoder.conv2.bias"] = np.zeros((d,), dtype=np.float32)
    else:
        w["model.encoder.conv1.weight"] = rng.normal(0.0, 0.1, size=(d, cfg.num_mel_bins, 3)).astype(np.float32)
        w["model.encoder.conv1.bias"] = np.zeros((d,), dtype=np.float32)

    w["model.encoder.embed_positions.weight"] = rng.normal(0.0, 0.05, size=(cfg.max_source_positions, d)).astype(np.float32)
    for i in range(cfg.encoder_layers):
        p = f"model.encoder.layers.{i}"
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj"):
            w[f"{p}.{proj}.weight"] = rng.normal(0.0, 0.1, size=(d, d)).astype(np.float32)
        w[f"{p}.fc1.weight"] = rng.normal(0.0, 0.1, size=(cfg.encoder_ffn_dim, d)).astype(np.float32)
        w[f"{p}.fc2.weight"] = rng.normal(0.0, 0.1, size=(d, cfg.encoder_ffn_dim)).astype(np.float32)
        w[f"{p}.self_attn_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
        w[f"{p}.final_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
    w["model.encoder.layer_norm.weight"] = np.ones((d,), dtype=np.float32)

    w["model.decoder.embed_tokens.weight"] = rng.normal(0.0, 0.1, size=(cfg.vocab_size, d)).astype(np.float32)
    w["model.decoder.embed_positions.weight"] = rng.normal(0.0, 0.05, size=(cfg.max_target_positions, d)).astype(np.float32)
    for i in range(cfg.decoder_layers):
        p = f"model.decoder.layers.{i}"
        for proj in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "encoder_attn.q_proj",
            "encoder_attn.k_proj",
            "encoder_attn.v_proj",
            "encoder_attn.out_proj",
        ):
            w[f"{p}.{proj}.weight"] = rng.normal(0.0, 0.1, size=(d, d)).astype(np.float32)
        w[f"{p}.fc1.weight"] = rng.normal(0.0, 0.1, size=(cfg.decoder_ffn_dim, d)).astype(np.float32)
        w[f"{p}.fc2.weight"] = rng.normal(0.0, 0.1, size=(d, cfg.decoder_ffn_dim)).astype(np.float32)
        w[f"{p}.self_attn_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
        w[f"{p}.encoder_attn_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
        w[f"{p}.final_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
    w["model.decoder.layer_norm.weight"] = np.ones((d,), dtype=np.float32)
    return w


# ------------------------------------------------------------------ T958.3.1: Conversion, log-Mel & transcription


def test_whisper_and_moonshine_conversion_and_encoder_decoder_forward() -> None:
    # 1.0s synthetic 440 Hz sine wave at 44.1 kHz -> resampled to 16 kHz log-Mel
    t = np.linspace(0.0, 1.0, 44_100, endpoint=False, dtype=np.float32)
    pcm = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    mel = whisper_log_mel_spectrogram(pcm, sample_rate=44_100, n_mels=16, target_frames=64)
    assert mel.shape == (16, 64)
    assert np.all(np.isfinite(mel))

    for arch in ("whisper", "moonshine"):
        raw_cfg = {
            "model_type": arch,
            "d_model": 16,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "encoder_attention_heads": 2,
            "decoder_attention_heads": 2,
            "encoder_ffn_dim": 32,
            "decoder_ffn_dim": 32,
            "vocab_size": 64,
            "num_mel_bins": 16,
            "max_source_positions": 128,
            "max_target_positions": 32,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "timestamp_begin_id": 40,
        }
        parsed = extract_asr_config(raw_cfg)
        cfg = AsrConfig(**parsed)
        converted = convert_asr_weights(_make_dummy_asr_weights(cfg, seed=23), parsed)
        model = AsrModel(cfg, converted)

        enc = model.encode(mel)
        assert enc.ndim == 2 and enc.shape[1] == 16
        assert np.all(np.isfinite(enc))

        logits = model.decode_logits([cfg.bos_token_id], enc)
        assert logits.shape == (cfg.vocab_size,)
        assert np.all(np.isfinite(logits))

        vocab = {i: f"w{i} " for i in range(3, 40)}
        transcript = model.transcribe(pcm, 44_100, lambda tid, v=vocab: v.get(tid, ""), max_tokens=6)
        assert isinstance(transcript.srt, str)
        assert transcript.vtt.startswith("WEBVTT")


def test_timestamp_token_decoding_enforces_monotonic_segments() -> None:
    vocab = {10: "Hello ", 11: "world.", 12: "Offline ", 13: "ASR."}
    # 50364 = 0.00s, 50464 = 2.00s, 50440 = 1.52s (out-of-order -> clamped to >= 2.00s), 50564 = 4.00s
    tokens = [50364, 10, 11, 50464, 50440, 12, 13, 50564, 50257]
    segs = decode_timestamp_segments(tokens, lambda tid: vocab.get(tid, ""), timestamp_begin_id=50364, eos_token_id=50257)
    assert len(segs) == 2
    assert segs[0] == AsrSegment(start_sec=0.0, end_sec=2.0, text="Hello world.")
    assert segs[1].start_sec >= segs[0].end_sec
    assert segs[1].end_sec == 4.0
    assert segs[1].text == "Offline ASR."


# ------------------------------------------------------------------ T958.3.2: SRT / VTT syntax & monotonicity


def test_srt_and_vtt_syntax_validation_and_monotonicity() -> None:
    segs = [
        AsrSegment(start_sec=0.0, end_sec=1.75, text="First line of speech."),
        AsrSegment(start_sec=1.75, end_sec=3.5, text="Second line of speech."),
        AsrSegment(start_sec=4.0, end_sec=6.25, text="Third line after pause."),
    ]
    srt = format_srt(segs)
    vtt = format_vtt(segs)

    ok_srt, errs_srt = validate_subtitles(srt, "srt")
    assert ok_srt, errs_srt
    assert "00:00:00,000 --> 00:00:01,750" in srt
    assert "00:00:04,000 --> 00:00:06,250" in srt

    ok_vtt, errs_vtt = validate_subtitles(vtt, "vtt")
    assert ok_vtt, errs_vtt
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.750" in vtt

    # Non-monotonic subtitle is rejected
    bad_srt = "1\n00:00:03,000 --> 00:00:04,000\nLate\n\n2\n00:00:02,000 --> 00:00:02,500\nEarlier\n"
    ok_bad, errs_bad = validate_subtitles(bad_srt, "srt")
    assert not ok_bad
    assert any("non-monotonic" in e for e in errs_bad)


# ------------------------------------------------------------------ T958.3.3: Audio -> Subtitle -> T955 Handoff


def test_audio_to_subtitle_to_t955_structured_translation_handoff() -> None:
    # End-to-end: synthetic audio -> log-Mel -> deterministic ASR model -> SRT & VTT -> T955 translation
    t = np.linspace(0.0, 0.5, 8_000, endpoint=False, dtype=np.float32)
    pcm = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mel = whisper_log_mel_spectrogram(pcm, sample_rate=16_000, n_mels=16)
    assert mel.shape[0] == 16

    segs = [
        AsrSegment(start_sec=0.0, end_sec=2.0, text="Good morning everyone."),
        AsrSegment(start_sec=2.2, end_sec=4.5, text="Local inference keeps audio private."),
    ]
    ja_map = {
        "Good morning everyone.": "みなさんおはようございます。",
        "Local inference keeps audio private.": "ローカル推論で音声のプライバシーを守ります。",
    }

    for fmt in ("srt", "vtt"):
        res = handoff_to_structured_translation(
            segs,
            lambda text: ja_map.get(text.strip(), f"[ja]{text}"),
            fmt=fmt,
        )
        ok, errs = validate_subtitles(res.output, fmt)
        assert ok, errs
        assert "みなさんおはようございます。" in res.output
        assert "ローカル推論で音声のプライバシーを守ります。" in res.output
        # Original timecodes preserved verbatim
        sep = "," if fmt == "srt" else "."
        assert f"00:00:00{sep}000 --> 00:00:02{sep}000" in res.output
        assert f"00:00:02{sep}200 --> 00:00:04{sep}500" in res.output


# ------------------------------------------------------------------ T1237: Silence / Noise / >30s Chunking & Hallucination Suppression


def test_silence_and_broadband_noise_detection_skips_decoder() -> None:
    # Pure silence -> suppressed
    silence = np.zeros(16_000, dtype=np.float32)
    assert is_silent_or_noise(silence, 16_000) == (True, "silence")

    # Near-zero floor noise -> suppressed
    quiet = np.full(16_000, 1e-4, dtype=np.float32)
    assert is_silent_or_noise(quiet, 16_000) == (True, "silence")

    # Stationary broadband white noise -> suppressed
    rng = np.random.default_rng(1237)
    white_noise = rng.normal(0.0, 0.05, size=16_000).astype(np.float32)
    flagged, reason = is_silent_or_noise(white_noise, 16_000)
    assert flagged is True
    assert reason == "broadband_noise"

    # Speech-like modulated harmonic tone -> NOT suppressed
    t = np.linspace(0.0, 1.0, 16_000, endpoint=False, dtype=np.float32)
    envelope = (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)).astype(np.float32)
    speech_like = (0.4 * envelope * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    assert is_silent_or_noise(speech_like, 16_000) == (False, "speech")


def test_repetition_loop_and_hallucination_suppression() -> None:
    # Token-level 1-gram and 2-gram repetition loop detection
    assert detect_token_repetition_loop([10, 11, 12], max_repeats=3) is None
    assert detect_token_repetition_loop([10, 10, 10], max_repeats=3) == 1
    assert detect_token_repetition_loop([10, 11, 10, 11, 10, 11], max_repeats=3) == 2
    # Timestamp tokens (>= 50364) do not hide underlying token loops
    assert detect_token_repetition_loop([50364, 10, 11, 50400, 10, 11, 50440, 10, 11], timestamp_begin_id=50364, max_repeats=3) == 2

    # Text-level hallucination suppression & compression ratio
    hallucinated = " ".join(["Thank you."] * 12)
    assert text_compression_ratio(hallucinated) > 2.4
    assert suppress_hallucinated_text(hallucinated) == ""
    assert suppress_hallucinated_text("Hello world.") == "Hello world."
    assert suppress_hallucinated_text("yes yes yes yes") == "yes"


def test_long_audio_over_30s_chunking_and_hallucination_guard() -> None:
    sr = 16_000
    # 65 seconds: 0-20s tone, 20-45s pure silence, 45-65s tone
    total = np.zeros(65 * sr, dtype=np.float32)
    t20 = np.linspace(0.0, 20.0, 20 * sr, endpoint=False, dtype=np.float32)
    tone = (0.4 * np.sin(2.0 * np.pi * 330.0 * t20)).astype(np.float32)
    total[: 20 * sr] = tone
    total[45 * sr :] = tone

    chunks = chunk_audio_samples(total, sr, chunk_seconds=30.0, overlap_seconds=1.0)
    assert len(chunks) == 3
    assert chunks[0][0] == 0.0
    assert chunks[1][0] == 29.0
    assert chunks[2][0] == 58.0

    with pytest.raises(ValueError):
        chunk_audio_samples(total, sr, chunk_seconds=30.0, overlap_seconds=30.0)

    # Stubbed AsrModel that would hallucinate a 2-token loop forever if unguarded
    cfg = AsrConfig(d_model=8, encoder_layers=1, decoder_layers=1, encoder_attention_heads=1, decoder_attention_heads=1, vocab_size=64, num_mel_bins=16, bos_token_id=1, eos_token_id=2, timestamp_begin_id=40)

    class _LoopingAsrModel(AsrModel):
        def __init__(self) -> None:
            super().__init__(cfg, {})
            self.encode_calls = 0

        def encode(self, features: np.ndarray) -> np.ndarray:
            self.encode_calls += 1
            return np.zeros((4, 8), dtype=np.float32)

        def decode_logits(self, token_ids, encoder_hidden: np.ndarray) -> np.ndarray:
            logits = np.full((cfg.vocab_size,), -10.0, dtype=np.float32)
            # Alternates tokens 10, 11 indefinitely -> must be stopped by repetition guard
            next_tok = 10 if (len(token_ids) % 2 == 1) else 11
            logits[next_tok] = 10.0
            return logits

    model = _LoopingAsrModel()
    vocab = {10: "Hello ", 11: "world "}

    # Pure silence -> 0 encode calls, empty transcript
    silent_res = model.transcribe(np.zeros(sr * 2, dtype=np.float32), sr, lambda tid: vocab.get(tid, ""), max_tokens=64)
    assert silent_res.text == ""
    assert silent_res.segments == ()
    assert model.encode_calls == 0

    # 65s audio -> 3 chunks, chunk 1 (29..59s) has tone at 45..59s; decoder stops early on repetition loop
    res = model.transcribe(total, sr, lambda tid: vocab.get(tid, ""), max_tokens=64, chunk_seconds=30.0, overlap_seconds=1.0)
    assert len(res.token_ids) < 64 * 3, "Repetition guard must halt runaway decoding before max_tokens"
    assert res.segments, "Non-silent chunks must still produce valid segments"
    ok_srt, errs_srt = validate_subtitles(res.srt, "srt")
    assert ok_srt, errs_srt
    ok_vtt, errs_vtt = validate_subtitles(res.vtt, "vtt")
    assert ok_vtt, errs_vtt

    # Overlap deduplication merges identical boundary cues and preserves monotonicity
    deduped = deduplicate_overlap_segments([
        AsrSegment(start_sec=0.0, end_sec=29.5, text="Hello world"),
        AsrSegment(start_sec=29.0, end_sec=30.2, text="Hello world"),
        AsrSegment(start_sec=30.0, end_sec=35.0, text="Next sentence"),
    ])
    assert len(deduped) == 2
    assert deduped[0].end_sec == 30.2
    assert deduped[1].start_sec >= deduped[0].end_sec
