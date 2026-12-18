"""T3086: Integration unit tests for audio_projectors wiring into asr, tts, and worker_rpc."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from engine.asr import AsrConfig, AsrModel, concat_audio_with_text_embeddings
from engine.audio_projectors import (
    AudioProjectorConfig,
    OmniAudioDecodeResult,
    OmniAudioDecoderHook,
    concat_audio_text_embeddings,
    create_audio_projector,
    expected_projected_frames,
)
from engine.tts import (
    ConvNeXtBlock1D,
    VocosCodecDecoder,
    create_omni_decoder_hook,
    decode_omni_tokens,
)
from engine.worker_rpc import WorkerRpcController
from engine.worker_state import LoadLifecycle


def _sine_wave(freq_hz: float, sample_rate: int, duration_s: float) -> np.ndarray:
    n = max(1, int(round(sample_rate * duration_s)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return (0.5 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _make_tiny_asr_model(n_mels: int = 16, d_model: int = 16) -> AsrModel:
    rng = np.random.default_rng(11)
    s = np.float32(0.05)
    cfg = AsrConfig(
        arch="whisper",
        d_model=d_model,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        vocab_size=64,
        num_mel_bins=n_mels,
        max_source_positions=100,
        max_target_positions=32,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        timestamp_begin_id=50,
    )
    w: dict[str, np.ndarray] = {
        "encoder.conv1.weight": rng.standard_normal((d_model, n_mels, 3)).astype(np.float32) * s,
        "encoder.conv1.bias": np.zeros(d_model, dtype=np.float32),
        "encoder.conv2.weight": rng.standard_normal((d_model, d_model, 3)).astype(np.float32) * s,
        "encoder.conv2.bias": np.zeros(d_model, dtype=np.float32),
        "encoder.embed_positions.weight": rng.standard_normal((100, d_model)).astype(np.float32) * s,
        "encoder.layer_norm.weight": np.ones(d_model, dtype=np.float32),
        "encoder.layer_norm.bias": np.zeros(d_model, dtype=np.float32),
        "encoder.layers.0.self_attn_layer_norm.weight": np.ones(d_model, dtype=np.float32),
        "encoder.layers.0.self_attn_layer_norm.bias": np.zeros(d_model, dtype=np.float32),
        "encoder.layers.0.final_layer_norm.weight": np.ones(d_model, dtype=np.float32),
        "encoder.layers.0.final_layer_norm.bias": np.zeros(d_model, dtype=np.float32),
        "encoder.layers.0.fc1.weight": rng.standard_normal((32, d_model)).astype(np.float32) * s,
        "encoder.layers.0.fc1.bias": np.zeros(32, dtype=np.float32),
        "encoder.layers.0.fc2.weight": rng.standard_normal((d_model, 32)).astype(np.float32) * s,
        "encoder.layers.0.fc2.bias": np.zeros(d_model, dtype=np.float32),
    }
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        w[f"encoder.layers.0.self_attn.{proj}.weight"] = (
            rng.standard_normal((d_model, d_model)).astype(np.float32) * s
        )
        w[f"encoder.layers.0.self_attn.{proj}.bias"] = np.zeros(d_model, dtype=np.float32)
    return AsrModel(cfg, w)


def _make_tiny_vocos_decoder(sample_rate: int = 24_000) -> VocosCodecDecoder:
    rng = np.random.default_rng(7)
    vocab, d_in, c, h, k, n_fft, hop = 16, 8, 12, 24, 3, 64, 16
    scale = np.float32(0.05)
    blk = ConvNeXtBlock1D(
        dwconv_weight=rng.standard_normal((c, 1, k)).astype(np.float32) * scale,
        dwconv_bias=np.zeros(c, dtype=np.float32),
        norm_weight=np.ones(c, dtype=np.float32),
        norm_bias=np.zeros(c, dtype=np.float32),
        pwconv1_weight=rng.standard_normal((h, c)).astype(np.float32) * scale,
        pwconv1_bias=np.zeros(h, dtype=np.float32),
        pwconv2_weight=rng.standard_normal((c, h)).astype(np.float32) * scale,
        pwconv2_bias=np.zeros(c, dtype=np.float32),
        gamma=np.ones(c, dtype=np.float32) * np.float32(0.1),
    )
    return VocosCodecDecoder(
        codebook=rng.standard_normal((vocab, d_in)).astype(np.float32) * scale,
        embed_weight=rng.standard_normal((c, d_in, k)).astype(np.float32) * scale,
        embed_bias=np.zeros(c, dtype=np.float32),
        norm_in_weight=np.ones(c, dtype=np.float32),
        norm_in_bias=np.zeros(c, dtype=np.float32),
        blocks=(blk,),
        norm_out_weight=np.ones(c, dtype=np.float32),
        norm_out_bias=np.zeros(c, dtype=np.float32),
        head_weight=rng.standard_normal((n_fft + 2, c)).astype(np.float32) * scale,
        head_bias=np.zeros(n_fft + 2, dtype=np.float32),
        n_fft=n_fft,
        hop_length=hop,
        sample_rate=sample_rate,
    )


def _make_tiny_projector(
    name: str = "lfm3-omni",
    *,
    sample_rate: int = 24_000,
    n_mels: int = 16,
    text_hidden_size: int = 32,
    subsampling_factor: int = 4,
) -> Any:
    cfg = AudioProjectorConfig(
        model_type=name,
        sample_rate=sample_rate,
        n_mels=n_mels,
        encoder_dim=20,
        projector_hidden_dim=24,
        text_hidden_size=text_hidden_size,
        subsampling_factor=subsampling_factor,
        conv_kernel_size=5,
        supports_omni_output=(name in ("lfm3-omni", "qwen2.5-omni")),
    )
    return create_audio_projector(name, config=cfg, seed=42)


def test_concat_audio_text_embeddings_positions_and_validation() -> None:
    txt = np.arange(12, dtype=np.float32).reshape(3, 4)
    aud = np.full((2, 4), -1.0, dtype=np.float32)

    # Prepend by default
    prep = concat_audio_text_embeddings(txt, aud)
    assert prep.shape == (5, 4)
    assert prep.dtype == np.float32
    assert prep.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(prep[:2], aud)
    np.testing.assert_array_equal(prep[2:], txt)

    # Middle insertion
    mid = concat_audio_text_embeddings(txt, aud, insert_index=1)
    assert mid.shape == (5, 4)
    np.testing.assert_array_equal(mid[:1], txt[:1])
    np.testing.assert_array_equal(mid[1:3], aud)
    np.testing.assert_array_equal(mid[3:], txt[1:])

    # Append when insert_index >= len(text)
    app = concat_audio_text_embeddings(txt, aud, insert_index=10)
    assert app.shape == (5, 4)
    np.testing.assert_array_equal(app[:3], txt)
    np.testing.assert_array_equal(app[3:], aud)

    # Empty edge cases
    empty = np.zeros((0, 4), dtype=np.float32)
    np.testing.assert_array_equal(concat_audio_text_embeddings(txt, empty), txt)
    np.testing.assert_array_equal(concat_audio_text_embeddings(empty, aud), aud)

    # Validation
    with pytest.raises(ValueError, match="Expected 2D embeddings"):
        concat_audio_text_embeddings(txt[0], aud)
    with pytest.raises(ValueError, match="Hidden size mismatch"):
        concat_audio_text_embeddings(txt, np.zeros((2, 6), dtype=np.float32))


def test_asr_encoder_to_projector_and_text_concat_wiring() -> None:
    model = _make_tiny_asr_model(n_mels=16, d_model=16)
    projector = _make_tiny_projector("lfm3-omni", n_mels=16, text_hidden_size=32, subsampling_factor=4)
    mel_ct = np.random.default_rng(3).standard_normal((16, 20)).astype(np.float32)

    # Legacy encode path unaffected
    enc = model.encode(mel_ct)
    assert enc.ndim == 2 and enc.shape[1] == 16

    audio_embeds = model.encode_and_project(mel_ct, projector)
    expected_tokens = expected_projected_frames(enc.shape[0], 4)
    assert audio_embeds.shape == (expected_tokens, 32)
    assert audio_embeds.dtype == np.float32
    assert np.all(np.isfinite(audio_embeds))

    text_embeds = np.ones((5, 32), dtype=np.float32)
    combined = model.prepare_multimodal_embeddings(mel_ct, text_embeds, projector, insert_index=2)
    assert combined.shape == (5 + expected_tokens, 32)
    np.testing.assert_allclose(combined[2 : 2 + expected_tokens], audio_embeds)

    # Delegation helper matches direct concat
    direct = concat_audio_with_text_embeddings(text_embeds, audio_embeds, insert_index=2)
    np.testing.assert_array_equal(combined, direct)

    with pytest.raises(TypeError, match="BaseAudioProjector or str"):
        model.encode_and_project(mel_ct, 12345)


def test_tts_omni_decoder_hook_wiring() -> None:
    token_ids = [5, 1000, 1002, 1004, 1015, 7]

    # Without decoder
    hook_none = create_omni_decoder_hook(1000, 16, decoder=None, sample_rate=24_000)
    assert isinstance(hook_none, OmniAudioDecoderHook)
    res_none = decode_omni_tokens(token_ids, 1000, 16, decoder=None, return_wav=True)
    assert isinstance(res_none, OmniAudioDecodeResult)
    assert res_none.codec_tokens == (0, 2, 4, 15)
    assert res_none.backend == "none"
    assert res_none.waveform is None

    # Bound via VocosCodecDecoder.make_omni_hook
    decoder = _make_tiny_vocos_decoder(sample_rate=16_000)
    hook = decoder.make_omni_hook(1000, 16)
    assert isinstance(hook, OmniAudioDecoderHook)
    assert hook.sample_rate == 16_000
    res = hook.decode_tokens(token_ids, return_wav=True)
    assert res.backend == "engine.tts"
    assert res.waveform is not None and res.waveform.size > 0
    assert np.all(np.isfinite(res.waveform))
    assert res.wav_bytes is not None and res.wav_bytes[:4] == b"RIFF"


def test_worker_rpc_text_only_and_audio_projector_tts_wiring() -> None:
    rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=1, state="ready"))
    assert rpc.project_audio_for_generate(np.zeros((8, 16), dtype=np.float32)) is None
    assert rpc.decode_omni_output([1000, 1001]) is None

    seen: list[Mapping[str, Any]] = []

    def handler(msg: Mapping[str, Any], ep: int) -> dict[str, Any]:
        seen.append(msg)
        return {"type": "done", "epoch": ep, "token_ids": [1, 1000, 1003, 1007]}

    rpc.register("generate", handler)

    # Legacy text-only call stays untouched
    res_text = rpc.dispatch({"type": "generate", "prompt": "hello"})
    assert res_text["type"] == "done"
    assert "audio_embeddings" not in seen[-1]
    assert "omni_audio" not in res_text

    # Wire projector + TTS hook
    projector = _make_tiny_projector("lfm3-omni", sample_rate=24_000, n_mels=16, text_hidden_size=32)
    decoder = _make_tiny_vocos_decoder(sample_rate=24_000)
    rpc.attach_audio_projector(projector)
    rpc.attach_omni_decoder(decoder.make_omni_hook(1000, 16))

    # audio_features + text_embeds + insert_index (caller dict is not mutated)
    feats = np.random.default_rng(9).standard_normal((12, 16)).astype(np.float32)
    text_embeds = np.zeros((4, 32), dtype=np.float32)
    msg_feat = {
        "type": "generate",
        "audio_features": feats,
        "text_embeds": text_embeds,
        "audio_insert_index": 1,
        "return_audio": True,
        "return_wav": True,
    }
    res_feat = rpc.dispatch(msg_feat)
    assert "audio_embeddings" not in msg_feat
    assert "audio_embeddings" in seen[-1]
    expected_aud_toks = expected_projected_frames(12, 4)
    assert seen[-1]["audio_embeddings"].shape == (4 + expected_aud_toks, 32)
    assert isinstance(res_feat["omni_audio"], OmniAudioDecodeResult)
    assert res_feat["omni_audio"].backend == "engine.tts"
    assert res_feat["omni_audio"].codec_tokens == (0, 3, 7)
    assert res_feat["omni_audio"].wav_bytes is not None
    assert res_feat["omni_audio"].wav_bytes[:4] == b"RIFF"

    # audio_pcm with invalid sample rate returns structured error & restores ready state
    bad_pcm_res = rpc.dispatch({"type": "generate", "audio_pcm": _sine_wave(440.0, 24_000, 0.1)})
    assert bad_pcm_res["type"] == "error"
    assert "audio_sample_rate" in bad_pcm_res["message"]
    assert rpc.lifecycle.state == "ready"

    # audio_pcm with valid sample rate succeeds without attaching omni_audio when return_audio omitted
    pcm = _sine_wave(440.0, 24_000, 0.1)
    res_pcm = rpc.dispatch({"type": "generate", "audio_pcm": pcm, "audio_sample_rate": 24_000})
    assert "audio_embeddings" in seen[-1]
    assert seen[-1]["audio_embeddings"].shape[1] == 32
    assert "omni_audio" not in res_pcm


# ---------------------------------------------------------------------------
# T3138.2.2: Discrete audio codecs (Mimi / EnCodec / SNAC / DAC) wiring tests
# ---------------------------------------------------------------------------


def test_discrete_audio_codec_projector_mimi_encodec_snac_dac() -> None:
    from engine.audio_projectors import (
        DiscreteAudioCodecProjector,
        create_audio_codec_projector,
    )

    # Mimi (uniform RVQ) -> projected to LM hidden size
    mimi = create_audio_codec_projector(
        "kyutai-mimi",
        num_codebooks=4,
        codebook_size=32,
        codebook_dim=16,
        text_hidden_size=48,
        seed=10,
    )
    assert isinstance(mimi, DiscreteAudioCodecProjector)
    assert mimi.spec.name == "mimi"
    mimi_tokens = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [1, 2, 3, 4], [8, 9, 10, 11]], dtype=np.int64)
    mimi_raw = mimi.decode_to_embeddings(mimi_tokens)
    mimi_lm = mimi.encode_tokens(mimi_tokens)
    assert mimi_raw.shape == (4, 16)
    assert mimi_lm.shape == (4, 48)
    assert np.all(np.isfinite(mimi_lm))

    # SNAC (hierarchical 1:2:4)
    snac = create_audio_codec_projector(
        "snac",
        num_codebooks=3,
        codebook_size=64,
        codebook_dim=12,
        text_hidden_size=24,
        seed=20,
    )
    snac_levels = [
        np.array([1, 2], dtype=np.int64),
        np.array([3, 4, 5, 6], dtype=np.int64),
        np.array([7, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64),
    ]
    aligned = snac.align_tokens(snac_levels)
    assert aligned.shape == (3, 8)
    snac_lm = snac.encode_tokens(snac_levels)
    assert snac_lm.shape == (8, 24)
    assert np.all(np.isfinite(snac_lm))

    # EnCodec with quantizer weights
    encodec = create_audio_codec_projector(
        "encodec",
        num_codebooks=2,
        codebook_size=16,
        codebook_dim=8,
        quantizer_weights=[1.0, 0.5],
        seed=30,
    )
    enc_tokens = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    enc_embs = encodec.encode_tokens(enc_tokens)
    assert enc_embs.shape == (3, 8)
    assert np.all(np.isfinite(enc_embs))


def test_omni_decoder_hook_rvq_decoding_and_fallback() -> None:
    from engine.audio_codecs import AudioCodecSpec, init_synthetic_codebooks

    snac_spec = AudioCodecSpec(
        name="snac",
        sample_rate=24_000,
        frame_rate=12.0,
        num_codebooks=3,
        codebook_size=32,
        codebook_dim=8,
        scale_ratios=(1, 2, 4),
        hierarchical=True,
    )
    codebooks = init_synthetic_codebooks(snac_spec, seed=5)
    hook = OmniAudioDecoderHook(
        audio_token_start=2000,
        codebook_size=32,
        sample_rate=24_000,
        codec_decoder=None,
        codec_spec=snac_spec,
        rvq_codebooks=codebooks,
    )
    # Multi-scale SNAC RVQ decoding
    snac_levels = [
        [0, 1],
        [2, 3, 4, 5],
        [6, 7, 8, 9, 10, 11, 12, 13],
    ]
    rvq_res = hook.decode_rvq_tokens(snac_levels)
    assert rvq_res.backend == "engine.audio_codecs"
    assert rvq_res.codec_name == "snac"
    assert rvq_res.sample_rate == 24_000
    assert rvq_res.rvq_embeddings is not None
    assert rvq_res.rvq_embeddings.shape == (8, 8)
    assert np.all(np.isfinite(rvq_res.rvq_embeddings))

    # Single-codebook fallback when codec_decoder is None and rvq_codebooks is set
    mimi_spec = AudioCodecSpec(
        name="mimi",
        sample_rate=24_000,
        frame_rate=12.5,
        num_codebooks=1,
        codebook_size=32,
        codebook_dim=8,
    )
    mimi_cbs = init_synthetic_codebooks(mimi_spec, seed=6)
    fallback_hook = OmniAudioDecoderHook(
        audio_token_start=2000,
        codebook_size=32,
        sample_rate=24_000,
        codec_decoder=None,
        codec_spec=mimi_spec,
        rvq_codebooks=mimi_cbs,
    )
    fb_res = fallback_hook.decode_tokens([10, 2001, 2005, 2010, 99])
    assert fb_res.backend == "engine.audio_codecs"
    assert fb_res.codec_name == "mimi"
    assert fb_res.codec_tokens == (1, 5, 10)
    assert fb_res.rvq_embeddings is not None
    assert fb_res.rvq_embeddings.shape == (3, 8)


def test_worker_rpc_audio_codec_command_list_spec_align_decode() -> None:
    from engine.audio_codecs import init_synthetic_codebooks
    from engine.audio_projectors import create_audio_codec_projector
    from engine.worker_rpc import ALLOWED_COMMANDS

    assert "audio_codec" in ALLOWED_COMMANDS
    rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=2, state="ready"))

    # list
    res_list = rpc.dispatch({"type": "audio_codec", "action": "list", "request_id": "ac-1"})
    assert res_list["type"] == "audio_codec_result"
    assert res_list["request_id"] == "ac-1"
    assert res_list["codecs"] == ["dac", "encodec", "mimi", "snac"]

    # spec (alias resolution)
    res_spec = rpc.dispatch({"type": "audio_codec", "action": "spec", "codec": "kyutai-mimi", "request_id": "ac-2"})
    assert res_spec["type"] == "audio_codec_result"
    assert res_spec["codec"]["name"] == "mimi"
    assert res_spec["codec"]["sample_rate"] == 24_000
    assert res_spec["codec"]["num_codebooks"] == 8

    # align (SNAC 1:2:4)
    snac_levels = [[0, 1], [2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12, 13]]
    res_align = rpc.dispatch(
        {"type": "audio_codec", "action": "align", "codec": "snac", "tokens": snac_levels, "request_id": "ac-3"}
    )
    assert res_align["type"] == "audio_codec_result"
    assert res_align["shape"] == [3, 8]
    assert res_align["tokens"][0] == [0, 0, 0, 0, 1, 1, 1, 1]

    # decode with inline codebooks (no attached projector required)
    inline_cbs = init_synthetic_codebooks("encodec", num_codebooks=2, codebook_size=16, codebook_dim=6, seed=9)
    res_inline = rpc.dispatch(
        {
            "type": "audio_codec",
            "action": "decode",
            "tokens": [[0, 1, 2], [3, 4, 5]],
            "codebooks": inline_cbs,
            "request_id": "ac-4",
        }
    )
    assert res_inline["type"] == "audio_codec_result"
    assert res_inline["frames"] == 3
    assert res_inline["dim"] == 6

    # decode with attached DiscreteAudioCodecProjector
    snac_proj = create_audio_codec_projector(
        "snac",
        num_codebooks=3,
        codebook_size=32,
        codebook_dim=8,
        text_hidden_size=16,
        seed=12,
    )
    rpc.attach_audio_codec(snac_proj)
    res_attached = rpc.dispatch({"type": "audio_codec", "tokens": snac_levels, "request_id": "ac-5"})
    assert res_attached["type"] == "audio_codec_result"
    assert res_attached["codec"] == "snac"
    assert res_attached["frames"] == 8
    assert res_attached["dim"] == 16

    # Error handling
    assert rpc.dispatch({"type": "audio_codec", "action": "bogus"})["type"] == "error"
    assert rpc.dispatch({"type": "audio_codec", "action": "spec"})["type"] == "error"
    assert rpc.dispatch({"type": "audio_codec", "action": "spec", "codec": "nonexistent"})["type"] == "error"
    assert rpc.dispatch({"type": "audio_codec", "action": "decode"})["type"] == "error"


def test_worker_rpc_generate_with_discrete_audio_tokens_input_and_output() -> None:
    from engine.audio_projectors import create_audio_codec_projector

    rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=1, state="ready"))
    seen: list[Mapping[str, Any]] = []

    def handler(msg: Mapping[str, Any], ep: int) -> dict[str, Any]:
        seen.append(msg)
        return {
            "type": "done",
            "epoch": ep,
            "audio_codec_tokens": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64),
        }

    rpc.register("generate", handler)

    # Error when audio_tokens supplied without attached audio_codec_projector
    err_res = rpc.dispatch({"type": "generate", "audio_tokens": [[0, 1], [2, 3]]})
    assert err_res["type"] == "error"
    assert "no audio codec attached" in err_res["message"]
    assert rpc.lifecycle.state == "ready"

    # Attach Mimi DiscreteAudioCodecProjector
    mimi_proj = create_audio_codec_projector(
        "mimi",
        num_codebooks=2,
        codebook_size=16,
        codebook_dim=8,
        text_hidden_size=24,
        seed=77,
    )
    rpc.attach_audio_codec(mimi_proj)

    text_embeds = np.ones((3, 24), dtype=np.float32)
    msg = {
        "type": "generate",
        "audio_tokens": np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64),
        "text_embeds": text_embeds,
        "audio_insert_index": 1,
        "return_audio": True,
    }
    res = rpc.dispatch(msg)
    assert res["type"] == "done"
    assert "audio_embeddings" not in msg  # caller dict not mutated
    assert seen[-1]["audio_embeddings"].shape == (7, 24)  # 3 text + 4 audio frames
    assert isinstance(res["omni_audio"], OmniAudioDecodeResult)
    assert res["omni_audio"].backend == "engine.audio_codecs"
    assert res["omni_audio"].codec_name == "mimi"
    assert res["omni_audio"].rvq_embeddings is not None
    assert res["omni_audio"].rvq_embeddings.shape == (3, 8)
    assert rpc.lifecycle.state == "ready"

    # Out-of-bounds token ID returns structured error and restores lifecycle
    oob = rpc.dispatch({"type": "generate", "audio_tokens": np.array([[999, 1], [0, 1]], dtype=np.int64)})
    assert oob["type"] == "error"
    assert rpc.lifecycle.state == "ready"
