"""T3107: Unit tests for TTS model conversion families (kokoro, orpheus, chatterbox, bark, f5_tts)."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    resolve_gguf_arch,
)
from convert.families.tts_models import (
    BARK,
    CHATTERBOX,
    DEFAULT_TTS_SAMPLE_RATE,
    F5_TTS,
    KOKORO,
    ORPHEUS,
    TTS_FAMILY_SPECS,
    classify_tts_tensor_key,
    normalize_tts_config,
    split_tts_tensor_keys,
    tts_gguf_metadata,
    tts_tensor_map,
)
from engine.audio_codecs import AUDIO_CODECS
from engine.tts import extract_audio_tokens

TTS_TYPES = ("kokoro", "orpheus", "chatterbox", "bark", "f5_tts")


def test_tts_families_registered_in_global_tables() -> None:
    expected = {
        "kokoro": KOKORO,
        "orpheus": ORPHEUS,
        "chatterbox": CHATTERBOX,
        "bark": BARK,
        "f5_tts": F5_TTS,
    }
    for model_type, family in expected.items():
        assert FAMILIES[model_type] is family
        assert family.gguf is not None
        assert GGUF[family.gguf] == (model_type, family)
        assert model_type in TTS_FAMILY_SPECS


@pytest.mark.parametrize(
    ("arch_name", "expected_type"),
    [
        ("KokoroForTTS", "kokoro"),
        ("KModel", "kokoro"),
        ("OrpheusForCausalLM", "orpheus"),
        ("OrpheusTTS", "orpheus"),
        ("ChatterboxForTTS", "chatterbox"),
        ("ChatterboxTTS", "chatterbox"),
        ("BarkModel", "bark"),
        ("BarkForConditionalGeneration", "bark"),
        ("F5TTSModel", "f5_tts"),
        ("F5TTS", "f5_tts"),
    ],
)
def test_known_architectures_map_to_tts_families(arch_name: str, expected_type: str) -> None:
    assert KNOWN_ARCHITECTURES[arch_name] == expected_type


@pytest.mark.parametrize(
    ("alias", "expected_gguf"),
    [
        ("kokoro-82m", "kokoro"),
        ("kokoro_82m", "kokoro"),
        ("orpheus-tts", "orpheus"),
        ("orpheus_tts", "orpheus"),
        ("chatterbox-tts", "chatterbox"),
        ("chatterbox_tts", "chatterbox"),
        ("suno-bark", "bark"),
        ("f5-tts", "f5_tts"),
        ("f5tts", "f5_tts"),
    ],
)
def test_gguf_arch_aliases_resolve(alias: str, expected_gguf: str) -> None:
    assert GGUF_ARCH_ALIASES[alias] == expected_gguf
    assert resolve_gguf_arch(alias) == expected_gguf


@pytest.mark.parametrize("model_type", TTS_TYPES)
def test_specs_match_engine_audio_codecs_when_declared(model_type: str) -> None:
    spec = TTS_FAMILY_SPECS[model_type]
    assert spec.default_sample_rate == DEFAULT_TTS_SAMPLE_RATE
    if spec.audio_codec is not None:
        codec = AUDIO_CODECS[spec.audio_codec]
        assert spec.default_sample_rate == codec.sample_rate
        assert spec.default_num_codebooks == codec.num_codebooks
        assert spec.default_codebook_size == codec.codebook_size


@pytest.mark.parametrize("model_type", TTS_TYPES)
def test_normalize_tts_config_defaults(model_type: str) -> None:
    cfg = normalize_tts_config({"model_type": model_type})
    spec = TTS_FAMILY_SPECS[model_type]
    assert cfg["model_type"] == model_type
    assert cfg["title"] == spec.title
    assert cfg["gguf_arch"] == spec.gguf_arch
    assert cfg["vocoder"]["kind"] == spec.vocoder_kind
    assert cfg["vocoder"]["sample_rate"] == spec.default_sample_rate
    assert cfg["acoustic"]["has_acoustic_tokens"] is spec.has_acoustic_tokens
    assert cfg["text_encoder"]["has_text_encoder"] is spec.has_text_encoder
    assert cfg["gguf_metadata"]["general.architecture"] == spec.gguf_arch


def test_normalize_tts_config_accepts_alias_fields() -> None:
    cfg = normalize_tts_config(
        {
            "model_type": "ORPHEUS",
            "sampling_rate": 24000,
            "hop_size": 256,
            "n_mels": 80,
            "n_q": 3,
            "audio_vocab_size": 4096,
            "speech_token_start": 128266,
        }
    )
    assert cfg["model_type"] == "orpheus"
    assert cfg["sample_rate"] == 24000
    assert cfg["hop_length"] == 256
    assert cfg["num_mel_bins"] == 80
    assert cfg["num_codebooks"] == 3
    assert cfg["codebook_size"] == 4096
    assert cfg["audio_token_start"] == 128266
    extracted = extract_audio_tokens([10, 128266, 128267, 132362], cfg["audio_token_start"], cfg["codebook_size"])
    assert extracted == [0, 1]


def test_normalize_tts_config_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="not a JSON object"):
        normalize_tts_config("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing a valid model_type"):
        normalize_tts_config({})
    with pytest.raises(ValueError, match="unknown TTS model_type"):
        normalize_tts_config({"model_type": "not_a_tts"})
    with pytest.raises(ValueError, match="positive integer sample_rate"):
        normalize_tts_config({"model_type": "kokoro", "sample_rate": 0})
    with pytest.raises(ValueError, match="positive num_codebooks and codebook_size"):
        normalize_tts_config({"model_type": "orpheus", "num_codebooks": 0})


def test_classify_and_split_tts_tensor_keys() -> None:
    assert classify_tts_tensor_key("decoder.generator.conv_post.weight", "kokoro") == "vocoder"
    assert classify_tts_tensor_key("predictor.duration_proj.weight", "kokoro") == "acoustic"
    assert classify_tts_tensor_key("bert.embeddings.word_embeddings.weight", "kokoro") == "text_encoder"
    assert classify_tts_tensor_key("style_embed.weight", "kokoro") == "speaker_encoder"

    assert classify_tts_tensor_key("t3.text_emb.weight", "chatterbox") == "text_encoder"
    assert classify_tts_tensor_key("t3.speech_emb.weight", "chatterbox") == "acoustic"
    assert classify_tts_tensor_key("s3gen.mel2wav.conv_post.weight", "chatterbox") == "vocoder"
    assert classify_tts_tensor_key("ve.lstm.weight_ih_l0", "chatterbox") == "speaker_encoder"

    assert classify_tts_tensor_key("semantic.input_embeds_layer.weight", "bark") == "text_encoder"
    assert classify_tts_tensor_key("coarse_acoustics.layers.0.layernorm_1.weight", "bark") == "acoustic"
    assert classify_tts_tensor_key("codec_model.quantizer.layers.0.codebook.embed", "bark") == "vocoder"

    assert classify_tts_tensor_key("vocos.head.out.weight", "f5_tts") == "vocoder"
    assert classify_tts_tensor_key("transformer.transformer_blocks.0.attn.to_q.weight", "f5_tts") == "acoustic"
    assert classify_tts_tensor_key("text_embed.weight", "f5_tts") == "text_encoder"

    grouped = split_tts_tensor_keys(
        [
            "snac.decoder.conv1.weight",
            "audio_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "mystery.tensor",
        ],
        model_type="orpheus",
    )
    assert grouped == {
        "vocoder": ["snac.decoder.conv1.weight"],
        "acoustic": ["audio_head.weight"],
        "text_encoder": ["model.layers.0.self_attn.q_proj.weight"],
        "speaker_encoder": [],
        "unknown": ["mystery.tensor"],
    }


def test_classify_tts_tensor_key_generic_fallback() -> None:
    assert classify_tts_tensor_key("vocoder.conv.weight") == "vocoder"
    assert classify_tts_tensor_key("voice_encoder.proj.weight") == "speaker_encoder"
    assert classify_tts_tensor_key("text_encoder.layers.0.weight") == "text_encoder"
    assert classify_tts_tensor_key("dit.blocks.0.weight") == "acoustic"
    assert classify_tts_tensor_key("other.weight") == "unknown"


@pytest.mark.parametrize("model_type", TTS_TYPES)
def test_tts_tensor_map_and_gguf_metadata(model_type: str) -> None:
    hf, gguf = tts_tensor_map(model_type, 2)
    assert set(hf) == set(gguf)
    assert all("{i}" not in val for val in hf.values())
    assert all("{i}" not in val for val in gguf.values())

    meta = tts_gguf_metadata(model_type)
    spec = TTS_FAMILY_SPECS[model_type]
    assert meta["general.architecture"] == spec.gguf_arch
    assert meta[f"{spec.gguf_arch}.tts.vocoder"] == spec.vocoder_kind
    if spec.has_acoustic_tokens:
        assert meta[f"{spec.gguf_arch}.tts.num_codebooks"] == spec.default_num_codebooks
        assert meta[f"{spec.gguf_arch}.tts.codebook_size"] == spec.default_codebook_size


def test_tts_tensor_map_rejects_bad_layer_index() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        tts_tensor_map("orpheus", -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        tts_tensor_map("orpheus", True)  # type: ignore[arg-type]
