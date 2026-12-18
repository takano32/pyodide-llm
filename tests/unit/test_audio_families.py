"""T3106: Unit tests for audio, ASR, Speech-LLM, and Omni conversion families
(whisper, wav2vec2, hubert, parakeet, voxtral, moshi, qwen2_5_omni, qwen3_omni)."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.audio_models import (
    AUDIO_FAMILY_SPECS,
    HUBERT,
    MOSHI,
    PARAKEET,
    QWEN2_5_OMNI,
    QWEN3_OMNI,
    VOXTRAL,
    WAV2VEC2,
    audio_gguf_metadata,
    audio_tensor_map,
    classify_audio_tensor_key,
    normalize_audio_config,
    split_audio_tensor_keys,
)
from convert.families.whisper import WHISPER
from engine.audio_codecs import AUDIO_CODECS

AUDIO_TYPES = (
    "whisper",
    "wav2vec2",
    "hubert",
    "parakeet",
    "voxtral",
    "moshi",
    "qwen2_5_omni",
    "qwen3_omni",
)


def test_audio_families_registered_in_global_tables() -> None:
    expected = {
        "whisper": WHISPER,
        "wav2vec2": WAV2VEC2,
        "hubert": HUBERT,
        "parakeet": PARAKEET,
        "voxtral": VOXTRAL,
        "moshi": MOSHI,
        "qwen2_5_omni": QWEN2_5_OMNI,
        "qwen3_omni": QWEN3_OMNI,
    }
    for model_type, family in expected.items():
        assert FAMILIES[model_type] is family
        assert family_of({"model_type": model_type}) is family
        assert family.gguf is not None
        assert GGUF[family.gguf] == (model_type, family)
        assert model_type in AUDIO_FAMILY_SPECS


@pytest.mark.parametrize(
    ("arch_name", "expected_type"),
    [
        ("WhisperForConditionalGeneration", "whisper"),
        ("WhisperModel", "whisper"),
        ("Wav2Vec2ForCTC", "wav2vec2"),
        ("Wav2Vec2Model", "wav2vec2"),
        ("Wav2Vec2ForSequenceClassification", "wav2vec2"),
        ("HubertForCTC", "hubert"),
        ("HubertModel", "hubert"),
        ("HubertForSequenceClassification", "hubert"),
        ("ParakeetForCTC", "parakeet"),
        ("ParakeetForTDT", "parakeet"),
        ("ParakeetModel", "parakeet"),
        ("VoxtralForConditionalGeneration", "voxtral"),
        ("VoxtralModel", "voxtral"),
        ("MoshiForConditionalGeneration", "moshi"),
        ("MoshiModel", "moshi"),
        ("Qwen2_5OmniForConditionalGeneration", "qwen2_5_omni"),
        ("Qwen2_5OmniModel", "qwen2_5_omni"),
        ("Qwen2_5OmniThinkerForConditionalGeneration", "qwen2_5_omni"),
        ("Qwen3OmniMoeForConditionalGeneration", "qwen3_omni"),
        ("Qwen3OmniForConditionalGeneration", "qwen3_omni"),
        ("Qwen3OmniModel", "qwen3_omni"),
    ],
)
def test_known_architectures_map_to_audio_families(arch_name: str, expected_type: str) -> None:
    assert KNOWN_ARCHITECTURES[arch_name] == expected_type


@pytest.mark.parametrize(
    ("alias", "expected_gguf"),
    [
        ("whisper-v3", "whisper"),
        ("whisper-turbo", "whisper"),
        ("openai-whisper", "whisper"),
        ("moonshine", "whisper"),
        ("wav2vec-2", "wav2vec2"),
        ("wav2vec2-ctc", "wav2vec2"),
        ("hubert-ctc", "hubert"),
        ("parakeet-tdt", "parakeet"),
        ("parakeet-ctc", "parakeet"),
        ("fastconformer", "parakeet"),
        ("voxtral-mini", "voxtral"),
        ("voxtral-small", "voxtral"),
        ("kyutai-moshi", "moshi"),
        ("moshi-7b", "moshi"),
        ("qwen2.5-omni", "qwen2_5_omni"),
        ("qwen2.5_omni", "qwen2_5_omni"),
        ("qwen25-omni", "qwen2_5_omni"),
        ("qwen3-omni", "qwen3_omni"),
        ("qwen3_omni_moe", "qwen3_omni"),
        ("qwen3-omni-moe", "qwen3_omni"),
    ],
)
def test_gguf_arch_aliases_resolve(alias: str, expected_gguf: str) -> None:
    assert GGUF_ARCH_ALIASES[alias] == expected_gguf
    assert resolve_gguf_arch(alias) == expected_gguf


@pytest.mark.parametrize("model_type", AUDIO_TYPES)
def test_specs_match_engine_audio_codecs_when_declared(model_type: str) -> None:
    spec = AUDIO_FAMILY_SPECS[model_type]
    if spec.audio_codec is not None:
        codec = AUDIO_CODECS[spec.audio_codec]
        assert spec.default_sample_rate == codec.sample_rate
        assert spec.default_num_codebooks == codec.num_codebooks
        assert spec.default_codebook_size == codec.codebook_size


@pytest.mark.parametrize("model_type", AUDIO_TYPES)
def test_normalize_audio_config_defaults(model_type: str) -> None:
    cfg = normalize_audio_config({"model_type": model_type})
    spec = AUDIO_FAMILY_SPECS[model_type]
    assert cfg["model_type"] == model_type
    assert cfg["title"] == spec.title
    assert cfg["gguf_arch"] == spec.gguf_arch
    assert cfg["architecture_kind"] == spec.architecture_kind
    assert cfg["frontend"]["kind"] == spec.frontend_kind
    assert cfg["frontend"]["sample_rate"] == spec.default_sample_rate
    assert cfg["frontend"]["num_mel_bins"] == spec.default_num_mel_bins
    assert cfg["codec"]["audio_codec"] == spec.audio_codec
    assert cfg["components"]["audio_encoder"] is spec.has_audio_encoder
    assert cfg["components"]["audio_decoder"] is spec.has_audio_decoder
    assert cfg["components"]["vision_encoder"] is spec.has_vision_encoder
    assert cfg["gguf_metadata"]["general.architecture"] == spec.gguf_arch


def test_normalize_audio_config_reads_nested_and_alias_fields() -> None:
    omni_cfg = normalize_audio_config(
        {
            "model_type": "QWEN2_5_OMNI",
            "thinker_config": {
                "audio_config": {
                    "sampling_rate": 16000,
                    "n_fft": 400,
                    "hop_size": 160,
                    "n_mels": 128,
                }
            },
        }
    )
    assert omni_cfg["model_type"] == "qwen2_5_omni"
    assert omni_cfg["sample_rate"] == 16000
    assert omni_cfg["hop_length"] == 160
    assert omni_cfg["num_mel_bins"] == 128

    moshi_cfg = normalize_audio_config(
        {
            "model_type": "moshi",
            "audio_encoder_config": {
                "sampling_rate": 24000,
                "n_q": 8,
                "audio_vocab_size": 2048,
            },
        }
    )
    assert moshi_cfg["sample_rate"] == 24000
    assert moshi_cfg["num_codebooks"] == 8
    assert moshi_cfg["codebook_size"] == 2048

    parakeet_cfg = normalize_audio_config(
        {
            "model_type": "parakeet",
            "features": 128,
        }
    )
    assert parakeet_cfg["num_mel_bins"] == 128


def test_normalize_audio_config_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="not a JSON object"):
        normalize_audio_config("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing a valid model_type"):
        normalize_audio_config({})
    with pytest.raises(ValueError, match="unknown audio model_type"):
        normalize_audio_config({"model_type": "not_an_audio_model"})
    with pytest.raises(ValueError, match="positive integer sample_rate"):
        normalize_audio_config({"model_type": "whisper", "sample_rate": 0})
    with pytest.raises(ValueError, match="requires positive num_mel_bins"):
        normalize_audio_config({"model_type": "parakeet", "num_mel_bins": 0})
    with pytest.raises(ValueError, match="positive num_codebooks and codebook_size"):
        normalize_audio_config({"model_type": "moshi", "num_codebooks": 0})


def test_classify_and_split_audio_tensor_keys_all_families() -> None:
    # whisper
    assert classify_audio_tensor_key("model.encoder.conv1.weight", "whisper") == "audio_encoder"
    assert classify_audio_tensor_key("model.decoder.layers.0.self_attn.q_proj.weight", "whisper") == "text_backbone"
    assert classify_audio_tensor_key("proj_out.weight", "whisper") == "text_backbone"

    # wav2vec2
    assert classify_audio_tensor_key("wav2vec2.feature_extractor.conv_layers.0.conv.weight", "wav2vec2") == "audio_encoder"
    assert classify_audio_tensor_key("wav2vec2.feature_projection.projection.weight", "wav2vec2") == "projector"
    assert classify_audio_tensor_key("lm_head.weight", "wav2vec2") == "ctc_head"

    # hubert
    assert classify_audio_tensor_key("hubert.encoder.layers.0.attention.q_proj.weight", "hubert") == "audio_encoder"
    assert classify_audio_tensor_key("hubert.feature_projection.layer_norm.weight", "hubert") == "projector"
    assert classify_audio_tensor_key("lm_head.weight", "hubert") == "ctc_head"

    # parakeet
    assert classify_audio_tensor_key("encoder.layers.0.conv.depthwise_conv.weight", "parakeet") == "audio_encoder"
    assert classify_audio_tensor_key("decoder.decoder_layers.0.weight", "parakeet") == "ctc_head"
    assert classify_audio_tensor_key("joint.enc.weight", "parakeet") == "ctc_head"

    # voxtral
    assert classify_audio_tensor_key("audio_tower.layers.0.self_attn.q_proj.weight", "voxtral") == "audio_encoder"
    assert classify_audio_tensor_key("multi_modal_projector.linear_1.weight", "voxtral") == "projector"
    assert classify_audio_tensor_key("language_model.model.layers.0.self_attn.q_proj.weight", "voxtral") == "text_backbone"

    # moshi
    assert classify_audio_tensor_key("mimi.encoder.layers.0.conv.weight", "moshi") == "audio_encoder"
    assert classify_audio_tensor_key("depth_decoder.layers.0.self_attn.q_proj.weight", "moshi") == "audio_decoder"
    assert classify_audio_tensor_key("mimi.quantizer.rvq_first.vq.layers.0.codebook", "moshi") == "audio_decoder"
    assert classify_audio_tensor_key("decoder.layers.0.self_attn.q_proj.weight", "moshi") == "text_backbone"

    # qwen2_5_omni & qwen3_omni
    for omni_type in ("qwen2_5_omni", "qwen3_omni"):
        assert classify_audio_tensor_key("thinker.audio_tower.layers.0.self_attn.q_proj.weight", omni_type) == "audio_encoder"
        assert classify_audio_tensor_key("thinker.audio_tower.proj.weight", omni_type) == "projector"
        assert classify_audio_tensor_key("thinker.visual.blocks.0.attn.qkv.weight", omni_type) == "vision_encoder"
        assert classify_audio_tensor_key("talker.model.layers.0.self_attn.q_proj.weight", omni_type) == "audio_decoder"
        assert classify_audio_tensor_key("thinker.model.layers.0.self_attn.q_proj.weight", omni_type) == "text_backbone"
    assert classify_audio_tensor_key("code2wav.blocks.0.weight", "qwen3_omni") == "audio_decoder"

    grouped = split_audio_tensor_keys(
        [
            "thinker.audio_tower.layers.0.self_attn.q_proj.weight",
            "thinker.audio_tower.proj.weight",
            "thinker.visual.blocks.0.attn.qkv.weight",
            "talker.model.layers.0.self_attn.q_proj.weight",
            "thinker.model.layers.0.self_attn.q_proj.weight",
            "mystery.tensor",
        ],
        model_type="qwen3_omni",
    )
    assert grouped == {
        "audio_encoder": ["thinker.audio_tower.layers.0.self_attn.q_proj.weight"],
        "audio_decoder": ["talker.model.layers.0.self_attn.q_proj.weight"],
        "projector": ["thinker.audio_tower.proj.weight"],
        "ctc_head": [],
        "vision_encoder": ["thinker.visual.blocks.0.attn.qkv.weight"],
        "text_backbone": ["thinker.model.layers.0.self_attn.q_proj.weight"],
        "unknown": ["mystery.tensor"],
    }


def test_classify_audio_tensor_key_generic_fallback_and_errors() -> None:
    assert classify_audio_tensor_key("audio_tower.conv1.weight") == "audio_encoder"
    assert classify_audio_tensor_key("talker.layers.0.weight") == "audio_decoder"
    assert classify_audio_tensor_key("multi_modal_projector.linear.weight") == "projector"
    assert classify_audio_tensor_key("ctc_head.weight") == "ctc_head"
    assert classify_audio_tensor_key("visual.patch_embed.weight") == "vision_encoder"
    assert classify_audio_tensor_key("language_model.lm_head.weight") == "text_backbone"
    assert classify_audio_tensor_key("other.weight") == "unknown"
    assert classify_audio_tensor_key("") == "unknown"

    with pytest.raises(ValueError, match="unknown audio model_type"):
        classify_audio_tensor_key("encoder.weight", model_type="unknown_audio")


@pytest.mark.parametrize("model_type", AUDIO_TYPES)
def test_audio_tensor_map_and_gguf_metadata(model_type: str) -> None:
    hf, gguf = audio_tensor_map(model_type, 2)
    assert set(hf) == set(gguf)
    assert all("{i}" not in val for val in hf.values())
    assert all("{i}" not in val for val in gguf.values())

    meta = audio_gguf_metadata(model_type)
    spec = AUDIO_FAMILY_SPECS[model_type]
    assert meta["general.architecture"] == spec.gguf_arch
    assert meta[f"{spec.gguf_arch}.audio.frontend"] == spec.frontend_kind
    assert meta[f"{spec.gguf_arch}.audio.sample_rate"] == spec.default_sample_rate
    if spec.audio_codec is not None:
        assert meta[f"{spec.gguf_arch}.audio.codec"] == spec.audio_codec
        assert meta[f"{spec.gguf_arch}.audio.num_codebooks"] == spec.default_num_codebooks
        assert meta[f"{spec.gguf_arch}.audio.codebook_size"] == spec.default_codebook_size


def test_audio_tensor_map_rejects_bad_layer_index() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        audio_tensor_map("voxtral", -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        audio_tensor_map("voxtral", True)  # type: ignore[arg-type]
