"""T3074: Audio projector registry & pure-NumPy Conformer/Whisper-style feature
projection for LFM2.5-Audio, LFM3-Audio, LFM3-Omni, Qwen2.5-Omni, Ultravox,
and Phi-4 Audio, plus an Omni audio-token-to-waveform hook for ``engine.tts``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from numpy.typing import NDArray

from engine.audio_codecs import (
    AUDIO_CODECS,
    AudioCodecSpec,
    align_multiscale_tokens,
    decode_rvq_tokens,
    init_synthetic_codebooks,
    list_audio_codecs,
    resolve_audio_codec_spec,
    upsample_snac_tokens,
)
from engine.audio_projectors_codecs import (
    DiscreteAudioCodecProjector,
    OmniAudioDecodeResult,
    OmniAudioDecoderHook,
    concat_audio_text_embeddings,
    create_audio_codec_projector,
    decode_omni_audio_tokens,
    extract_audio_tokens,
    write_wav_pcm16,
)
from engine.audio_projectors_core import (
    SUPPORTED_SAMPLE_RATES,
    AudioFrontendParams,
    AudioProjectorConfig,
    BaseAudioProjector,
    ConformerAudioProjector,
    LfmAudioProjector,
    Phi4AudioProjector,
    Qwen25OmniAudioProjector,
    UltravoxAudioProjector,
    WhisperStyleAudioProjector,
    expected_projected_frames,
    init_projector_weights,
    preprocess_audio_features,
)

# --------------------------------------------------------------------------- #
# Audio Projector Registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AudioProjectorSpec:
    """Registry entry describing a supported Audio / Omni projector family."""

    name: str
    projector_cls: type[BaseAudioProjector]
    default_config: AudioProjectorConfig
    aliases: tuple[str, ...] = ()


AUDIO_PROJECTOR_REGISTRY: dict[str, AudioProjectorSpec] = {}
_PROJECTOR_ALIASES: dict[str, str] = {}


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def register_audio_projector(spec: AudioProjectorSpec) -> AudioProjectorSpec:
    """Register an audio projector spec and its lookup aliases."""
    canonical = _normalize_name(spec.name)
    AUDIO_PROJECTOR_REGISTRY[canonical] = spec
    _PROJECTOR_ALIASES[canonical] = canonical
    for alias in spec.aliases:
        _PROJECTOR_ALIASES[_normalize_name(alias)] = canonical
    return spec


def _register_builtin_projectors() -> None:
    register_audio_projector(
        AudioProjectorSpec(
            name="lfm2.5-audio",
            projector_cls=LfmAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="lfm2.5-audio",
                sample_rate=16_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=False,
            ),
            aliases=("lfm25-audio", "lfm2.5_audio", "liquid-lfm2.5-audio"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="lfm3-audio",
            projector_cls=LfmAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="lfm3-audio",
                sample_rate=24_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=False,
            ),
            aliases=("lfm3_audio", "liquid-lfm3-audio"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="lfm3-omni",
            projector_cls=LfmAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="lfm3-omni",
                sample_rate=24_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=True,
            ),
            aliases=("lfm3_omni", "liquid-lfm3-omni"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="qwen2.5-omni",
            projector_cls=Qwen25OmniAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="qwen2.5-omni",
                sample_rate=16_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                supports_omni_output=True,
                normalize_mel=True,
            ),
            aliases=("qwen25-omni", "qwen2.5_omni", "qwen-omni"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="ultravox",
            projector_cls=UltravoxAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="ultravox",
                sample_rate=16_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=8,
                supports_omni_output=False,
            ),
            aliases=("fixie-ultravox", "ultravox-v0.5"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="phi4-audio",
            projector_cls=Phi4AudioProjector,
            default_config=AudioProjectorConfig(
                model_type="phi4-audio",
                sample_rate=16_000,
                n_mels=80,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=3072,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=False,
            ),
            aliases=("phi-4-audio", "phi4_audio", "phi-4-multimodal-audio"),
        )
    )


_register_builtin_projectors()


def list_audio_projectors() -> tuple[str, ...]:
    """Return sorted canonical names of all registered audio projectors."""
    return tuple(sorted(AUDIO_PROJECTOR_REGISTRY.keys()))


def resolve_audio_projector_spec(name: str) -> AudioProjectorSpec:
    """Resolve a canonical name or alias to its ``AudioProjectorSpec``."""
    key = _normalize_name(name)
    canonical = _PROJECTOR_ALIASES.get(key)
    if canonical is None or canonical not in AUDIO_PROJECTOR_REGISTRY:
        supported = ", ".join(list_audio_projectors())
        raise KeyError(f"Unknown audio projector {name!r}. Supported: {supported}.")
    return AUDIO_PROJECTOR_REGISTRY[canonical]


def create_audio_projector(
    name: str,
    config: AudioProjectorConfig | None = None,
    weights: Mapping[str, NDArray[Any]] | None = None,
    *,
    seed: int = 0,
) -> BaseAudioProjector:
    """Instantiate a registered audio projector by name or alias."""
    spec = resolve_audio_projector_spec(name)
    eff_cfg = spec.default_config if config is None else config
    eff_weights = (
        init_projector_weights(eff_cfg, projector_cls=spec.projector_cls, seed=seed)
        if weights is None
        else weights
    )
    return spec.projector_cls(eff_cfg, eff_weights)


__all__ = (
    "AUDIO_CODECS",
    "AUDIO_PROJECTOR_REGISTRY",
    "SUPPORTED_SAMPLE_RATES",
    "AudioCodecSpec",
    "AudioFrontendParams",
    "AudioProjectorConfig",
    "AudioProjectorSpec",
    "BaseAudioProjector",
    "ConformerAudioProjector",
    "DiscreteAudioCodecProjector",
    "LfmAudioProjector",
    "OmniAudioDecodeResult",
    "OmniAudioDecoderHook",
    "Phi4AudioProjector",
    "Qwen25OmniAudioProjector",
    "UltravoxAudioProjector",
    "WhisperStyleAudioProjector",
    "align_multiscale_tokens",
    "concat_audio_text_embeddings",
    "create_audio_codec_projector",
    "create_audio_projector",
    "decode_omni_audio_tokens",
    "decode_rvq_tokens",
    "expected_projected_frames",
    "extract_audio_tokens",
    "init_projector_weights",
    "init_synthetic_codebooks",
    "list_audio_codecs",
    "list_audio_projectors",
    "preprocess_audio_features",
    "register_audio_projector",
    "resolve_audio_codec_spec",
    "resolve_audio_projector_spec",
    "upsample_snac_tokens",
    "write_wav_pcm16",
)
