"""T3106: Audio, ASR, Speech-LLM, and Omni model conversion family definitions.

Covers 8 audio/speech conversion families (with `WHISPER` defined in `convert.families.whisper`):
- `whisper` (Whisper, `WhisperForConditionalGeneration`, GGUF `"whisper"`): Log-Mel encoder-decoder ASR.
- `wav2vec2` (Wav2Vec2, `Wav2Vec2ForCTC`, GGUF `"wav2vec2"`): Raw waveform CNN + Transformer CTC ASR.
- `hubert` (HuBERT, `HubertForCTC`, GGUF `"hubert"`): Self-supervised raw waveform CNN + Transformer CTC ASR.
- `parakeet` (Parakeet, `ParakeetForCTC`, GGUF `"parakeet"`): NVIDIA FastConformer log-Mel CTC/TDT ASR.
- `voxtral` (Voxtral, `VoxtralForConditionalGeneration`, GGUF `"voxtral"`): Whisper-style audio tower + Mistral LLM.
- `moshi` (Moshi, `MoshiForConditionalGeneration`, GGUF `"moshi"`): Full-duplex Speech-LLM + Mimi 24 kHz RVQ codec.
- `qwen2_5_omni` (Qwen2.5-Omni, `Qwen2_5OmniForConditionalGeneration`, GGUF `"qwen2_5_omni"`): Thinker-Talker Omni LLM.
- `qwen3_omni` (Qwen3-Omni, `Qwen3OmniMoeForConditionalGeneration`, GGUF `"qwen3_omni"`): Qwen3 Thinker-Talker Omni LLM.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from convert.families.family import Family, refuse
from convert.families.llama import LLAMA
from convert.families.whisper import WHISPER

AudioTensorKind = Literal[
    "audio_encoder",
    "audio_decoder",
    "projector",
    "ctc_head",
    "vision_encoder",
    "text_backbone",
    "unknown",
]

DEFAULT_AUDIO_SAMPLE_RATE: Final[int] = 16_000
DEFAULT_AUDIO_N_FFT: Final[int] = 400
DEFAULT_AUDIO_HOP_LENGTH: Final[int] = 160
DEFAULT_AUDIO_NUM_MEL_BINS: Final[int] = 80

SUPPORTED_AUDIO_FRONTENDS: Final[tuple[str, ...]] = (
    "log_mel",
    "raw_waveform_cnn",
    "neural_codec",
)
SUPPORTED_AUDIO_ARCH_KINDS: Final[tuple[str, ...]] = (
    "encoder_decoder_asr",
    "ctc_waveform_encoder",
    "fastconformer_asr",
    "speech_llm",
    "duplex_speech_llm",
    "omni_thinker_talker",
)

# Shared fallback prefix tuples when `model_type` is omitted in `classify_audio_tensor_key`.
_DEFAULT_PROJECTOR_PREFIXES: Final[tuple[str, ...]] = (
    "multi_modal_projector.",
    "audio_projector.",
    "thinker.audio_tower.proj.",
    "wav2vec2.feature_projection.",
    "hubert.feature_projection.",
    "feature_projection.",
    "projector.",
)
_DEFAULT_VISION_ENCODER_PREFIXES: Final[tuple[str, ...]] = (
    "thinker.visual.",
    "visual.",
    "vision_tower.",
    "vision_encoder.",
)
_DEFAULT_AUDIO_DECODER_PREFIXES: Final[tuple[str, ...]] = (
    "talker.",
    "token2wav.",
    "code2wav.",
    "depth_decoder.",
    "depformer.",
    "mimi.decoder.",
    "mimi.decoder_transformer.",
    "mimi.quantizer.",
    "audio_head.",
)
_DEFAULT_CTC_HEAD_PREFIXES: Final[tuple[str, ...]] = (
    "ctc_head.",
    "ctc_decoder.",
    "joint.",
)
_DEFAULT_AUDIO_ENCODER_PREFIXES: Final[tuple[str, ...]] = (
    "thinker.audio_tower.",
    "audio_tower.",
    "audio_encoder.",
    "mimi.encoder.",
    "mimi.encoder_transformer.",
    "wav2vec2.feature_extractor.",
    "wav2vec2.encoder.",
    "wav2vec2.masked_spec_embed",
    "hubert.feature_extractor.",
    "hubert.encoder.",
    "hubert.masked_spec_embed",
    "feature_extractor.",
    "preprocessor.",
    "conformer.",
    "fastconformer.",
    "model.encoder.",
    "encoder.",
)
_DEFAULT_TEXT_BACKBONE_PREFIXES: Final[tuple[str, ...]] = (
    "thinker.model.",
    "thinker.lm_head.",
    "language_model.",
    "model.decoder.",
    "decoder.",
    "model.embed_tokens.",
    "model.layers.",
    "model.norm.",
    "text_emb.",
    "text_linear.",
    "proj_out.",
    "lm_head.",
)

_NESTED_AUDIO_CONFIG_KEYS: Final[tuple[str, ...]] = (
    "audio_config",
    "audio_encoder_config",
    "thinker_config",
)


@dataclass(frozen=True)
class AudioFamilySpec:
    """Safetensors/GGUF mapping specification for an audio/ASR/Speech-LLM/Omni conversion family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    architecture_kind: str
    frontend_kind: str
    audio_codec: str | None
    default_sample_rate: int
    default_n_fft: int
    default_hop_length: int
    default_num_mel_bins: int
    default_num_codebooks: int
    default_codebook_size: int
    has_audio_encoder: bool
    has_audio_decoder: bool
    has_text_decoder: bool
    has_projector: bool
    has_ctc_head: bool
    has_vision_encoder: bool
    audio_encoder_prefixes: tuple[str, ...]
    audio_decoder_prefixes: tuple[str, ...] = ()
    projector_prefixes: tuple[str, ...] = ()
    ctc_head_prefixes: tuple[str, ...] = ()
    vision_encoder_prefixes: tuple[str, ...] = ()
    text_backbone_prefixes: tuple[str, ...] = ()
    hf_tensors: Mapping[str, str] = field(default_factory=dict)
    gguf_tensors: Mapping[str, str] = field(default_factory=dict)
    gguf_metadata_keys: Mapping[str, Any] = field(default_factory=dict)


def _speech_llm_hf_map(
    audio_prefix: str = "audio_tower.layers.{i}.",
    text_prefix: str = "language_model.model.layers.{i}.",
    projector_key: str = "multi_modal_projector.linear_1.weight",
) -> dict[str, str]:
    return {
        "audio_q_proj": f"{audio_prefix}self_attn.q_proj.weight",
        "audio_k_proj": f"{audio_prefix}self_attn.k_proj.weight",
        "audio_v_proj": f"{audio_prefix}self_attn.v_proj.weight",
        "audio_o_proj": f"{audio_prefix}self_attn.out_proj.weight",
        "audio_projector": projector_key,
        "attn_norm": f"{text_prefix}input_layernorm.weight",
        "q_proj": f"{text_prefix}self_attn.q_proj.weight",
        "k_proj": f"{text_prefix}self_attn.k_proj.weight",
        "v_proj": f"{text_prefix}self_attn.v_proj.weight",
        "o_proj": f"{text_prefix}self_attn.o_proj.weight",
    }


def _speech_llm_gguf_map() -> dict[str, str]:
    return {
        "audio_q_proj": "a.blk.{i}.attn_q.weight",
        "audio_k_proj": "a.blk.{i}.attn_k.weight",
        "audio_v_proj": "a.blk.{i}.attn_v.weight",
        "audio_o_proj": "a.blk.{i}.attn_output.weight",
        "audio_projector": "a.mm.0.weight",
        "attn_norm": "blk.{i}.attn_norm.weight",
        "q_proj": "blk.{i}.attn_q.weight",
        "k_proj": "blk.{i}.attn_k.weight",
        "v_proj": "blk.{i}.attn_v.weight",
        "o_proj": "blk.{i}.attn_output.weight",
    }


def _ctc_encoder_hf_map(root: str) -> dict[str, str]:
    layer = f"{root}.encoder.layers.{{i}}."
    return {
        "conv_stem": f"{root}.feature_extractor.conv_layers.0.conv.weight",
        "feature_proj": f"{root}.feature_projection.projection.weight",
        "q_proj": f"{layer}attention.q_proj.weight",
        "k_proj": f"{layer}attention.k_proj.weight",
        "v_proj": f"{layer}attention.v_proj.weight",
        "o_proj": f"{layer}attention.out_proj.weight",
        "ctc_head": "lm_head.weight",
    }


def _ctc_encoder_gguf_map() -> dict[str, str]:
    return {
        "conv_stem": "a.conv0.weight",
        "feature_proj": "a.proj.weight",
        "q_proj": "a.blk.{i}.attn_q.weight",
        "k_proj": "a.blk.{i}.attn_k.weight",
        "v_proj": "a.blk.{i}.attn_v.weight",
        "o_proj": "a.blk.{i}.attn_output.weight",
        "ctc_head": "a.ctc_head.weight",
    }


AUDIO_FAMILY_SPECS: Final[dict[str, AudioFamilySpec]] = {
    "whisper": AudioFamilySpec(
        model_type="whisper",
        title="Whisper",
        hf_architecture="WhisperForConditionalGeneration",
        gguf_arch="whisper",
        architecture_kind="encoder_decoder_asr",
        frontend_kind="log_mel",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=400,
        default_hop_length=160,
        default_num_mel_bins=80,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=False,
        has_text_decoder=True,
        has_projector=False,
        has_ctc_head=False,
        has_vision_encoder=False,
        audio_encoder_prefixes=("model.encoder.", "encoder."),
        text_backbone_prefixes=("model.decoder.", "decoder.", "proj_out.", "lm_head."),
        hf_tensors={
            "conv1": "model.encoder.conv1.weight",
            "conv2": "model.encoder.conv2.weight",
            "enc_q_proj": "model.encoder.layers.{i}.self_attn.q_proj.weight",
            "enc_k_proj": "model.encoder.layers.{i}.self_attn.k_proj.weight",
            "enc_v_proj": "model.encoder.layers.{i}.self_attn.v_proj.weight",
            "enc_o_proj": "model.encoder.layers.{i}.self_attn.out_proj.weight",
            "dec_embed": "model.decoder.embed_tokens.weight",
            "dec_q_proj": "model.decoder.layers.{i}.self_attn.q_proj.weight",
            "dec_cross_q_proj": "model.decoder.layers.{i}.encoder_attn.q_proj.weight",
            "lm_head": "proj_out.weight",
        },
        gguf_tensors={
            "conv1": "a.conv1.weight",
            "conv2": "a.conv2.weight",
            "enc_q_proj": "a.blk.{i}.attn_q.weight",
            "enc_k_proj": "a.blk.{i}.attn_k.weight",
            "enc_v_proj": "a.blk.{i}.attn_v.weight",
            "enc_o_proj": "a.blk.{i}.attn_output.weight",
            "dec_embed": "token_embd.weight",
            "dec_q_proj": "blk.{i}.attn_q.weight",
            "dec_cross_q_proj": "blk.{i}.cross_attn_q.weight",
            "lm_head": "output.weight",
        },
        gguf_metadata_keys={
            "audio.pipeline": "encoder_decoder_asr",
            "audio.frontend": "log_mel",
        },
    ),
    "wav2vec2": AudioFamilySpec(
        model_type="wav2vec2",
        title="Wav2Vec2",
        hf_architecture="Wav2Vec2ForCTC",
        gguf_arch="wav2vec2",
        architecture_kind="ctc_waveform_encoder",
        frontend_kind="raw_waveform_cnn",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=400,
        default_hop_length=320,
        default_num_mel_bins=0,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=False,
        has_text_decoder=False,
        has_projector=True,
        has_ctc_head=True,
        has_vision_encoder=False,
        audio_encoder_prefixes=(
            "wav2vec2.feature_extractor.",
            "wav2vec2.encoder.",
            "wav2vec2.masked_spec_embed",
            "feature_extractor.",
            "encoder.",
        ),
        projector_prefixes=("wav2vec2.feature_projection.", "feature_projection.", "projector."),
        ctc_head_prefixes=("lm_head.", "ctc_head."),
        hf_tensors=_ctc_encoder_hf_map("wav2vec2"),
        gguf_tensors=_ctc_encoder_gguf_map(),
        gguf_metadata_keys={
            "audio.pipeline": "ctc_waveform_encoder",
            "audio.frontend": "raw_waveform_cnn",
        },
    ),
    "hubert": AudioFamilySpec(
        model_type="hubert",
        title="HuBERT",
        hf_architecture="HubertForCTC",
        gguf_arch="hubert",
        architecture_kind="ctc_waveform_encoder",
        frontend_kind="raw_waveform_cnn",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=400,
        default_hop_length=320,
        default_num_mel_bins=0,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=False,
        has_text_decoder=False,
        has_projector=True,
        has_ctc_head=True,
        has_vision_encoder=False,
        audio_encoder_prefixes=(
            "hubert.feature_extractor.",
            "hubert.encoder.",
            "hubert.masked_spec_embed",
            "feature_extractor.",
            "encoder.",
        ),
        projector_prefixes=("hubert.feature_projection.", "feature_projection.", "projector."),
        ctc_head_prefixes=("lm_head.", "ctc_head."),
        hf_tensors=_ctc_encoder_hf_map("hubert"),
        gguf_tensors=_ctc_encoder_gguf_map(),
        gguf_metadata_keys={
            "audio.pipeline": "ctc_waveform_encoder",
            "audio.frontend": "raw_waveform_cnn",
        },
    ),
    "parakeet": AudioFamilySpec(
        model_type="parakeet",
        title="Parakeet",
        hf_architecture="ParakeetForCTC",
        gguf_arch="parakeet",
        architecture_kind="fastconformer_asr",
        frontend_kind="log_mel",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=512,
        default_hop_length=160,
        default_num_mel_bins=80,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=False,
        has_text_decoder=False,
        has_projector=False,
        has_ctc_head=True,
        has_vision_encoder=False,
        audio_encoder_prefixes=("preprocessor.", "encoder.", "conformer.", "fastconformer."),
        ctc_head_prefixes=("decoder.", "ctc_decoder.", "joint.", "lm_head."),
        hf_tensors={
            "subsampling": "encoder.pre_encode.conv.0.weight",
            "q_proj": "encoder.layers.{i}.self_attn.linear_q.weight",
            "k_proj": "encoder.layers.{i}.self_attn.linear_k.weight",
            "v_proj": "encoder.layers.{i}.self_attn.linear_v.weight",
            "o_proj": "encoder.layers.{i}.self_attn.linear_out.weight",
            "conv_dw": "encoder.layers.{i}.conv.depthwise_conv.weight",
            "ctc_head": "decoder.decoder_layers.0.weight",
        },
        gguf_tensors={
            "subsampling": "a.subsampling.conv0.weight",
            "q_proj": "a.blk.{i}.attn_q.weight",
            "k_proj": "a.blk.{i}.attn_k.weight",
            "v_proj": "a.blk.{i}.attn_v.weight",
            "o_proj": "a.blk.{i}.attn_output.weight",
            "conv_dw": "a.blk.{i}.conformer_dw.weight",
            "ctc_head": "a.ctc_head.weight",
        },
        gguf_metadata_keys={
            "audio.pipeline": "fastconformer_asr",
            "audio.frontend": "log_mel",
            "audio.subsampling_factor": 8,
        },
    ),
    "voxtral": AudioFamilySpec(
        model_type="voxtral",
        title="Voxtral",
        hf_architecture="VoxtralForConditionalGeneration",
        gguf_arch="voxtral",
        architecture_kind="speech_llm",
        frontend_kind="log_mel",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=400,
        default_hop_length=160,
        default_num_mel_bins=128,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=False,
        has_text_decoder=True,
        has_projector=True,
        has_ctc_head=False,
        has_vision_encoder=False,
        audio_encoder_prefixes=("audio_tower.", "audio_encoder."),
        projector_prefixes=("multi_modal_projector.", "audio_projector."),
        text_backbone_prefixes=("language_model.", "model.layers.", "model.embed_tokens.", "model.norm.", "lm_head."),
        hf_tensors=_speech_llm_hf_map(
            audio_prefix="audio_tower.layers.{i}.",
            text_prefix="language_model.model.layers.{i}.",
            projector_key="multi_modal_projector.linear_1.weight",
        ),
        gguf_tensors=_speech_llm_gguf_map(),
        gguf_metadata_keys={
            "audio.pipeline": "speech_llm",
            "audio.frontend": "log_mel",
            "audio.text_backbone": "mistral",
        },
    ),
    "moshi": AudioFamilySpec(
        model_type="moshi",
        title="Moshi",
        hf_architecture="MoshiForConditionalGeneration",
        gguf_arch="moshi",
        architecture_kind="duplex_speech_llm",
        frontend_kind="neural_codec",
        audio_codec="mimi",
        default_sample_rate=24_000,
        default_n_fft=1024,
        default_hop_length=1920,
        default_num_mel_bins=0,
        default_num_codebooks=8,
        default_codebook_size=2048,
        has_audio_encoder=True,
        has_audio_decoder=True,
        has_text_decoder=True,
        has_projector=False,
        has_ctc_head=False,
        has_vision_encoder=False,
        audio_encoder_prefixes=("audio_encoder.", "mimi.encoder.", "mimi.encoder_transformer."),
        audio_decoder_prefixes=(
            "depth_decoder.",
            "depformer.",
            "mimi.decoder.",
            "mimi.decoder_transformer.",
            "mimi.quantizer.",
            "audio_head.",
        ),
        text_backbone_prefixes=("decoder.", "transformer.", "model.layers.", "text_emb.", "text_linear.", "lm_head."),
        hf_tensors={
            "codec_enc": "mimi.encoder.layers.0.conv.weight",
            "codec_dec": "mimi.decoder.layers.0.conv.weight",
            "depth_q_proj": "depth_decoder.layers.{i}.self_attn.q_proj.weight",
            "attn_norm": "decoder.layers.{i}.input_layernorm.weight",
            "q_proj": "decoder.layers.{i}.self_attn.q_proj.weight",
            "k_proj": "decoder.layers.{i}.self_attn.k_proj.weight",
            "v_proj": "decoder.layers.{i}.self_attn.v_proj.weight",
            "o_proj": "decoder.layers.{i}.self_attn.o_proj.weight",
            "text_head": "lm_head.weight",
        },
        gguf_tensors={
            "codec_enc": "a.codec.enc.conv0.weight",
            "codec_dec": "a.codec.dec.conv0.weight",
            "depth_q_proj": "a.depth.blk.{i}.attn_q.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "q_proj": "blk.{i}.attn_q.weight",
            "k_proj": "blk.{i}.attn_k.weight",
            "v_proj": "blk.{i}.attn_v.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "text_head": "output.weight",
        },
        gguf_metadata_keys={
            "audio.pipeline": "duplex_speech_llm",
            "audio.frontend": "neural_codec",
            "audio.codec": "mimi",
            "audio.full_duplex": True,
        },
    ),
    "qwen2_5_omni": AudioFamilySpec(
        model_type="qwen2_5_omni",
        title="Qwen2.5-Omni",
        hf_architecture="Qwen2_5OmniForConditionalGeneration",
        gguf_arch="qwen2_5_omni",
        architecture_kind="omni_thinker_talker",
        frontend_kind="log_mel",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=400,
        default_hop_length=160,
        default_num_mel_bins=128,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=True,
        has_text_decoder=True,
        has_projector=True,
        has_ctc_head=False,
        has_vision_encoder=True,
        audio_encoder_prefixes=("thinker.audio_tower.", "audio_tower."),
        vision_encoder_prefixes=("thinker.visual.", "visual."),
        audio_decoder_prefixes=("talker.", "token2wav."),
        projector_prefixes=("thinker.audio_tower.proj.", "audio_projector.", "multi_modal_projector."),
        text_backbone_prefixes=(
            "thinker.model.",
            "thinker.lm_head.",
            "model.layers.",
            "model.embed_tokens.",
            "model.norm.",
            "lm_head.",
        ),
        hf_tensors=_speech_llm_hf_map(
            audio_prefix="thinker.audio_tower.layers.{i}.",
            text_prefix="thinker.model.layers.{i}.",
            projector_key="thinker.audio_tower.proj.weight",
        ),
        gguf_tensors=_speech_llm_gguf_map(),
        gguf_metadata_keys={
            "audio.pipeline": "omni_thinker_talker",
            "audio.frontend": "log_mel",
            "audio.text_backbone": "qwen2",
            "audio.has_talker": True,
        },
    ),
    "qwen3_omni": AudioFamilySpec(
        model_type="qwen3_omni",
        title="Qwen3-Omni",
        hf_architecture="Qwen3OmniMoeForConditionalGeneration",
        gguf_arch="qwen3_omni",
        architecture_kind="omni_thinker_talker",
        frontend_kind="log_mel",
        audio_codec=None,
        default_sample_rate=DEFAULT_AUDIO_SAMPLE_RATE,
        default_n_fft=400,
        default_hop_length=160,
        default_num_mel_bins=128,
        default_num_codebooks=0,
        default_codebook_size=0,
        has_audio_encoder=True,
        has_audio_decoder=True,
        has_text_decoder=True,
        has_projector=True,
        has_ctc_head=False,
        has_vision_encoder=True,
        audio_encoder_prefixes=("thinker.audio_tower.", "audio_tower."),
        vision_encoder_prefixes=("thinker.visual.", "visual."),
        audio_decoder_prefixes=("talker.", "code2wav.", "token2wav."),
        projector_prefixes=("thinker.audio_tower.proj.", "audio_projector.", "multi_modal_projector."),
        text_backbone_prefixes=(
            "thinker.model.",
            "thinker.lm_head.",
            "model.layers.",
            "model.embed_tokens.",
            "model.norm.",
            "lm_head.",
        ),
        hf_tensors=_speech_llm_hf_map(
            audio_prefix="thinker.audio_tower.layers.{i}.",
            text_prefix="thinker.model.layers.{i}.",
            projector_key="thinker.audio_tower.proj.weight",
        ),
        gguf_tensors=_speech_llm_gguf_map(),
        gguf_metadata_keys={
            "audio.pipeline": "omni_thinker_talker",
            "audio.frontend": "log_mel",
            "audio.text_backbone": "qwen3",
            "audio.has_talker": True,
        },
    ),
}

# Family registry records (each carries its own GGUF architecture name, matching tts_models.py / vision.py).
WAV2VEC2: Final[Family] = LLAMA._replace(title="Wav2Vec2", gguf="wav2vec2")
HUBERT: Final[Family] = LLAMA._replace(title="HuBERT", gguf="hubert")
PARAKEET: Final[Family] = LLAMA._replace(title="Parakeet", gguf="parakeet")
VOXTRAL: Final[Family] = LLAMA._replace(title="Voxtral", gguf="voxtral")
MOSHI: Final[Family] = LLAMA._replace(title="Moshi", gguf="moshi")
QWEN2_5_OMNI: Final[Family] = LLAMA._replace(title="Qwen2.5-Omni", gguf="qwen2_5_omni")
QWEN3_OMNI: Final[Family] = LLAMA._replace(title="Qwen3-Omni", gguf="qwen3_omni")


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _require_nonneg_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        refuse(f"{model_type} requires non-negative integer {name}, got {value!r}")
    return value


def _lookup_first(
    configs: tuple[Mapping[str, Any], ...],
    keys: tuple[str, ...],
    default: Any = None,
) -> Any:
    for cfg in configs:
        for key in keys:
            if key in cfg and cfg[key] is not None:
                return cfg[key]
    return default


def _nested_audio_configs(config: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Collect nested audio/thinker config dicts in priority order, followed by the top-level config."""
    out: list[Mapping[str, Any]] = []
    for key in _NESTED_AUDIO_CONFIG_KEYS:
        nested = config.get(key)
        if isinstance(nested, Mapping):
            inner_audio = nested.get("audio_config")
            if isinstance(inner_audio, Mapping):
                out.append(inner_audio)
            out.append(nested)
    out.append(config)
    return tuple(out)


def classify_audio_tensor_key(key: str, model_type: str | None = None) -> AudioTensorKind:
    """Classify an audio/ASR/Speech-LLM/Omni checkpoint tensor key by component."""
    if not isinstance(key, str) or not key:
        return "unknown"
    if model_type is not None:
        spec = AUDIO_FAMILY_SPECS.get(model_type)
        if spec is None:
            refuse(f"unknown audio model_type {model_type!r}; expected one of {sorted(AUDIO_FAMILY_SPECS)}")
        # Check projector before audio_encoder so specific prefixes like `thinker.audio_tower.proj.` win.
        if spec.projector_prefixes and key.startswith(spec.projector_prefixes):
            return "projector"
        if spec.vision_encoder_prefixes and key.startswith(spec.vision_encoder_prefixes):
            return "vision_encoder"
        if spec.audio_decoder_prefixes and key.startswith(spec.audio_decoder_prefixes):
            return "audio_decoder"
        if spec.ctc_head_prefixes and key.startswith(spec.ctc_head_prefixes):
            return "ctc_head"
        if spec.audio_encoder_prefixes and key.startswith(spec.audio_encoder_prefixes):
            return "audio_encoder"
        if spec.text_backbone_prefixes and key.startswith(spec.text_backbone_prefixes):
            return "text_backbone"
        return "unknown"

    if key.startswith(_DEFAULT_PROJECTOR_PREFIXES):
        return "projector"
    if key.startswith(_DEFAULT_VISION_ENCODER_PREFIXES):
        return "vision_encoder"
    if key.startswith(_DEFAULT_AUDIO_DECODER_PREFIXES):
        return "audio_decoder"
    if key.startswith(_DEFAULT_CTC_HEAD_PREFIXES):
        return "ctc_head"
    if key.startswith(_DEFAULT_AUDIO_ENCODER_PREFIXES):
        return "audio_encoder"
    if key.startswith(_DEFAULT_TEXT_BACKBONE_PREFIXES):
        return "text_backbone"
    return "unknown"


def split_audio_tensor_keys(
    keys: Iterable[str],
    model_type: str | None = None,
) -> dict[AudioTensorKind, list[str]]:
    """Partition audio/Speech-LLM tensor keys into component groups."""
    grouped: dict[AudioTensorKind, list[str]] = {
        "audio_encoder": [],
        "audio_decoder": [],
        "projector": [],
        "ctc_head": [],
        "vision_encoder": [],
        "text_backbone": [],
        "unknown": [],
    }
    for key in keys:
        grouped[classify_audio_tensor_key(key, model_type=model_type)].append(key)
    return grouped


def normalize_audio_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize an audio/ASR/Speech-LLM/Omni `config.json` with frontend and GGUF metadata."""
    if not isinstance(config, Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")
    raw_type = config.get("model_type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        refuse("audio config.json is missing a valid model_type")
    model_type = raw_type.strip().lower()
    spec = AUDIO_FAMILY_SPECS.get(model_type)
    if spec is None:
        refuse(f"unknown audio model_type {model_type!r}; expected one of {sorted(AUDIO_FAMILY_SPECS)}")

    sources = _nested_audio_configs(config)
    sample_rate = _require_pos_int(
        _lookup_first(sources, ("sample_rate", "sampling_rate"), spec.default_sample_rate),
        "sample_rate",
        model_type,
    )
    n_fft = _require_pos_int(
        _lookup_first(sources, ("n_fft",), spec.default_n_fft),
        "n_fft",
        model_type,
    )
    hop_length = _require_pos_int(
        _lookup_first(sources, ("hop_length", "hop_size"), spec.default_hop_length),
        "hop_length",
        model_type,
    )
    num_mel_bins = _require_nonneg_int(
        _lookup_first(sources, ("num_mel_bins", "n_mels", "n_mel_channels", "features"), spec.default_num_mel_bins),
        "num_mel_bins",
        model_type,
    )
    if spec.frontend_kind == "log_mel" and num_mel_bins <= 0:
        refuse(f"{model_type} uses a log-Mel frontend and requires positive num_mel_bins (got {num_mel_bins})")

    num_codebooks = _require_nonneg_int(
        _lookup_first(sources, ("num_codebooks", "n_q", "audio_codebooks"), spec.default_num_codebooks),
        "num_codebooks",
        model_type,
    )
    codebook_size = _require_nonneg_int(
        _lookup_first(sources, ("codebook_size", "audio_vocab_size"), spec.default_codebook_size),
        "codebook_size",
        model_type,
    )
    if spec.audio_codec is not None and (num_codebooks <= 0 or codebook_size <= 0):
        refuse(
            f"{model_type} uses neural audio codec {spec.audio_codec!r} and requires positive "
            f"num_codebooks and codebook_size (got num_codebooks={num_codebooks}, codebook_size={codebook_size})"
        )

    frontend_meta: dict[str, Any] = {
        "kind": spec.frontend_kind,
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "num_mel_bins": num_mel_bins,
        "audio_codec": spec.audio_codec,
    }
    codec_meta: dict[str, Any] = {
        "audio_codec": spec.audio_codec,
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
    }
    components_meta: dict[str, bool] = {
        "audio_encoder": spec.has_audio_encoder,
        "audio_decoder": spec.has_audio_decoder,
        "text_decoder": spec.has_text_decoder,
        "projector": spec.has_projector,
        "ctc_head": spec.has_ctc_head,
        "vision_encoder": spec.has_vision_encoder,
    }

    gguf_meta = audio_gguf_metadata(
        model_type,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        num_mel_bins=num_mel_bins,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
    )

    return {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "architecture_kind": spec.architecture_kind,
        "frontend_kind": spec.frontend_kind,
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "num_mel_bins": num_mel_bins,
        "audio_codec": spec.audio_codec,
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "has_audio_encoder": spec.has_audio_encoder,
        "has_audio_decoder": spec.has_audio_decoder,
        "has_text_decoder": spec.has_text_decoder,
        "has_projector": spec.has_projector,
        "has_ctc_head": spec.has_ctc_head,
        "has_vision_encoder": spec.has_vision_encoder,
        "frontend": frontend_meta,
        "codec": codec_meta,
        "components": components_meta,
        "gguf_metadata": gguf_meta,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }


def audio_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    spec = AUDIO_FAMILY_SPECS.get(model_type)
    if spec is None:
        refuse(f"unknown audio model_type {model_type!r}; expected one of {sorted(AUDIO_FAMILY_SPECS)}")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


def audio_gguf_metadata(
    model_type: str,
    *,
    sample_rate: int | None = None,
    n_fft: int | None = None,
    hop_length: int | None = None,
    num_mel_bins: int | None = None,
    num_codebooks: int | None = None,
    codebook_size: int | None = None,
) -> dict[str, Any]:
    """Return GGUF conversion metadata hints for an audio/ASR/Speech-LLM/Omni family."""
    spec = AUDIO_FAMILY_SPECS.get(model_type)
    if spec is None:
        refuse(f"unknown audio model_type {model_type!r}; expected one of {sorted(AUDIO_FAMILY_SPECS)}")
    sr = spec.default_sample_rate if sample_rate is None else sample_rate
    fft = spec.default_n_fft if n_fft is None else n_fft
    hop = spec.default_hop_length if hop_length is None else hop_length
    mels = spec.default_num_mel_bins if num_mel_bins is None else num_mel_bins
    n_cb = spec.default_num_codebooks if num_codebooks is None else num_codebooks
    cb_size = spec.default_codebook_size if codebook_size is None else codebook_size

    meta: dict[str, Any] = {
        "general.architecture": spec.gguf_arch,
        f"{spec.gguf_arch}.audio.sample_rate": sr,
        f"{spec.gguf_arch}.audio.n_fft": fft,
        f"{spec.gguf_arch}.audio.hop_length": hop,
        f"{spec.gguf_arch}.audio.num_mel_bins": mels,
        f"{spec.gguf_arch}.audio.frontend": spec.frontend_kind,
        f"{spec.gguf_arch}.audio.has_encoder": spec.has_audio_encoder,
        f"{spec.gguf_arch}.audio.has_decoder": spec.has_audio_decoder,
        f"{spec.gguf_arch}.audio.has_text_decoder": spec.has_text_decoder,
        f"{spec.gguf_arch}.audio.has_ctc_head": spec.has_ctc_head,
        f"{spec.gguf_arch}.audio.has_vision_encoder": spec.has_vision_encoder,
    }
    if spec.audio_codec is not None:
        meta[f"{spec.gguf_arch}.audio.codec"] = spec.audio_codec
        meta[f"{spec.gguf_arch}.audio.num_codebooks"] = n_cb
        meta[f"{spec.gguf_arch}.audio.codebook_size"] = cb_size
    meta.update(spec.gguf_metadata_keys)
    return meta


__all__ = [
    "AUDIO_FAMILY_SPECS",
    "AudioFamilySpec",
    "AudioTensorKind",
    "DEFAULT_AUDIO_HOP_LENGTH",
    "DEFAULT_AUDIO_NUM_MEL_BINS",
    "DEFAULT_AUDIO_N_FFT",
    "DEFAULT_AUDIO_SAMPLE_RATE",
    "HUBERT",
    "MOSHI",
    "PARAKEET",
    "QWEN2_5_OMNI",
    "QWEN3_OMNI",
    "SUPPORTED_AUDIO_ARCH_KINDS",
    "SUPPORTED_AUDIO_FRONTENDS",
    "VOXTRAL",
    "WAV2VEC2",
    "WHISPER",
    "audio_gguf_metadata",
    "audio_tensor_map",
    "classify_audio_tensor_key",
    "normalize_audio_config",
    "split_audio_tensor_keys",
]
