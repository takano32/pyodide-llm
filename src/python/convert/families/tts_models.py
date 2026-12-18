"""T3107: Text-to-Speech (TTS) model conversion family definitions.

Covers 5 TTS architectures:
- `kokoro` (Kokoro, `KokoroForTTS`, GGUF `"kokoro"`): StyleTTS2 / PLBERT text encoder + iSTFTNet vocoder.
- `orpheus` (Orpheus, `OrpheusForCausalLM`, GGUF `"orpheus"`): Llama-style acoustic token LM + SNAC 24 kHz codec.
- `chatterbox` (Chatterbox, `ChatterboxForTTS`, GGUF `"chatterbox"`): T3 acoustic LM + S3Gen/HiFT vocoder + voice encoder.
- `bark` (Bark, `BarkModel`, GGUF `"bark"`): Multi-stage semantic/coarse/fine GPT + EnCodec 24 kHz codec.
- `f5_tts` (F5-TTS, `F5TTSModel`, GGUF `"f5_tts"`): DiT flow-matching mel generator + Vocos ISTFT vocoder.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from convert.families.family import Family, refuse
from convert.families.llama import LLAMA

TTSTensorKind = Literal["vocoder", "acoustic", "text_encoder", "speaker_encoder", "unknown"]

DEFAULT_TTS_SAMPLE_RATE: Final[int] = 24_000
DEFAULT_TTS_N_FFT: Final[int] = 1024
DEFAULT_TTS_HOP_LENGTH: Final[int] = 256
DEFAULT_TTS_NUM_MEL_BINS: Final[int] = 80

SUPPORTED_VOCODERS: Final[tuple[str, ...]] = ("istftnet", "snac", "hift", "encodec", "vocos")
SUPPORTED_TTS_ARCH_KINDS: Final[tuple[str, ...]] = (
    "styletts2_istft",
    "codec_lm",
    "flow_matching_lm",
    "multistage_codec_lm",
    "flow_matching_dit",
)

# Shared fallback prefix tuples when `model_type` is omitted in `classify_tts_tensor_key`.
_DEFAULT_VOCODER_PREFIXES: Final[tuple[str, ...]] = (
    "decoder.generator.",
    "decoder.decode.",
    "vocoder.",
    "vocos.",
    "istft.",
    "s3gen.mel2wav.",
    "s3gen.hift.",
    "hift.",
    "codec_model.decoder.",
    "snac.",
    "encodec.",
    "model.vocoder.",
)
_DEFAULT_SPEAKER_ENCODER_PREFIXES: Final[tuple[str, ...]] = (
    "ve.",
    "voice_encoder.",
    "speaker_encoder.",
    "speaker_embed",
    "ref_enc.",
    "s3gen.speaker_encoder.",
)
_DEFAULT_ACOUSTIC_PREFIXES: Final[tuple[str, ...]] = (
    "t3.",
    "s3gen.flow.",
    "acoustic.",
    "coarse_acoustics.",
    "fine_acoustics.",
    "semantic.",
    "semantic_to_coarse.",
    "coarse_to_fine.",
    "speech_emb.",
    "speech_head.",
    "audio_embed.",
    "audio_head.",
    "dit.",
    "transformer.",
    "flow_matching.",
    "duration_predictor.",
    "predictor.",
    "prosody.",
    "codebook.",
    "quantizer.",
)
_DEFAULT_TEXT_ENCODER_PREFIXES: Final[tuple[str, ...]] = (
    "bert.",
    "bert_encoder.",
    "text_encoder.",
    "text_embed.",
    "t3.text_emb.",
    "t3.text_pos_emb.",
    "model.embed_tokens.",
    "model.layers.",
    "model.norm.",
    "lm_head.",
    "embed_tokens.",
    "layers.",
    "norm.",
)


@dataclass(frozen=True)
class TTSFamilySpec:
    """Safetensors/GGUF mapping specification for a TTS conversion family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    architecture_kind: str
    vocoder_kind: str
    audio_codec: str | None
    default_sample_rate: int
    default_n_fft: int
    default_hop_length: int
    default_num_mel_bins: int
    default_num_codebooks: int
    default_codebook_size: int
    default_audio_token_start: int | None
    has_text_encoder: bool
    has_acoustic_tokens: bool
    has_speaker_encoder: bool
    vocoder_prefixes: tuple[str, ...]
    acoustic_prefixes: tuple[str, ...]
    text_encoder_prefixes: tuple[str, ...]
    speaker_encoder_prefixes: tuple[str, ...] = ()
    hf_tensors: Mapping[str, str] = field(default_factory=dict)
    gguf_tensors: Mapping[str, str] = field(default_factory=dict)
    gguf_metadata_keys: Mapping[str, Any] = field(default_factory=dict)


def _llama_codec_hf_map(prefix: str = "model.layers.{i}.") -> dict[str, str]:
    return {
        "token_embeddings": "model.embed_tokens.weight",
        "output_norm": "model.norm.weight",
        "lm_head": "lm_head.weight",
        "attn_norm": f"{prefix}input_layernorm.weight",
        "q_proj": f"{prefix}self_attn.q_proj.weight",
        "k_proj": f"{prefix}self_attn.k_proj.weight",
        "v_proj": f"{prefix}self_attn.v_proj.weight",
        "o_proj": f"{prefix}self_attn.o_proj.weight",
        "ffn_norm": f"{prefix}post_attention_layernorm.weight",
        "gate_proj": f"{prefix}mlp.gate_proj.weight",
        "up_proj": f"{prefix}mlp.up_proj.weight",
        "down_proj": f"{prefix}mlp.down_proj.weight",
    }


def _llama_codec_gguf_map(prefix: str = "blk.{i}.") -> dict[str, str]:
    return {
        "token_embeddings": "token_embd.weight",
        "output_norm": "output_norm.weight",
        "lm_head": "output.weight",
        "attn_norm": f"{prefix}attn_norm.weight",
        "q_proj": f"{prefix}attn_q.weight",
        "k_proj": f"{prefix}attn_k.weight",
        "v_proj": f"{prefix}attn_v.weight",
        "o_proj": f"{prefix}attn_output.weight",
        "ffn_norm": f"{prefix}ffn_norm.weight",
        "gate_proj": f"{prefix}ffn_gate.weight",
        "up_proj": f"{prefix}ffn_up.weight",
        "down_proj": f"{prefix}ffn_down.weight",
    }


TTS_FAMILY_SPECS: Final[dict[str, TTSFamilySpec]] = {
    "kokoro": TTSFamilySpec(
        model_type="kokoro",
        title="Kokoro",
        hf_architecture="KokoroForTTS",
        gguf_arch="kokoro",
        architecture_kind="styletts2_istft",
        vocoder_kind="istftnet",
        audio_codec=None,
        default_sample_rate=DEFAULT_TTS_SAMPLE_RATE,
        default_n_fft=1024,
        default_hop_length=256,
        default_num_mel_bins=80,
        default_num_codebooks=0,
        default_codebook_size=0,
        default_audio_token_start=None,
        has_text_encoder=True,
        has_acoustic_tokens=False,
        has_speaker_encoder=True,
        vocoder_prefixes=("decoder.", "istft.", "vocoder."),
        acoustic_prefixes=("predictor.", "duration_predictor.", "prosody.", "f0_predictor."),
        text_encoder_prefixes=("bert.", "bert_encoder.", "text_encoder."),
        speaker_encoder_prefixes=("style_embed.", "ref_enc.", "speaker_embed."),
        hf_tensors={
            "text_embeddings": "bert.embeddings.word_embeddings.weight",
            "text_encoder_out": "bert_encoder.weight",
            "duration_proj": "predictor.text_encoder.lstms.{i}.weight_ih_l0",
            "vocoder_conv": "decoder.generator.conv_post.weight",
        },
        gguf_tensors={
            "text_embeddings": "text_enc.token_embd.weight",
            "text_encoder_out": "text_enc.output.weight",
            "duration_proj": "acoustic.blk.{i}.lstm.weight_ih",
            "vocoder_conv": "vocoder.conv_post.weight",
        },
        gguf_metadata_keys={
            "tts.pipeline": "styletts2_istft",
            "tts.vocoder": "istftnet",
            "tts.text_encoder": "plbert",
        },
    ),
    "orpheus": TTSFamilySpec(
        model_type="orpheus",
        title="Orpheus",
        hf_architecture="OrpheusForCausalLM",
        gguf_arch="orpheus",
        architecture_kind="codec_lm",
        vocoder_kind="snac",
        audio_codec="snac",
        default_sample_rate=DEFAULT_TTS_SAMPLE_RATE,
        default_n_fft=1024,
        default_hop_length=256,
        default_num_mel_bins=80,
        default_num_codebooks=3,
        default_codebook_size=4096,
        default_audio_token_start=128_266,
        has_text_encoder=True,
        has_acoustic_tokens=True,
        has_speaker_encoder=False,
        vocoder_prefixes=("snac.", "codec_model.decoder.", "vocoder."),
        acoustic_prefixes=("audio_head.", "audio_embed.", "codebook.", "quantizer."),
        text_encoder_prefixes=("model.embed_tokens.", "model.layers.", "model.norm.", "lm_head."),
        speaker_encoder_prefixes=(),
        hf_tensors=_llama_codec_hf_map(),
        gguf_tensors=_llama_codec_gguf_map(),
        gguf_metadata_keys={
            "tts.pipeline": "codec_lm",
            "tts.vocoder": "snac",
            "tts.audio_codec": "snac",
            "tts.hierarchical_codec": True,
        },
    ),
    "chatterbox": TTSFamilySpec(
        model_type="chatterbox",
        title="Chatterbox",
        hf_architecture="ChatterboxForTTS",
        gguf_arch="chatterbox",
        architecture_kind="flow_matching_lm",
        vocoder_kind="hift",
        audio_codec=None,
        default_sample_rate=DEFAULT_TTS_SAMPLE_RATE,
        default_n_fft=1024,
        default_hop_length=256,
        default_num_mel_bins=80,
        default_num_codebooks=1,
        default_codebook_size=6561,
        default_audio_token_start=0,
        has_text_encoder=True,
        has_acoustic_tokens=True,
        has_speaker_encoder=True,
        vocoder_prefixes=("s3gen.mel2wav.", "s3gen.hift.", "hift.", "vocoder."),
        acoustic_prefixes=("t3.speech_emb.", "t3.speech_head.", "t3.tfmr.", "s3gen.flow.", "speech_emb.", "speech_head."),
        text_encoder_prefixes=("t3.text_emb.", "t3.text_pos_emb.", "text_encoder.", "text_embed."),
        speaker_encoder_prefixes=("ve.", "voice_encoder.", "s3gen.speaker_encoder.", "speaker_encoder."),
        hf_tensors={
            "text_embeddings": "t3.text_emb.weight",
            "speech_embeddings": "t3.speech_emb.weight",
            "speech_head": "t3.speech_head.weight",
            "attn_norm": "t3.tfmr.layers.{i}.input_layernorm.weight",
            "q_proj": "t3.tfmr.layers.{i}.self_attn.q_proj.weight",
            "k_proj": "t3.tfmr.layers.{i}.self_attn.k_proj.weight",
            "v_proj": "t3.tfmr.layers.{i}.self_attn.v_proj.weight",
            "o_proj": "t3.tfmr.layers.{i}.self_attn.o_proj.weight",
            "vocoder_conv": "s3gen.mel2wav.conv_post.weight",
        },
        gguf_tensors={
            "text_embeddings": "text_enc.token_embd.weight",
            "speech_embeddings": "acoustic.token_embd.weight",
            "speech_head": "acoustic.output.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "q_proj": "blk.{i}.attn_q.weight",
            "k_proj": "blk.{i}.attn_k.weight",
            "v_proj": "blk.{i}.attn_v.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "vocoder_conv": "vocoder.conv_post.weight",
        },
        gguf_metadata_keys={
            "tts.pipeline": "flow_matching_lm",
            "tts.vocoder": "hift",
            "tts.text_encoder": "t3_text",
        },
    ),
    "bark": TTSFamilySpec(
        model_type="bark",
        title="Bark",
        hf_architecture="BarkModel",
        gguf_arch="bark",
        architecture_kind="multistage_codec_lm",
        vocoder_kind="encodec",
        audio_codec="encodec",
        default_sample_rate=DEFAULT_TTS_SAMPLE_RATE,
        default_n_fft=1024,
        default_hop_length=320,
        default_num_mel_bins=80,
        default_num_codebooks=8,
        default_codebook_size=1024,
        default_audio_token_start=0,
        has_text_encoder=True,
        has_acoustic_tokens=True,
        has_speaker_encoder=False,
        vocoder_prefixes=("codec_model.", "encodec.", "vocoder."),
        acoustic_prefixes=(
            "semantic.",
            "coarse_acoustics.",
            "fine_acoustics.",
            "semantic_to_coarse.",
            "coarse_to_fine.",
        ),
        text_encoder_prefixes=("semantic.input_embeds_layer.", "text_encoder."),
        speaker_encoder_prefixes=(),
        hf_tensors={
            "semantic_embed": "semantic.input_embeds_layer.weight",
            "semantic_layer_norm": "semantic.layers.{i}.layernorm_1.weight",
            "coarse_embed": "coarse_acoustics.input_embeds_layer.weight",
            "coarse_layer_norm": "coarse_acoustics.layers.{i}.layernorm_1.weight",
            "fine_layer_norm": "fine_acoustics.layers.{i}.layernorm_1.weight",
            "vocoder_quantizer": "codec_model.quantizer.layers.0.codebook.embed",
        },
        gguf_tensors={
            "semantic_embed": "text_enc.token_embd.weight",
            "semantic_layer_norm": "acoustic.semantic.blk.{i}.attn_norm.weight",
            "coarse_embed": "acoustic.coarse.token_embd.weight",
            "coarse_layer_norm": "acoustic.coarse.blk.{i}.attn_norm.weight",
            "fine_layer_norm": "acoustic.fine.blk.{i}.attn_norm.weight",
            "vocoder_quantizer": "vocoder.quantizer.0.codebook",
        },
        gguf_metadata_keys={
            "tts.pipeline": "multistage_codec_lm",
            "tts.vocoder": "encodec",
            "tts.audio_codec": "encodec",
            "tts.stages": ("semantic", "coarse", "fine"),
        },
    ),
    "f5_tts": TTSFamilySpec(
        model_type="f5_tts",
        title="F5-TTS",
        hf_architecture="F5TTSModel",
        gguf_arch="f5_tts",
        architecture_kind="flow_matching_dit",
        vocoder_kind="vocos",
        audio_codec=None,
        default_sample_rate=DEFAULT_TTS_SAMPLE_RATE,
        default_n_fft=1024,
        default_hop_length=256,
        default_num_mel_bins=100,
        default_num_codebooks=0,
        default_codebook_size=0,
        default_audio_token_start=None,
        has_text_encoder=True,
        has_acoustic_tokens=False,
        has_speaker_encoder=False,
        vocoder_prefixes=("vocos.", "vocoder.", "istft."),
        acoustic_prefixes=("transformer.", "dit.", "flow_matching.", "ema_model.transformer."),
        text_encoder_prefixes=("text_embed.", "ema_model.transformer.text_embed.", "text_encoder."),
        speaker_encoder_prefixes=(),
        hf_tensors={
            "text_embeddings": "transformer.text_embed.text_embed.weight",
            "input_embed": "transformer.input_embed.proj.weight",
            "attn_norm": "transformer.transformer_blocks.{i}.attn_norm.linear.weight",
            "to_q": "transformer.transformer_blocks.{i}.attn.to_q.weight",
            "to_k": "transformer.transformer_blocks.{i}.attn.to_k.weight",
            "to_v": "transformer.transformer_blocks.{i}.attn.to_v.weight",
            "to_out": "transformer.transformer_blocks.{i}.attn.to_out.0.weight",
            "vocoder_head": "vocos.head.out.weight",
        },
        gguf_tensors={
            "text_embeddings": "text_enc.token_embd.weight",
            "input_embed": "acoustic.input_proj.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "to_q": "blk.{i}.attn_q.weight",
            "to_k": "blk.{i}.attn_k.weight",
            "to_v": "blk.{i}.attn_v.weight",
            "to_out": "blk.{i}.attn_output.weight",
            "vocoder_head": "vocoder.head.weight",
        },
        gguf_metadata_keys={
            "tts.pipeline": "flow_matching_dit",
            "tts.vocoder": "vocos",
            "tts.text_encoder": "convnext_char",
        },
    ),
}

# Family registry records (each carries its own GGUF architecture name, matching encoders.py / seq2seq.py).
KOKORO: Final[Family] = LLAMA._replace(title="Kokoro", gguf="kokoro")
ORPHEUS: Final[Family] = LLAMA._replace(title="Orpheus", gguf="orpheus")
CHATTERBOX: Final[Family] = LLAMA._replace(title="Chatterbox", gguf="chatterbox")
BARK: Final[Family] = LLAMA._replace(title="Bark", gguf="bark")
F5_TTS: Final[Family] = LLAMA._replace(title="F5-TTS", gguf="f5_tts")


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _require_nonneg_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        refuse(f"{model_type} requires non-negative integer {name}, got {value!r}")
    return value


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def classify_tts_tensor_key(key: str, model_type: str | None = None) -> TTSTensorKind:
    """Classify a TTS checkpoint tensor key into vocoder, acoustic, text_encoder, speaker_encoder, or unknown."""
    if not isinstance(key, str) or not key:
        return "unknown"
    if model_type is not None:
        spec = TTS_FAMILY_SPECS.get(model_type)
        if spec is None:
            refuse(f"unknown TTS model_type {model_type!r}; expected one of {sorted(TTS_FAMILY_SPECS)}")
        if spec.speaker_encoder_prefixes and key.startswith(spec.speaker_encoder_prefixes):
            return "speaker_encoder"
        if key.startswith(spec.vocoder_prefixes):
            return "vocoder"
        # Check text_encoder before acoustic when a nested prefix like `t3.text_emb.` or `semantic.input_embeds_layer.`
        # is more specific than a parent prefix (`t3.`, `semantic.`).
        if key.startswith(spec.text_encoder_prefixes):
            return "text_encoder"
        if key.startswith(spec.acoustic_prefixes):
            return "acoustic"
        return "unknown"

    if key.startswith(_DEFAULT_SPEAKER_ENCODER_PREFIXES):
        return "speaker_encoder"
    if key.startswith(_DEFAULT_VOCODER_PREFIXES):
        return "vocoder"
    if key.startswith(_DEFAULT_TEXT_ENCODER_PREFIXES):
        return "text_encoder"
    if key.startswith(_DEFAULT_ACOUSTIC_PREFIXES):
        return "acoustic"
    return "unknown"


def split_tts_tensor_keys(
    keys: Iterable[str],
    model_type: str | None = None,
) -> dict[TTSTensorKind, list[str]]:
    """Partition TTS tensor keys into vocoder, acoustic, text_encoder, speaker_encoder, and unknown groups."""
    grouped: dict[TTSTensorKind, list[str]] = {
        "vocoder": [],
        "acoustic": [],
        "text_encoder": [],
        "speaker_encoder": [],
        "unknown": [],
    }
    for key in keys:
        grouped[classify_tts_tensor_key(key, model_type=model_type)].append(key)
    return grouped


def normalize_tts_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a TTS model `config.json` with vocoder, acoustic, and text-encoder metadata."""
    if not isinstance(config, Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")
    raw_type = config.get("model_type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        refuse("TTS config.json is missing a valid model_type")
    model_type = raw_type.strip().lower()
    spec = TTS_FAMILY_SPECS.get(model_type)
    if spec is None:
        refuse(f"unknown TTS model_type {model_type!r}; expected one of {sorted(TTS_FAMILY_SPECS)}")

    sample_rate = _require_pos_int(
        _lookup_first(config, ("sample_rate", "sampling_rate"), spec.default_sample_rate),
        "sample_rate",
        model_type,
    )
    n_fft = _require_pos_int(_lookup_first(config, ("n_fft",), spec.default_n_fft), "n_fft", model_type)
    hop_length = _require_pos_int(
        _lookup_first(config, ("hop_length", "hop_size"), spec.default_hop_length),
        "hop_length",
        model_type,
    )
    num_mel_bins = _require_pos_int(
        _lookup_first(config, ("num_mel_bins", "n_mels", "n_mel_channels"), spec.default_num_mel_bins),
        "num_mel_bins",
        model_type,
    )

    num_codebooks = _require_nonneg_int(
        _lookup_first(config, ("num_codebooks", "n_q"), spec.default_num_codebooks),
        "num_codebooks",
        model_type,
    )
    codebook_size = _require_nonneg_int(
        _lookup_first(config, ("codebook_size", "audio_vocab_size"), spec.default_codebook_size),
        "codebook_size",
        model_type,
    )
    raw_audio_start = _lookup_first(config, ("audio_token_start", "speech_token_start"), spec.default_audio_token_start)
    audio_token_start = (
        None if raw_audio_start is None else _require_nonneg_int(raw_audio_start, "audio_token_start", model_type)
    )

    if spec.has_acoustic_tokens and (num_codebooks <= 0 or codebook_size <= 0):
        refuse(
            f"{model_type} uses acoustic tokens and requires positive num_codebooks and codebook_size "
            f"(got num_codebooks={num_codebooks}, codebook_size={codebook_size})"
        )

    vocoder_meta: dict[str, Any] = {
        "kind": spec.vocoder_kind,
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "num_mel_bins": num_mel_bins,
        "audio_codec": spec.audio_codec,
    }
    acoustic_meta: dict[str, Any] = {
        "has_acoustic_tokens": spec.has_acoustic_tokens,
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "audio_token_start": audio_token_start,
    }
    text_encoder_meta: dict[str, Any] = {
        "has_text_encoder": spec.has_text_encoder,
        "kind": spec.gguf_metadata_keys.get("tts.text_encoder", "lm_backbone"),
    }

    gguf_meta = tts_gguf_metadata(
        model_type,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        num_mel_bins=num_mel_bins,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        audio_token_start=audio_token_start,
    )

    return {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "architecture_kind": spec.architecture_kind,
        "sample_rate": sample_rate,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "num_mel_bins": num_mel_bins,
        "vocoder_kind": spec.vocoder_kind,
        "audio_codec": spec.audio_codec,
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "audio_token_start": audio_token_start,
        "has_text_encoder": spec.has_text_encoder,
        "has_acoustic_tokens": spec.has_acoustic_tokens,
        "has_speaker_encoder": spec.has_speaker_encoder,
        "vocoder": vocoder_meta,
        "acoustic": acoustic_meta,
        "text_encoder": text_encoder_meta,
        "gguf_metadata": gguf_meta,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }


def tts_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    spec = TTS_FAMILY_SPECS.get(model_type)
    if spec is None:
        refuse(f"unknown TTS model_type {model_type!r}; expected one of {sorted(TTS_FAMILY_SPECS)}")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


def tts_gguf_metadata(
    model_type: str,
    *,
    sample_rate: int | None = None,
    n_fft: int | None = None,
    hop_length: int | None = None,
    num_mel_bins: int | None = None,
    num_codebooks: int | None = None,
    codebook_size: int | None = None,
    audio_token_start: int | None = None,
) -> dict[str, Any]:
    """Return GGUF conversion metadata hints for a TTS family."""
    spec = TTS_FAMILY_SPECS.get(model_type)
    if spec is None:
        refuse(f"unknown TTS model_type {model_type!r}; expected one of {sorted(TTS_FAMILY_SPECS)}")
    sr = spec.default_sample_rate if sample_rate is None else sample_rate
    fft = spec.default_n_fft if n_fft is None else n_fft
    hop = spec.default_hop_length if hop_length is None else hop_length
    mels = spec.default_num_mel_bins if num_mel_bins is None else num_mel_bins
    n_cb = spec.default_num_codebooks if num_codebooks is None else num_codebooks
    cb_size = spec.default_codebook_size if codebook_size is None else codebook_size
    tok_start = spec.default_audio_token_start if audio_token_start is None else audio_token_start

    meta: dict[str, Any] = {
        "general.architecture": spec.gguf_arch,
        f"{spec.gguf_arch}.audio.sample_rate": sr,
        f"{spec.gguf_arch}.audio.n_fft": fft,
        f"{spec.gguf_arch}.audio.hop_length": hop,
        f"{spec.gguf_arch}.audio.num_mel_bins": mels,
        f"{spec.gguf_arch}.tts.vocoder": spec.vocoder_kind,
        f"{spec.gguf_arch}.tts.has_text_encoder": spec.has_text_encoder,
        f"{spec.gguf_arch}.tts.has_acoustic_tokens": spec.has_acoustic_tokens,
        f"{spec.gguf_arch}.tts.has_speaker_encoder": spec.has_speaker_encoder,
    }
    if spec.audio_codec is not None:
        meta[f"{spec.gguf_arch}.tts.audio_codec"] = spec.audio_codec
    if spec.has_acoustic_tokens:
        meta[f"{spec.gguf_arch}.tts.num_codebooks"] = n_cb
        meta[f"{spec.gguf_arch}.tts.codebook_size"] = cb_size
        if tok_start is not None:
            meta[f"{spec.gguf_arch}.tts.audio_token_start"] = tok_start
    meta.update(spec.gguf_metadata_keys)
    return meta


__all__ = [
    "BARK",
    "CHATTERBOX",
    "DEFAULT_TTS_HOP_LENGTH",
    "DEFAULT_TTS_NUM_MEL_BINS",
    "DEFAULT_TTS_N_FFT",
    "DEFAULT_TTS_SAMPLE_RATE",
    "F5_TTS",
    "KOKORO",
    "ORPHEUS",
    "SUPPORTED_TTS_ARCH_KINDS",
    "SUPPORTED_VOCODERS",
    "TTS_FAMILY_SPECS",
    "TTSFamilySpec",
    "TTSTensorKind",
    "classify_tts_tensor_key",
    "normalize_tts_config",
    "split_tts_tensor_keys",
    "tts_gguf_metadata",
    "tts_tensor_map",
]
