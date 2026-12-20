"""T3058/T1148/T3061/T3137: Model type normalization, multimodal config unwrapping, and GGUF alias/delegation tables."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from convert.families.family import Family
from convert.families.registry import FAMILIES, GGUF

# T3058: Keys under which composite multimodal config.json files nest the text backbone configuration.
TEXT_CONFIG_KEYS: tuple[str, ...] = ("text_config", "llm_config", "language_config", "lfm")

# T3058: Top-level fields inherited into an unwrapped text backbone config when omitted there.
_MULTIMODAL_INHERITED_KEYS: tuple[str, ...] = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "tie_word_embeddings",
)

# T3137.1.1: Explicit Hugging Face config.json model_type aliases that do not match a
# FAMILIES key by case/hyphen normalization alone -> canonical FAMILIES key.
MODEL_TYPE_ALIASES: dict[str, str] = {
    "glm": "glm4",
    "internvl_chat": "internvl",
    "deberta_v3": "deberta_v2",
    "yuan": "yuan2",
    "telechat2": "telechat",
}


def normalize_model_type(model_type: Any) -> str | None:
    """T3137.1.1: Normalize a Hugging Face config.json `model_type` to its canonical `FAMILIES` key.

    Resolves exact matches, whitespace/case/hyphen mismatches (e.g. `'XLM-RoBERTa'` -> `'xlm_roberta'`,
    `'deberta-v2'` -> `'deberta_v2'`), and explicit HF aliases (e.g. `'glm'` -> `'glm4'`,
    `'internvl_chat'` -> `'internvl'`). Returns `None` for unknown or non-string values.
    """
    if not isinstance(model_type, str):
        return None
    if model_type in FAMILIES:
        return model_type
    cleaned = model_type.strip().lower()
    if not cleaned:
        return None
    if cleaned in FAMILIES:
        return cleaned
    underscored = cleaned.replace("-", "_")
    if underscored in FAMILIES:
        return underscored
    aliased = MODEL_TYPE_ALIASES.get(underscored)
    if aliased is not None and aliased in FAMILIES:
        return aliased
    return None


# T3058: Composite multimodal HF model_type -> canonical text backbone model_type in FAMILIES.
MULTIMODAL_MODEL_TYPE_ALIASES: dict[str, str] = {
    "lfm2_vl": "lfm2",
    "lfm2_audio": "lfm2",
    "lfm2_omni": "lfm2",
    "lfm3_vl": "lfm3",
    "lfm3_audio": "lfm3",
    "lfm3_omni": "lfm3",
    "granite_vision": "granite",
    "phi4_multimodal": "phi3",
    "phi4mm": "phi3",
    "qwen2_vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen3_vl": "qwen3",
    "qwen3_vl_moe": "qwen3_moe",
    "llama4": "llama4_text",
    "mllama": "llama",
    "pixtral": "llama",
    "mistral3": "llama",
    "llava": "llama",
    "llava_next": "llama",
    "internvl": "qwen2",
    "smolvlm": "llama",
    "idefics3": "llama",
    "paligemma": "gemma",
    "gemma3n": "gemma3_text",
    "aya_vision": "cohere2",
    "molmo": "olmo",
    "florence2": "bart",
    "janus": "llama",
    "chameleon": "llama",
    "emu3": "llama",
}


def _multimodal_alias_target(model_type: Any) -> str | None:
    if not isinstance(model_type, str):
        return None
    if model_type in MULTIMODAL_MODEL_TYPE_ALIASES:
        return MULTIMODAL_MODEL_TYPE_ALIASES[model_type]
    cleaned = model_type.strip().lower().replace("-", "_")
    if cleaned in MULTIMODAL_MODEL_TYPE_ALIASES:
        return MULTIMODAL_MODEL_TYPE_ALIASES[cleaned]
    aliased = MODEL_TYPE_ALIASES.get(cleaned)
    if aliased is not None and aliased in MULTIMODAL_MODEL_TYPE_ALIASES:
        return MULTIMODAL_MODEL_TYPE_ALIASES[aliased]
    return None


def is_multimodal_config(config: Mapping[str, Any]) -> bool:
    """T3058: Return True if config.json looks like a composite multimodal wrapper config."""
    if not isinstance(cast(object, config), Mapping):
        return False
    mtype = config.get("model_type")
    if _multimodal_alias_target(mtype) is not None:
        return True
    return any(isinstance(config.get(key), Mapping) for key in TEXT_CONFIG_KEYS)


def unwrap_text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T3058: Extract the text backbone configuration from a composite multimodal config.json.

    Checks `text_config`, `llm_config`, `language_config`, and `lfm` (Liquid AI audio configs).
    Inherits top-level token IDs / `tie_word_embeddings` only when absent in the nested config,
    and maps composite `model_type` names (e.g. `lfm2_vl`, `lfm3_omni`, `qwen2_5_vl`) to their
    text backbone `model_type` in `FAMILIES`.
    """
    if not isinstance(cast(object, config), Mapping):
        return cast(dict[str, Any], config)
    raw_model_type = config.get("model_type")
    raw_mm_target = _multimodal_alias_target(raw_model_type)
    nested: Mapping[str, Any] | None = None
    for key in TEXT_CONFIG_KEYS:
        candidate = config.get(key)
        if isinstance(candidate, Mapping):
            nested = cast(Mapping[str, Any], candidate)
            break
    if nested is None:
        if raw_mm_target is not None:
            return {**config, "model_type": raw_mm_target}
        return config if isinstance(config, dict) else dict(config)
    merged: dict[str, Any] = dict(nested)
    for inherited in _MULTIMODAL_INHERITED_KEYS:
        if inherited in config and inherited not in merged:
            merged[inherited] = config[inherited]
    nested_type = merged.get("model_type")
    nested_mm_target = _multimodal_alias_target(nested_type)
    if nested_mm_target is not None:
        merged["model_type"] = nested_mm_target
    elif isinstance(nested_type, str) and nested_type.strip():
        canonical_nested = normalize_model_type(nested_type)
        if canonical_nested is not None:
            merged["model_type"] = canonical_nested
    elif raw_mm_target is not None:
        merged["model_type"] = raw_mm_target
    else:
        canonical_raw = normalize_model_type(raw_model_type)
        if canonical_raw is not None:
            merged["model_type"] = canonical_raw
    return merged


# T1148: Community fine-tune / derivative GGUF general.architecture aliases -> canonical GGUF key
GGUF_ARCH_ALIASES: dict[str, str] = {
    # Llama family derivatives
    "llama2": "llama",
    "llama3": "llama",
    "llama-3": "llama",
    "llama3.1": "llama",
    "llama3.2": "llama",
    "codellama": "llama",
    "tinyllama": "llama",
    "vicuna": "llama",
    "alpaca": "llama",
    "solar": "llama",
    "yi": "llama",
    "mistral": "llama",
    "mistral3": "llama",
    "smollm": "llama",
    "smollm2": "llama",
    # Qwen family derivatives
    "qwen2.5": "qwen2",
    "qwen2_5": "qwen2",
    "qwen25": "qwen2",
    "qwen3_text": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen3.5": "qwen35",
    "qwen3_5_moe": "qwen35moe",
    "qwen3.5_moe": "qwen35moe",
    "qwen4": "qwen4exp",
    "qwen4_moe": "qwen4exp",
    "qwen4_moe_text": "qwen4exp",
    # Gemma family derivatives
    "gemma-2": "gemma2",
    "gemma-3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma-4": "gemma4",
    "gemma4_text": "gemma4",
    "gemma4_unified": "gemma4",
    # Other supported families
    "lfm2.5": "lfm2",
    "lfm2_5": "lfm2",
    "lfm-2": "lfm2",
    "lfm-3": "lfm3",
    "granite3": "granite",
    "granite-3": "granite",
    "gpt-2": "gpt2",
    "gpt_neox": "gptneox",
    "pythia": "gptneox",
    "deepseek_v2": "deepseek2",
    "deepseek-v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "deepseek-v3": "deepseek2",
    "deepseek-r1": "deepseek2",
    "deepseek_r1": "deepseek2",
    "deepseek-v3.2": "deepseek2",
    "deepseek_v3_2": "deepseek2",
    "stable-lm": "stablelm",
    "stablelm2": "stablelm",
    "plamo-3": "plamo3",
    "phi-3": "phi3",
    "phi4": "phi3",
    "phi-4": "phi3",
    "gpt_oss": "gpt-oss",
    "gptoss": "gpt-oss",
    "command_r": "command-r",
    "commandr": "command-r",
    "cohere": "command-r",
    "command-a": "cohere2",
    "command_a": "cohere2",
    "command-r7b": "cohere2",
    "chatglm": "glm4",
    "glm-4": "glm4",
    "glm4_moe": "glm4moe",
    "glm-4-moe": "glm4moe",
    "glm4.5": "glm4moe",
    "exaone3": "exaone",
    "exaone3.5": "exaone",
    "exaone-3.5": "exaone",
    "exaone-4": "exaone4",
    "exaone4.0": "exaone4",
    "olmo1": "olmo",
    "olmo-2": "olmo2",
    "olmo3": "olmo2",
    "olmo-3": "olmo2",
    "olmoe-1b-7b": "olmoe",
    "kimi": "moonlight",
    "kimi_vl": "moonlight",
    "kimi-vl": "moonlight",
    "ernie4.5": "ernie4_5",
    "ernie-4.5": "ernie4_5",
    "ernie4_5_moe": "ernie4_5-moe",
    "ernie4.5-moe": "ernie4_5-moe",
    "ernie-4.5-moe": "ernie4_5-moe",
    "seed-oss": "seed_oss",
    "hunyuan-moe": "hunyuan",
    "hunyuan-dense": "hunyuan",
    "hunyuan_v1": "hunyuan",
    "minimax-01": "minimax",
    "minimax_01": "minimax",
    "minimax-m1": "minimax",
    "minimax_m1": "minimax",
    "falcon-h1": "falcon_h1",
    "nemotron-h": "nemotron_h",
    "granite_moe_hybrid": "granitemoehybrid",
    "granite-4-hybrid": "granitemoehybrid",
    "bitnet-b1.58": "bitnet",
    "bitnet_b158": "bitnet",
    "gemma4_unified_text": "gemma4",
    "internlm-2": "internlm2",
    "internlm2.5": "internlm2",
    "internlm-2.5": "internlm2",
    "internlm3": "llama",
    "internlm-3": "llama",
    "gemma1": "gemma",
    "gemma-1": "gemma",
    "gemma-v1": "gemma",
    "falcon-7b": "falcon",
    "falcon-40b": "falcon",
    "falcon-180b": "falcon",
    "starcoder-2": "starcoder2",
    "baichuan2": "baichuan",
    "baichuan-2": "baichuan",
    "bloomz": "bloom",
    "arcee-ai": "arcee",
    "snowflake-arctic": "arctic",
    "mamba-1": "mamba",
    "mamba1": "mamba",
    "mamba-2": "mamba2",
    "falcon-mamba": "falcon_mamba",
    "falconmamba": "falcon_mamba",
    "zamba-1": "zamba",
    "zamba-2": "zamba2",
    "recurrent-gemma": "recurrent_gemma",
    "recurrentgemma": "recurrent_gemma",
    "griffin": "recurrent_gemma",
    "rwkv-6": "rwkv6",
    "rwkv6qwen2": "rwkv6",
    "finch": "rwkv6",
    # VLM / multimodal derivatives (T3102)
    "qwen2_vl": "qwen2",
    "qwen2-vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen2.5_vl": "qwen2",
    "qwen2.5-vl": "qwen2",
    "qwen3_vl": "qwen3",
    "qwen3-vl": "qwen3",
    "mllama": "llama",
    "pixtral": "llama",
    # Standalone vision encoder families (T3104)
    "siglip_vision_model": "siglip",
    "siglip-vision": "siglip",
    "siglip2_vision_model": "siglip2",
    "siglip-2": "siglip2",
    "siglip2-vision": "siglip2",
    "dino-v2": "dinov2",
    "dino_v2": "dinov2",
    # Bidirectional encoder families (T3108)
    "nomic_bert": "nomic-bert",
    "xlm_roberta": "xlm-roberta",
    "xlmroberta": "xlm-roberta",
    "deberta_v2": "deberta-v2",
    "deberta-v3": "deberta-v2",
    "deberta_v3": "deberta-v2",
    "bge_m3": "bge-m3",
    "bgem3": "bge-m3",
    "modern-bert": "modernbert",
    "distil-bert": "distilbert",
    # Seq2Seq (Encoder-Decoder) aliases
    "flan-t5": "t5",
    "flan_t5": "t5",
    "t5-v1.1": "t5",
    "t5encoder": "t5",
    "m-t5": "mt5",
    "um-t5": "umt5",
    "by-t5": "byt5",
    "t5-gemma": "t5gemma",
    "m-bart": "mbart",
    "nllb-200": "nllb",
    "nllb200": "nllb",
    "m2m100": "m2m_100",
    "m2m-100": "m2m_100",
    "opus-mt": "marian",
    "qwen3-next": "qwen3next",
    "qwen3_next": "qwen3next",
    "qwen3.next": "qwen3next",
    "kimi-k2": "kimi_k2",
    "kimi2": "kimi_k2",
    "glm-4.5": "glm4_5",
    "glm45": "glm4_5",
    "glm4_5": "glm4_5",
    "bailing_moe": "bailingmoe",
    "bailing-moe": "bailingmoe",
    "bailing_moe_v2": "bailingmoe",
    "bailingmoe2": "bailingmoe",
    "ling": "bailingmoe",
    "step-3": "step3",
    "step3_vl": "step3",
    "dots.llm1": "dots1",
    "dots-1": "dots1",
    "dots_1": "dots1",
    "grok-1": "grok",
    "grok1": "grok",
    "grok-2": "grok",
    "grok2": "grok",
    "cohere-3": "cohere3",
    "command-a-v2": "cohere3",
    # TTS model families (T3107)
    "kokoro-82m": "kokoro",
    "kokoro_82m": "kokoro",
    "orpheus-tts": "orpheus",
    "orpheus_tts": "orpheus",
    "chatterbox-tts": "chatterbox",
    "chatterbox_tts": "chatterbox",
    "suno-bark": "bark",
    "f5-tts": "f5_tts",
    "f5tts": "f5_tts",
    # Additional classic, multilingual, code, and hybrid families (T3101)
    "phi-1": "phi",
    "phi1": "phi",
    "phi-1.5": "phi",
    "phi1.5": "phi",
    "phi1_5": "phi",
    "phi-2": "phi2",
    "phi_2": "phi2",
    "plamo-2": "plamo2",
    "plamo_2": "plamo2",
    "xverse-7b": "xverse",
    "xverse-13b": "xverse",
    "xverse-65b": "xverse",
    "persimmon-8b": "persimmon",
    "adept-persimmon": "persimmon",
    "codegen2": "codegen",
    "codegen-2": "codegen",
    "codegen25": "codegen",
    "codegen-2.5": "codegen",
    "granite_hybrid": "granitehybrid",
    "granite-hybrid": "granitehybrid",
    "granite-4-tiny": "granitehybrid",
    # Open VLM & Any-to-Any families (T3103)
    "llava": "llama",
    "llava-1.5": "llama",
    "llava_1_5": "llama",
    "llava_next": "llama",
    "llava-next": "llama",
    "llava-1.6": "llama",
    "llava_onevision": "llama",
    "llava-onevision": "llama",
    "internvl": "qwen2",
    "internvl2": "qwen2",
    "internvl2.5": "qwen2",
    "internvl3": "qwen2",
    "internvl_chat": "qwen2",
    "smolvlm": "llama",
    "smolvlm2": "llama",
    "idefics3": "llama",
    "idefics-3": "llama",
    "paligemma": "gemma",
    "paligemma2": "gemma",
    "paligemma-2": "gemma",
    "gemma3n": "gemma3",
    "gemma-3n": "gemma3",
    "gemma3n_text": "gemma3",
    "aya_vision": "cohere2",
    "aya-vision": "cohere2",
    "molmo": "olmo",
    "molmo-7b": "olmo",
    "molmo-72b": "olmo",
    "florence2": "bart",
    "florence-2": "bart",
    "florence_2": "bart",
    "janus": "llama",
    "janus-pro": "llama",
    "janus_pro": "llama",
    "chameleon": "llama",
    "chameleon-7b": "llama",
    "emu3": "llama",
    "emu-3": "llama",
    # Audio / ASR / Speech-LLM / Omni model families (T3106)
    "whisper-v3": "whisper",
    "whisper-turbo": "whisper",
    "openai-whisper": "whisper",
    "moonshine": "whisper",
    "wav2vec-2": "wav2vec2",
    "wav2vec2-ctc": "wav2vec2",
    "hubert-ctc": "hubert",
    "parakeet-tdt": "parakeet",
    "parakeet-ctc": "parakeet",
    "fastconformer": "parakeet",
    "voxtral-mini": "voxtral",
    "voxtral-small": "voxtral",
    "kyutai-moshi": "moshi",
    "moshi-7b": "moshi",
    "qwen2.5-omni": "qwen2_5_omni",
    "qwen2.5_omni": "qwen2_5_omni",
    "qwen25-omni": "qwen2_5_omni",
    "qwen3-omni": "qwen3_omni",
    "qwen3_omni_moe": "qwen3_omni",
    "qwen3-omni-moe": "qwen3_omni",
    # Regional & domain-specific compatible GGUF aliases (T3124; "solar" -> "llama" already above)
    "solar-10.7b": "llama",
    "solar-mini": "llama",
    "aya": "command-r",
    "aya-23": "command-r",
    "aya_23": "command-r",
    "aya23": "command-r",
    "aya-expanse": "cohere2",
    "aya_expanse": "cohere2",
    "megrez": "llama",
    "megrez-3b": "llama",
    "skywork": "llama",
    "skywork-13b": "llama",
    "bluelm": "llama",
    "blue_lm": "llama",
    "blue-lm": "llama",
    "orion": "llama",
    "orion-14b": "llama",
    "aquila": "llama",
    "aquila2": "llama",
    "aquila-2": "llama",
    "yuan": "yuan2",
    "telechat2": "telechat",
    "map-neo": "map_neo",
    "muse_glimmer": "muse-glimmer",
    "muse_glimmer_text": "muse-glimmer",
}

# T3061: Explicit GGUF delegation rules for wrapper/renamed model_types (`gguf=None` in FAMILIES)
# mapping each wrapper/alias model_type to its canonical text backbone model_type in FAMILIES.
GGUF_DELEGATES: dict[str, str] = {
    "mistral": "llama",
    "chatglm": "glm4",
    "gemma3": "gemma3_text",
    "gemma4": "gemma4_text",
    "gemma4_unified": "gemma4_text",
    "gemma4_unified_text": "gemma4_text",
    "qwen3_5": "qwen3_5_text",
    "qwen3_5_moe": "qwen3_5_moe_text",
    "qwen4exp": "qwen4exp_text",
    "qwen4_moe": "qwen4exp_text",
    "qwen4_moe_text": "qwen4exp_text",
    "deepseek_v3": "deepseek_v2",
    "kimi_vl": "moonlight",
    "internlm3": "llama",
    "qwen2_vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen3_vl": "qwen3",
    "mllama": "llama",
    "pixtral": "llama",
    "mistral3": "llama",
    "llava": "llama",
    "llava_next": "llama",
    "internvl": "qwen2",
    "smolvlm": "llama",
    "idefics3": "llama",
    "paligemma": "gemma",
    "gemma3n": "gemma3_text",
    "aya_vision": "cohere2",
    "molmo": "olmo",
    "florence2": "bart",
    "janus": "llama",
    "chameleon": "llama",
    "emu3": "llama",
    "muse_glimmer": "muse_glimmer_text",
}


def gguf_delegate_of(model_type: str | None) -> str | None:
    """Return the canonical text backbone model_type for a GGUF-delegated wrapper/alias, or None."""
    if not isinstance(model_type, str):
        return None
    return GGUF_DELEGATES.get(model_type)


def resolve_gguf_arch(arch: str | None) -> str | None:
    """Resolve a GGUF `general.architecture` string (including community aliases and delegated wrappers) to a canonical `GGUF` key."""
    if not isinstance(arch, str):
        return None
    cleaned = arch.strip()
    if not cleaned:
        return None
    if cleaned in GGUF:
        return cleaned
    lowered = cleaned.lower()
    if lowered in GGUF:
        return lowered
    mapped = GGUF_ARCH_ALIASES.get(lowered)
    if mapped in GGUF:
        return mapped
    for candidate in (lowered, lowered.replace("-", "_")):
        target = GGUF_DELEGATES.get(candidate)
        if target is not None:
            target_gguf = FAMILIES[target].gguf
            if target_gguf in GGUF:
                return target_gguf
    return None


def resolve_gguf_family(name: str | None) -> tuple[str, str, Family] | None:
    """T3137.2.2: Resolve any `FAMILIES` model_type (direct or delegated) or GGUF architecture string to `(gguf_arch, model_type, Family)`."""
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    if not cleaned:
        return None
    canonical = resolve_gguf_arch(cleaned)
    if canonical is not None and canonical in GGUF:
        target_model_type, target_family = GGUF[canonical]
        return canonical, target_model_type, target_family
    normalized = normalize_model_type(cleaned)
    if normalized is not None:
        fam = FAMILIES[normalized]
        if fam.gguf in GGUF:
            return fam.gguf, normalized, fam
        target = GGUF_DELEGATES.get(normalized)
        if target is not None:
            target_fam = FAMILIES[target]
            if target_fam.gguf in GGUF:
                return target_fam.gguf, target, target_fam
    return None
