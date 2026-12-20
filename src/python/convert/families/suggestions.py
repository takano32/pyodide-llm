"""T1586: Canonical Hugging Face architecture mapping and fuzzy family suggestion helpers."""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from typing import Any, NamedTuple, cast

from convert.families.aliases import GGUF_ARCH_ALIASES
from convert.families.registry import FAMILIES, GGUF

# T1586: Canonical Hugging Face `config.json` `architectures` class names -> `FAMILIES` model_type key.
KNOWN_ARCHITECTURES: dict[str, str] = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "GraniteForCausalLM": "granite",
    "SmolLM3ForCausalLM": "smollm3",
    "QWenLMHeadModel": "qwen",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "Qwen3MoeForCausalLM": "qwen3_moe",
    "ErgoForCausalLM": "ergo",
    "MixtralForCausalLM": "mixtral",
    "Qwen3_5ForCausalLM": "qwen3_5_text",
    "Qwen3_5ForConditionalGeneration": "qwen3_5",
    "Qwen3_5MoeForCausalLM": "qwen3_5_moe_text",
    "Qwen3_5MoeForConditionalGeneration": "qwen3_5_moe",
    "Qwen4ExpForCausalLM": "qwen4exp_text",
    "Qwen4ExpForConditionalGeneration": "qwen4exp",
    "Qwen4MoeForCausalLM": "qwen4_moe_text",
    "Qwen4MoeForConditionalGeneration": "qwen4_moe",
    "Lfm2ForCausalLM": "lfm2",
    "Lfm3ForCausalLM": "lfm3",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3_text",
    "Gemma3ForConditionalGeneration": "gemma3",
    "Gemma4ForCausalLM": "gemma4_text",
    "Gemma4ForConditionalGeneration": "gemma4",
    "Spark2_5ForCausalLM": "spark2_5",
    "Plamo3ForCausalLM": "plamo3",
    "BitNetForCausalLM": "bitnet",
    "Phi3ForCausalLM": "phi3",
    "StableLmForCausalLM": "stablelm",
    "GPT2LMHeadModel": "gpt2",
    "GPTNeoXForCausalLM": "gpt_neox",
    "DeepseekV2ForCausalLM": "deepseek_v2",
    "DeepseekV3ForCausalLM": "deepseek_v3",
    "Llama4ForCausalLM": "llama4_text",
    "Llama4ForConditionalGeneration": "llama4_text",
    "Rwkv7ForCausalLM": "rwkv7",
    "GptOssForCausalLM": "gpt_oss",
    "CohereForCausalLM": "cohere",
    "Cohere2ForCausalLM": "cohere2",
    "Glm4ForCausalLM": "glm4",
    "ChatGLMModel": "chatglm",
    "ChatGLMForConditionalGeneration": "chatglm",
    "Glm4MoeForCausalLM": "glm4_moe",
    "ExaoneForCausalLM": "exaone",
    "Exaone4ForCausalLM": "exaone4",
    "MuseGlimmerForCausalLM": "muse_glimmer_text",
    "MuseGlimmerForConditionalGeneration": "muse_glimmer",
    "OlmoForCausalLM": "olmo",
    "Olmo2ForCausalLM": "olmo2",
    "Olmo3ForCausalLM": "olmo2",
    "OlmoeForCausalLM": "olmoe",
    "MoonlightForCausalLM": "moonlight",
    "KimiVLForConditionalGeneration": "kimi_vl",
    "Ernie4_5_ForCausalLM": "ernie4_5",
    "Ernie4_5_MoeForCausalLM": "ernie4_5_moe",
    "SeedOssForCausalLM": "seed_oss",
    "HunYuanDenseV1ForCausalLM": "hunyuan",
    "HunYuanMoEV1ForCausalLM": "hunyuan",
    "MiniMaxText01ForCausalLM": "minimax",
    "MiniMaxM1ForCausalLM": "minimax",
    "FalconH1ForCausalLM": "falcon_h1",
    "NemotronHForCausalLM": "nemotron_h",
    "JambaForCausalLM": "jamba",
    "BambaForCausalLM": "bamba",
    "GraniteMoeHybridForCausalLM": "granite_moe_hybrid",
    "InternLM2ForCausalLM": "internlm2",
    "InternLM3ForCausalLM": "internlm3",
    "GemmaForCausalLM": "gemma",
    "FalconForCausalLM": "falcon",
    "Starcoder2ForCausalLM": "starcoder2",
    "BaichuanForCausalLM": "baichuan",
    "MPTForCausalLM": "mpt",
    "BloomForCausalLM": "bloom",
    "OPTForCausalLM": "opt",
    "ArceeForCausalLM": "arcee",
    "ApertusForCausalLM": "apertus",
    "DbrxForCausalLM": "dbrx",
    "ArcticForCausalLM": "arctic",
    "MambaForCausalLM": "mamba",
    "Mamba2ForCausalLM": "mamba2",
    "FalconMambaForCausalLM": "falcon_mamba",
    "ZambaForCausalLM": "zamba",
    "Zamba2ForCausalLM": "zamba2",
    "RecurrentGemmaForCausalLM": "recurrent_gemma",
    "Rwkv6ForCausalLM": "rwkv6",
    "Qwen2VLForConditionalGeneration": "qwen2_vl",
    "Qwen2_5_VLForConditionalGeneration": "qwen2_5_vl",
    "Qwen3VLForConditionalGeneration": "qwen3_vl",
    "MllamaForConditionalGeneration": "mllama",
    "PixtralForConditionalGeneration": "pixtral",
    "Mistral3ForConditionalGeneration": "mistral3",
    "SiglipModel": "siglip",
    "SiglipVisionModel": "siglip",
    "Siglip2Model": "siglip2",
    "Siglip2VisionModel": "siglip2",
    "Dinov2Model": "dinov2",
    "Dinov2ForImageClassification": "dinov2",
    "Dinov2Backbone": "dinov2",
    "BertModel": "bert",
    "BertForMaskedLM": "bert",
    "BertForSequenceClassification": "bert",
    "NomicBertModel": "nomic_bert",
    "ModernBertModel": "modernbert",
    "ModernBertForMaskedLM": "modernbert",
    "RobertaModel": "roberta",
    "RobertaForMaskedLM": "roberta",
    "XLMRobertaModel": "xlm_roberta",
    "XLMRobertaForMaskedLM": "xlm_roberta",
    "DebertaV2Model": "deberta_v2",
    "DebertaV2ForSequenceClassification": "deberta_v2",
    "BgeM3Model": "bge_m3",
    "MPNetModel": "mpnet",
    "DistilBertModel": "distilbert",
    "DistilBertForSequenceClassification": "distilbert",
    "AlbertModel": "albert",
    "ElectraModel": "electra",
    "ElectraForPreTraining": "electra",
    "T5ForConditionalGeneration": "t5",
    "MT5ForConditionalGeneration": "mt5",
    "UMT5ForConditionalGeneration": "umt5",
    "T5GemmaForConditionalGeneration": "t5gemma",
    "BartForConditionalGeneration": "bart",
    "MBartForConditionalGeneration": "mbart",
    "M2M100ForConditionalGeneration": "m2m_100",
    "MarianMTModel": "marian",
    "Qwen3NextForCausalLM": "qwen3_next",
    "KimiK2ForCausalLM": "kimi_k2",
    "Glm4_5ForCausalLM": "glm4_5",
    "Glm4_5MoeForCausalLM": "glm4_5",
    "BailingMoeForCausalLM": "bailing_moe",
    "BailingMoeV2ForCausalLM": "bailing_moe",
    "Step3ForCausalLM": "step3",
    "Step3VLForConditionalGeneration": "step3",
    "Dots1ForCausalLM": "dots1",
    "Grok1ModelForCausalLM": "grok",
    "GrokForCausalLM": "grok",
    "Cohere3ForCausalLM": "cohere3",
    "KokoroForTTS": "kokoro",
    "KModel": "kokoro",
    "OrpheusForCausalLM": "orpheus",
    "OrpheusTTS": "orpheus",
    "ChatterboxForTTS": "chatterbox",
    "ChatterboxTTS": "chatterbox",
    "BarkModel": "bark",
    "BarkForConditionalGeneration": "bark",
    "F5TTSModel": "f5_tts",
    "F5TTS": "f5_tts",
    "PhiForCausalLM": "phi",
    "Phi2ForCausalLM": "phi2",
    "Plamo2ForCausalLM": "plamo2",
    "PlamoForCausalLM": "plamo2",
    "XverseForCausalLM": "xverse",
    "PersimmonForCausalLM": "persimmon",
    "CodeGenForCausalLM": "codegen",
    "GraniteHybridForCausalLM": "granite_hybrid",
    "LlavaForConditionalGeneration": "llava",
    "LlavaNextForConditionalGeneration": "llava_next",
    "LlavaOnevisionForConditionalGeneration": "llava_next",
    "InternVLChatModel": "internvl",
    "InternVLForConditionalGeneration": "internvl",
    "SmolVLMForConditionalGeneration": "smolvlm",
    "Idefics3ForConditionalGeneration": "idefics3",
    "PaliGemmaForConditionalGeneration": "paligemma",
    "Gemma3nForConditionalGeneration": "gemma3n",
    "AyaVisionForConditionalGeneration": "aya_vision",
    "MolmoForCausalLM": "molmo",
    "MolmoForConditionalGeneration": "molmo",
    "Florence2ForConditionalGeneration": "florence2",
    "MultiModalityCausalLM": "janus",
    "JanusForConditionalGeneration": "janus",
    "ChameleonForConditionalGeneration": "chameleon",
    "Emu3ForConditionalGeneration": "emu3",
    "Emu3ForCausalLM": "emu3",
    "WhisperForConditionalGeneration": "whisper",
    "WhisperModel": "whisper",
    "Wav2Vec2ForCTC": "wav2vec2",
    "Wav2Vec2Model": "wav2vec2",
    "Wav2Vec2ForSequenceClassification": "wav2vec2",
    "HubertForCTC": "hubert",
    "HubertModel": "hubert",
    "HubertForSequenceClassification": "hubert",
    "ParakeetForCTC": "parakeet",
    "ParakeetForTDT": "parakeet",
    "ParakeetModel": "parakeet",
    "VoxtralForConditionalGeneration": "voxtral",
    "VoxtralModel": "voxtral",
    "MoshiForConditionalGeneration": "moshi",
    "MoshiModel": "moshi",
    "Qwen2_5OmniForConditionalGeneration": "qwen2_5_omni",
    "Qwen2_5OmniModel": "qwen2_5_omni",
    "Qwen2_5OmniThinkerForConditionalGeneration": "qwen2_5_omni",
    "Qwen3OmniMoeForConditionalGeneration": "qwen3_omni",
    "Qwen3OmniForConditionalGeneration": "qwen3_omni",
    "Qwen3OmniModel": "qwen3_omni",
    # Regional & domain-specific compatible architecture aliases (T3124)
    "SolarForCausalLM": "llama",
    "AyaForCausalLM": "cohere",
    "Aya23ForCausalLM": "cohere",
    "AyaExpanseForCausalLM": "cohere2",
    "MegrezForCausalLM": "llama",
    "SkyworkForCausalLM": "llama",
    "BlueLMForCausalLM": "llama",
    "OrionForCausalLM": "llama",
    "AquilaForCausalLM": "llama",
    "YuanForCausalLM": "yuan2",
    "TelechatForCausalLM": "telechat",
    "TeleChat2ForCausalLM": "telechat",
    "MapNeoForCausalLM": "map_neo",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HF_ARCH_SUFFIXES: tuple[str, ...] = (
    "forconditionalgeneration",
    "forsequenceclassification",
    "forquestionanswering",
    "fortokenclassification",
    "formaskedlm",
    "forcausallm",
    "lmheadmodel",
    "model",
)


class ArchitectureSuggestion(NamedTuple):
    """T1586: Approximate or exact family match for a Hugging Face `architectures` or `model_type` string."""

    query: str
    model_type: str
    family_title: str
    matched_name: str
    confidence: float
    match_kind: str  # "exact" | "normalized" | "prefix" | "fuzzy"


def _normalize_token(name: str) -> str:
    return _NON_ALNUM_RE.sub("", name.lower())


def _strip_hf_suffix(normalized: str) -> tuple[str, bool]:
    for suffix in _HF_ARCH_SUFFIXES:
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            return normalized[: -len(suffix)], True
    return normalized, False


def _alias_model_type_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for alias, gguf_key in GGUF_ARCH_ALIASES.items():
        resolved = GGUF.get(gguf_key)
        if resolved is not None:
            table[_normalize_token(alias)] = resolved[0]
    return table


def _canonical_arch_for_model_type(model_type: str) -> str:
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        if mtype == model_type:
            return arch_name
    return model_type


def suggest_family_for_architecture(
    arch: str,
    *,
    limit: int = 3,
    cutoff: float = 0.65,
) -> list[ArchitectureSuggestion]:
    """T1586: Suggest the closest supported model families for an `architectures` or `model_type` string.

    Checks exact matches, normalized/suffix-stripped matches, prefix/variant-suffix matches, and
    fuzzy similarity (`difflib.SequenceMatcher`) against known Hugging Face `architectures`,
    `FAMILIES` keys, and `GGUF_ARCH_ALIASES`.
    """
    if not isinstance(cast(object, arch), str) or limit <= 0:
        return []
    cleaned = arch.strip()
    if not cleaned:
        return []

    best: dict[str, ArchitectureSuggestion] = {}
    priority = {"exact": 4, "normalized": 3, "prefix": 2, "fuzzy": 1}

    def _record(model_type: str, matched_name: str, confidence: float, match_kind: str) -> None:
        family = FAMILIES.get(model_type)
        if family is None:
            return
        candidate = ArchitectureSuggestion(
            query=cleaned,
            model_type=model_type,
            family_title=family.title,
            matched_name=matched_name,
            confidence=round(confidence, 4),
            match_kind=match_kind,
        )
        prev = best.get(model_type)
        if prev is None or (priority[candidate.match_kind], candidate.confidence) > (
            priority[prev.match_kind],
            prev.confidence,
        ):
            best[model_type] = candidate

    # 1. Exact matches (canonical HF architecture, model_type, or GGUF alias)
    if cleaned in KNOWN_ARCHITECTURES:
        _record(KNOWN_ARCHITECTURES[cleaned], cleaned, 1.0, "exact")
    elif cleaned in FAMILIES:
        _record(cleaned, _canonical_arch_for_model_type(cleaned), 1.0, "exact")
    elif cleaned.lower() in FAMILIES:
        mtype = cleaned.lower()
        _record(mtype, _canonical_arch_for_model_type(mtype), 1.0, "exact")

    norm_query = _normalize_token(cleaned)
    if not norm_query:
        return []
    stem_query, query_had_suffix = _strip_hf_suffix(norm_query)
    aliases = _alias_model_type_table()

    # 2. Normalized & stem matches
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        if norm_query == norm_arch:
            _record(mtype, arch_name, 0.98, "normalized")
        else:
            arch_stem, _ = _strip_hf_suffix(norm_arch)
            if stem_query == arch_stem and len(stem_query) >= 2:
                _record(mtype, arch_name, 0.94, "normalized")

    for mtype in FAMILIES:
        norm_mtype = _normalize_token(mtype)
        if norm_query == norm_mtype or (stem_query == norm_mtype and len(stem_query) >= 2):
            _record(mtype, _canonical_arch_for_model_type(mtype), 0.95, "normalized")

    if norm_query in aliases:
        mtype = aliases[norm_query]
        _record(mtype, _canonical_arch_for_model_type(mtype), 0.79, "prefix")
    if stem_query in aliases:
        mtype = aliases[stem_query]
        _record(mtype, _canonical_arch_for_model_type(mtype), 0.78, "prefix")

    # 3. Prefix / variant-suffix matches (e.g. LlamaForCausalLMv2, Qwen3ForCausalLMCustom, Mistral3ForCausalLM)
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        if norm_query.startswith(norm_arch) and len(norm_query) > len(norm_arch):
            score = 0.85 + 0.05 * (len(norm_arch) / len(norm_query))
            _record(mtype, arch_name, score, "prefix")

    for mtype in FAMILIES:
        norm_mtype = _normalize_token(mtype)
        if len(norm_mtype) >= 3 and stem_query.startswith(norm_mtype) and len(stem_query) > len(norm_mtype):
            score = 0.80 + 0.08 * (len(norm_mtype) / len(stem_query))
            _record(mtype, _canonical_arch_for_model_type(mtype), score, "prefix")

    for alias_norm, mtype in aliases.items():
        if len(alias_norm) >= 3 and stem_query.startswith(alias_norm) and len(stem_query) > len(alias_norm):
            score = 0.78 + 0.08 * (len(alias_norm) / len(stem_query))
            _record(mtype, _canonical_arch_for_model_type(mtype), score, "prefix")

    # 4. Fuzzy matching (comparing stems when HF class suffixes are present to avoid false positives from "ForCausalLM")
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        arch_stem, _ = _strip_hf_suffix(norm_arch)
        full_ratio = difflib.SequenceMatcher(None, norm_query, norm_arch).ratio()
        stem_ratio = difflib.SequenceMatcher(None, stem_query, arch_stem).ratio()
        if query_had_suffix:
            if stem_ratio >= cutoff:
                _record(mtype, arch_name, 0.5 * full_ratio + 0.5 * stem_ratio, "fuzzy")
        else:
            effective = max(full_ratio, stem_ratio)
            if effective >= cutoff and (stem_ratio >= cutoff or full_ratio >= max(cutoff, 0.8)):
                _record(mtype, arch_name, effective, "fuzzy")

    for mtype in FAMILIES:
        norm_mtype = _normalize_token(mtype)
        ratio = difflib.SequenceMatcher(None, stem_query, norm_mtype).ratio()
        if ratio >= cutoff:
            _record(mtype, _canonical_arch_for_model_type(mtype), ratio, "fuzzy")

    ranked = sorted(best.values(), key=lambda item: (-priority[item.match_kind], -item.confidence, item.model_type))
    return ranked[:limit]


def extract_architectures(config: Mapping[str, Any]) -> tuple[list[str], str | None]:
    """T1586: Extract valid non-empty strings from `config['architectures']` and return any format warning."""
    if "architectures" not in config or config["architectures"] is None:
        return [], None
    raw = config["architectures"]
    if not isinstance(raw, (list, tuple)):
        return [], f"config.json 'architectures' must be a list of strings (got {type(raw).__name__})"
    raw_seq = cast(list[Any] | tuple[Any, ...], raw)
    if len(raw_seq) == 0:
        return [], "config.json 'architectures' is an empty list"

    valid: list[str] = []
    malformed_count = 0
    for item in raw_seq:
        if isinstance(item, str) and item.strip():
            valid.append(item.strip())
        else:
            malformed_count += 1

    if not valid:
        return [], "config.json 'architectures' contains no valid non-empty strings"
    if malformed_count:
        return valid, f"config.json 'architectures' contains {malformed_count} malformed/empty entry(ies)"
    return valid, None


def format_unknown_architecture_warning(config: Mapping[str, Any], *, limit: int = 3) -> str | None:
    """T1586: Build an explicit, actionable warning for unknown or malformed `config['architectures']`.

    Returns `None` when `architectures` is absent/None or all listed architectures are exact known entries.
    """
    arches, format_issue = extract_architectures(config)
    unknown_parts: list[str] = []
    for arch in arches:
        if arch in KNOWN_ARCHITECTURES:
            continue
        suggestions = suggest_family_for_architecture(arch, limit=limit)
        if suggestions:
            hints = ", ".join(
                f"'{s.matched_name}' (model_type='{s.model_type}', family='{s.family_title}')"
                for s in suggestions
            )
            unknown_parts.append(f"unknown architecture {arch!r}; closest supported match(es): {hints}")
        else:
            unknown_parts.append(
                f"unknown architecture {arch!r}; no close supported family match found"
            )

    parts: list[str] = []
    if format_issue:
        parts.append(format_issue)
    parts.extend(unknown_parts)
    if not parts:
        return None
    return "; ".join(parts)
