# The families of models the converter takes (T359), by config.json's model_type: the one table the shared flow
# (convert/config.py, plan.py, gguf.py, conversion.py) looks a model up in. A new family is a record here (Family, in
# family.py) and nothing in those files: one that is a Llama but for a number or two is LLAMA._replace(...) in
# llama.py, as a Granite and a SmolLM3 are.
from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from engine.layout import layout_of

from convert.families.bitnet import BITNET
from convert.families.deepseek_mla import DEEPSEEK_MLA
from convert.families.ergo import ERGO
from convert.families.family import Family
from convert.families.gemma2 import GEMMA2
from convert.families.gemma3 import GEMMA3, GEMMA3_WHOLE
from convert.families.gemma4 import GEMMA4, GEMMA4_WHOLE
from convert.families.gpt2 import GPT2, NEOX
from convert.families.gpt_oss import GPT_OSS
from convert.families.lfm2 import LFM2
from convert.families.lfm3 import LFM3
from convert.families.llama import GRANITE, LLAMA, MISTRAL, QWEN2, QWEN3, SMOLLM3
from convert.families.llama4 import LLAMA4
from convert.families.moe import MIXTRAL, QWEN3_MOE, QWEN35_MOE, QWEN35_MOE_WHOLE
from convert.families.phi3 import PHI3
from convert.families.plamo3 import PLAMO3
from convert.families.qwen1 import QWEN1
from convert.families.qwen4 import QWEN4EXP, QWEN4EXP_WHOLE
from convert.families.qwen35 import QWEN35, QWEN35_WHOLE
from convert.families.rwkv7 import RWKV7
from convert.families.spark import SPARK
from convert.families.stablelm import STABLELM

# (in the order the refusals name them)
FAMILIES: dict[str, Family] = {
    "llama": LLAMA,
    "mistral": MISTRAL,
    "granite": GRANITE,
    "smollm3": SMOLLM3,
    "qwen": QWEN1,
    "qwen2": QWEN2,
    "qwen3": QWEN3,
    "qwen3_moe": QWEN3_MOE,
    "ergo": ERGO,
    "mixtral": MIXTRAL,
    "qwen3_5_text": QWEN35,
    "qwen3_5": QWEN35_WHOLE,
    "qwen3_5_moe_text": QWEN35_MOE,
    "qwen3_5_moe": QWEN35_MOE_WHOLE,
    "qwen4exp_text": QWEN4EXP,
    "qwen4exp": QWEN4EXP_WHOLE,
    "qwen4_moe_text": QWEN4EXP_WHOLE,
    "qwen4_moe": QWEN4EXP_WHOLE,
    "lfm2": LFM2,
    "lfm3": LFM3,
    "gemma2": GEMMA2,
    "gemma3_text": GEMMA3,
    "gemma3": GEMMA3_WHOLE,
    "gemma4_text": GEMMA4,
    "gemma4": GEMMA4_WHOLE,
    "gemma4_unified_text": GEMMA4._replace(gguf=None),
    "gemma4_unified": GEMMA4_WHOLE,
    "spark2_5": SPARK,
    "plamo3": PLAMO3,
    "bitnet": BITNET,
    "phi3": PHI3,
    "stablelm": STABLELM,
    "gpt2": GPT2,
    "gpt_neox": NEOX,
    "deepseek_v2": DEEPSEEK_MLA,
    "llama4_text": LLAMA4,
    "rwkv7": RWKV7,
    "gpt_oss": GPT_OSS,
}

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
    "Llama4ForCausalLM": "llama4_text",
    "Llama4ForConditionalGeneration": "llama4_text",
    "Rwkv7ForCausalLM": "rwkv7",
    "GptOssForCausalLM": "gpt_oss",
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


def by_gguf(families: Mapping[str, Family]) -> dict[str, tuple[str, Family]]:
    """A GGUF's general.architecture: the model_type its config.json has, and its family. A family that is another's
    _replace() has that one's GGUF name until it says its own (gguf=None where it has none): two with one name would
    leave the later in this table and the earlier unreachable, so that is refused here and not left to be found."""
    table: dict[str, tuple[str, Family]] = {}
    for model_type, family in families.items():
        if family.gguf:
            if family.gguf in table:
                raise ValueError(f"{model_type} and {table[family.gguf][0]} are both the GGUF architecture {family.gguf}")
            table[family.gguf] = (model_type, family)
    return table


GGUF = by_gguf(FAMILIES)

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
    "granite3": "granite",
    "granite-3": "granite",
    "gpt-2": "gpt2",
    "gpt_neox": "gptneox",
    "pythia": "gptneox",
    "deepseek_v2": "deepseek2",
    "deepseek-v2": "deepseek2",
    "stable-lm": "stablelm",
    "stablelm2": "stablelm",
    "plamo-3": "plamo3",
    "gpt_oss": "gpt-oss",
    "gptoss": "gpt-oss",
}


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
    if not isinstance(arch, str) or limit <= 0:
        return []
    cleaned = arch.strip()
    if not cleaned:
        return []

    best: dict[str, ArchitectureSuggestion] = {}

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
        priority = {"exact": 4, "normalized": 3, "prefix": 2, "fuzzy": 1}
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
    arch_candidates: list[tuple[str, str, str, str]] = []
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        arch_stem, _ = _strip_hf_suffix(norm_arch)
        arch_candidates.append((arch_name, mtype, norm_arch, arch_stem))

    for arch_name, mtype, norm_arch, arch_stem in arch_candidates:
        full_ratio = difflib.SequenceMatcher(None, norm_query, norm_arch).ratio()
        stem_ratio = difflib.SequenceMatcher(None, stem_query, arch_stem).ratio()
        if query_had_suffix:
            # Require the model-name stem itself to match closely so unrelated *ForCausalLM names do not falsely match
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

    priority = {"exact": 4, "normalized": 3, "prefix": 2, "fuzzy": 1}
    ranked = sorted(best.values(), key=lambda item: (-priority[item.match_kind], -item.confidence, item.model_type))
    return ranked[:limit]


def extract_architectures(config: Mapping[str, Any]) -> tuple[list[str], str | None]:
    """T1586: Extract valid non-empty strings from `config['architectures']` and return any format warning."""
    if "architectures" not in config or config["architectures"] is None:
        return [], None
    raw = config["architectures"]
    if not isinstance(raw, (list, tuple)):
        return [], f"config.json 'architectures' must be a list of strings (got {type(raw).__name__})"
    if len(raw) == 0:
        return [], "config.json 'architectures' is an empty list"

    valid: list[str] = []
    malformed_count = 0
    for item in raw:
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


def resolve_gguf_arch(arch: str | None) -> str | None:
    """Resolve a GGUF `general.architecture` string (including community aliases) to a canonical `GGUF` key."""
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
    return mapped if mapped in GGUF else None


# A form says its layout (FORM's "arch"), not its model: the family whose sources and prefix are the layout's
# (the first of a layout's families in the table)
LAYOUTS = {family.arch: family for family in reversed(FAMILIES.values())}


def family_of(config: Mapping[str, Any]) -> Family:
    """The family of a config.json, by its model_type. One of no family the converter knows is read as a Llama here
    (as its layout and the forward pass read an unknown arch) and refused by check_config()."""
    model_type = config.get("model_type")
    return FAMILIES.get(model_type, LLAMA) if isinstance(model_type, str) else LLAMA


def of_layout(arch: str) -> Family:
    """The family that stands for a layout, for what is asked of a form alone (conversion_plan(), name_prefix()). T393:
    a name that is no layout's is refused in the engine's words (layout_of()), as every other way in refuses it, not
    read as a Llama."""
    layout_of(arch)
    return LAYOUTS[arch]


def titles(families: Iterable[Family]) -> list[str]:
    """Their titles, each once, in their order: what a refusal names, and the page's list of what a repository may be of
    (T309: python_facts.py writes those of FAMILIES for the page, and tests/checks/docs-check.ts holds README's to them)."""
    return list(dict.fromkeys(family.title for family in families))


def named(families: Iterable[Family]) -> str:
    """Their titles as a refusal lists them: "A, B and C"."""
    *rest, last = titles(families)
    return f"{', '.join(rest)} and {last}" if rest else last
