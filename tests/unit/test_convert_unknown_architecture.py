"""Unit tests for T1586: approximate family suggestion & explicit warnings for unknown `architectures`."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.config import check_config
from convert.families import (
    FAMILIES,
    KNOWN_ARCHITECTURES,
    extract_architectures,
    format_unknown_architecture_warning,
    suggest_family_for_architecture,
)


def _valid_llama_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "llama",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 256,
        "max_position_embeddings": 128,
    }
    cfg.update(overrides)
    return cfg


def test_known_architectures_all_map_to_registered_families() -> None:
    assert len(KNOWN_ARCHITECTURES) >= 25
    for arch_name, model_type in KNOWN_ARCHITECTURES.items():
        assert model_type in FAMILIES, f"{arch_name} maps to unknown model_type {model_type!r}"


@pytest.mark.parametrize(
    "arch,expected_model_type",
    [
        ("LlamaForCausalLM", "llama"),
        ("Qwen3ForCausalLM", "qwen3"),
        ("Gemma3ForConditionalGeneration", "gemma3"),
        ("Lfm2ForCausalLM", "lfm2"),
        ("StableLmForCausalLM", "stablelm"),
        ("GPTNeoXForCausalLM", "gpt_neox"),
        ("qwen2", "qwen2"),
    ],
)
def test_exact_architecture_matches(arch: str, expected_model_type: str) -> None:
    matches = suggest_family_for_architecture(arch)
    assert matches, f"Expected exact match for {arch!r}"
    assert matches[0].model_type == expected_model_type
    assert matches[0].match_kind == "exact"
    assert matches[0].confidence == 1.0


@pytest.mark.parametrize(
    "arch,expected_model_type",
    [
        ("llama_for_causal_lm", "llama"),
        ("QWEN2FORCAUSALLM", "qwen2"),
        ("gpt-neox", "gpt_neox"),
        ("LlamaForSequenceClassification", "llama"),
    ],
)
def test_normalized_and_alias_architecture_matches(arch: str, expected_model_type: str) -> None:
    matches = suggest_family_for_architecture(arch)
    assert matches, f"Expected normalized match for {arch!r}"
    assert matches[0].model_type == expected_model_type
    assert matches[0].confidence >= 0.9


@pytest.mark.parametrize(
    "typo_arch,expected_model_type",
    [
        ("LlamaForCauslLM", "llama"),
        ("LamaForCausalLM", "llama"),
        ("MistrlaForCausalLM", "mistral"),
        ("Gemm3ForCausalLM", "gemma3_text"),
        ("StabelLmForCausalLM", "stablelm"),
        ("Qwen3ForCauslaLM", "qwen3"),
        ("DeepsekV2ForCausalLM", "deepseek_v2"),
    ],
)
def test_close_typo_architecture_suggestions(typo_arch: str, expected_model_type: str) -> None:
    matches = suggest_family_for_architecture(typo_arch)
    assert matches, f"Expected fuzzy/normalized suggestion for typo {typo_arch!r}"
    suggested_types = [m.model_type for m in matches]
    assert expected_model_type in suggested_types, (
        f"Expected {expected_model_type!r} in suggestions for {typo_arch!r}, got {suggested_types}"
    )


@pytest.mark.parametrize(
    "variant_arch,expected_model_type",
    [
        ("LlamaForCausalLMv2", "llama"),
        ("Qwen3ForCausalLMCustom", "qwen3"),
        ("Mistral3ForCausalLM", "mistral3"),
        ("Gemma3ForCausalLMExperimental", "gemma3_text"),
        ("Lfm2ForCausalLMFast", "lfm2"),
        ("Qwen2_5ForCausalLM", "qwen2"),
    ],
)
def test_variant_suffix_architecture_suggestions(variant_arch: str, expected_model_type: str) -> None:
    matches = suggest_family_for_architecture(variant_arch)
    assert matches, f"Expected prefix/variant suggestion for {variant_arch!r}"
    assert matches[0].model_type == expected_model_type
    assert matches[0].match_kind in ("prefix", "normalized")


@pytest.mark.parametrize(
    "unknown_arch",
    [
        "QuantumNetForMaskedLM",
        "HyperSpaceForCausalLM",
        "CompletelyUnknownArchXYZ",
        "FoobarNet",
        "NebulaForConditionalGeneration",
    ],
)
def test_completely_unknown_architectures_have_no_false_positive_match(unknown_arch: str) -> None:
    matches = suggest_family_for_architecture(unknown_arch)
    assert matches == [], f"Unexpected false-positive suggestions for {unknown_arch!r}: {matches}"
    warning = format_unknown_architecture_warning({"architectures": [unknown_arch]})
    assert warning is not None
    assert unknown_arch in warning
    assert "no close supported family match found" in warning


def test_empty_and_malformed_architectures_handling() -> None:
    assert extract_architectures({}) == ([], None)
    assert extract_architectures({"architectures": None}) == ([], None)
    assert format_unknown_architecture_warning({}) is None
    assert format_unknown_architecture_warning({"architectures": ["LlamaForCausalLM"]}) is None

    # Empty list
    arches, issue = extract_architectures({"architectures": []})
    assert arches == []
    assert issue is not None and "empty list" in issue

    # Non-list types
    for bad in ("LlamaForCausalLM", 42, {"name": "LlamaForCausalLM"}):
        arches, issue = extract_architectures({"architectures": bad})
        assert arches == []
        assert issue is not None and "must be a list of strings" in issue

    # List containing only invalid/blank items
    arches, issue = extract_architectures({"architectures": [None, "", "   ", 99]})
    assert arches == []
    assert issue is not None and "no valid non-empty strings" in issue

    # Mixed valid + malformed entries
    arches, issue = extract_architectures({"architectures": ["LlamaForCausalLM", 123, "  "]})
    assert arches == ["LlamaForCausalLM"]
    assert issue is not None and "2 malformed/empty" in issue

    # Invalid/blank inputs to suggest_family_for_architecture
    assert suggest_family_for_architecture("") == []
    assert suggest_family_for_architecture("   ") == []
    assert suggest_family_for_architecture("LlamaForCausalLM", limit=0) == []
    assert suggest_family_for_architecture(None) == []  # type: ignore[arg-type]


def test_check_config_surfaces_suggestions_on_unknown_model_type_and_warns_on_known() -> None:
    # Unknown model_type with typo architecture -> ValueError includes actionable suggestion
    with pytest.raises(ValueError) as exc_info:
        check_config({"model_type": "custom_llama", "architectures": ["LlamaForCauslLM"]})
    msg = str(exc_info.value)
    assert "unknown architecture 'LlamaForCauslLM'" in msg
    assert "LlamaForCausalLM" in msg
    assert "model_type='llama'" in msg

    # Unknown model_type with completely unknown architecture -> ValueError explicitly notes no close match
    with pytest.raises(ValueError) as exc_unknown:
        check_config({"model_type": "foobar", "architectures": ["FoobarNet"]})
    assert "no close supported family match found" in str(exc_unknown.value)

    # Known model_type with exact known architecture -> passes with zero warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_config(_valid_llama_config(architectures=["LlamaForCausalLM"]))
    assert caught == []

    # Known model_type with variant/typo architecture -> passes with explicit UserWarning
    with pytest.warns(UserWarning, match="LlamaForCausalLMv2"):
        check_config(_valid_llama_config(architectures=["LlamaForCausalLMv2"]))

    # Known model_type with malformed architectures -> passes with explicit UserWarning
    with pytest.warns(UserWarning, match="must be a list of strings"):
        check_config(_valid_llama_config(architectures="LlamaForCausalLM"))
