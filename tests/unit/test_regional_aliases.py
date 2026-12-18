"""Unit tests for T3124: regional & domain-specific model family compatibility aliases."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    format_unknown_architecture_warning,
    resolve_gguf_arch,
    suggest_family_for_architecture,
)

REGIONAL_HF_ARCHITECTURES: dict[str, str] = {
    "SolarForCausalLM": "llama",
    "AyaForCausalLM": "cohere",
    "Aya23ForCausalLM": "cohere",
    "AyaExpanseForCausalLM": "cohere2",
    "MegrezForCausalLM": "llama",
    "SkyworkForCausalLM": "llama",
    "BlueLMForCausalLM": "llama",
    "OrionForCausalLM": "llama",
    "AquilaForCausalLM": "llama",
}

REGIONAL_GGUF_ALIASES: dict[str, str] = {
    "solar": "llama",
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
}

# T3137.1.3: yuan2, telechat, and map_neo graduated from T3124 deferred list to dedicated families.
DEDICATED_REGIONAL_GGUF: dict[str, str] = {
    "yuan2": "yuan2",
    "yuan": "yuan2",
    "telechat": "telechat",
    "telechat2": "telechat",
    "map_neo": "map_neo",
    "map-neo": "map_neo",
}

DEDICATED_REGIONAL_HF_ARCHES: dict[str, str] = {
    "YuanForCausalLM": "yuan2",
    "TelechatForCausalLM": "telechat",
    "TeleChat2ForCausalLM": "telechat",
    "MapNeoForCausalLM": "map_neo",
}


@pytest.mark.parametrize(("arch_name", "expected_family"), list(REGIONAL_HF_ARCHITECTURES.items()))
def test_regional_known_architectures_registered(arch_name: str, expected_family: str) -> None:
    assert arch_name in KNOWN_ARCHITECTURES
    assert KNOWN_ARCHITECTURES[arch_name] == expected_family
    assert expected_family in FAMILIES


@pytest.mark.parametrize(("arch_name", "expected_family"), list(REGIONAL_HF_ARCHITECTURES.items()))
def test_regional_architectures_exact_suggestion_and_no_warning(
    arch_name: str,
    expected_family: str,
) -> None:
    assert format_unknown_architecture_warning({"architectures": [arch_name]}) is None
    suggestions = suggest_family_for_architecture(arch_name)
    assert suggestions, f"Expected exact suggestion for {arch_name!r}"
    assert suggestions[0].model_type == expected_family
    assert suggestions[0].match_kind == "exact"
    assert suggestions[0].confidence == 1.0


@pytest.mark.parametrize(("alias", "expected_gguf"), list(REGIONAL_GGUF_ALIASES.items()))
def test_regional_gguf_aliases_resolve_to_canonical_gguf(alias: str, expected_gguf: str) -> None:
    assert alias in GGUF_ARCH_ALIASES
    assert GGUF_ARCH_ALIASES[alias] == expected_gguf
    assert expected_gguf in GGUF
    assert resolve_gguf_arch(alias) == expected_gguf
    assert resolve_gguf_arch(alias.upper()) == expected_gguf
    assert resolve_gguf_arch(f"  {alias}  ") == expected_gguf


@pytest.mark.parametrize(("arch", "expected_gguf"), list(DEDICATED_REGIONAL_GGUF.items()))
def test_dedicated_regional_families_resolve_in_gguf(arch: str, expected_gguf: str) -> None:
    assert expected_gguf in GGUF
    assert resolve_gguf_arch(arch) == expected_gguf
    assert resolve_gguf_arch(arch.upper()) == expected_gguf


@pytest.mark.parametrize(("arch_name", "expected_family"), list(DEDICATED_REGIONAL_HF_ARCHES.items()))
def test_dedicated_regional_hf_architectures_registered(arch_name: str, expected_family: str) -> None:
    assert KNOWN_ARCHITECTURES[arch_name] == expected_family
    assert expected_family in FAMILIES
    assert format_unknown_architecture_warning({"architectures": [arch_name]}) is None
