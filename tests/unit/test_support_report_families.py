"""T3112: Unit tests for family category classification and capability badges in support_report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.families import FAMILIES
from engine.support_report import (
    FAMILY_CATEGORIES,
    build_support_report,
    classify_model_family,
    describe_model_family,
    family_capability_badges,
    format_support_report_markdown,
)


def test_every_registered_family_has_valid_category_and_report() -> None:
    """Every model_type in FAMILIES classifies into FAMILY_CATEGORIES and builds a valid report."""
    assert len(FAMILIES) > 0
    unclassified: list[str] = []
    for model_type in FAMILIES:
        category = classify_model_family(model_type)
        if category not in FAMILY_CATEGORIES:
            unclassified.append(f"{model_type} -> {category}")
            continue
        badges = family_capability_badges(model_type)
        assert badges, f"expected non-empty capability badges for {model_type}"
        assert len(badges) == len(set(badges)), f"duplicate badges for {model_type}: {badges}"

        report = build_support_report(
            model={"active_model_id": f"test-{model_type}", "backend": "webgpu", "family": model_type},
            generated_at="2026-12-17T00:00:00Z",
        )
        assert report["model"]["family"] == model_type.lower()
        assert report["model"]["category"] == category
        assert report["model"]["capability_badges"] == badges
        json.dumps(report, allow_nan=False)

        md = format_support_report_markdown(report)
        assert f"`{model_type.lower()}` ({category})" in md
        for badge in badges:
            assert badge in md

    assert not unclassified, f"Unclassified FAMILIES entries: {unclassified}"


def test_all_seven_categories_and_representative_families() -> None:
    """Each of the 7 required categories maps representative families accurately."""
    expected = {
        "generative": ("llama", "qwen3", "deepseek_v3", "bitnet"),
        "encoder": ("bert", "modernbert", "xlm_roberta", "bge_m3"),
        "seq2seq": ("t5", "mt5", "bart", "marian"),
        "vlm": ("qwen2_vl", "qwen3_vl", "mllama", "kimi_vl", "gemma3", "qwen3_5"),
        "audio": ("whisper", "moonshine", "lfm2_audio", "lfm3_audio"),
        "tts": ("outetts", "kokoro", "cosyvoice", "vocos"),
        "hybrid_ssm": ("falcon_h1", "nemotron_h", "jamba", "mamba2", "rwkv7", "lfm2"),
    }
    assert set(expected) == set(FAMILY_CATEGORIES)
    for category, families in expected.items():
        for family in families:
            assert classify_model_family(family) == category, f"{family} expected {category}"


def test_capability_badges_and_normalization() -> None:
    """Verify specialized badges (moe, mla, recurrent, quantized-native) and normalization."""
    assert "moe" in family_capability_badges("mixtral")
    assert "mla" in family_capability_badges("deepseek_v3")
    assert "moe" in family_capability_badges("deepseek_v3")
    assert "recurrent" in family_capability_badges("mamba2")
    assert "quantized-native" in family_capability_badges("bitnet")
    assert "audio" in family_capability_badges("lfm2_omni")

    # Hyphen/case/whitespace normalization
    assert describe_model_family("  XLM-RoBERTa  ") == {
        "model_type": "xlm_roberta",
        "category": "encoder",
        "capability_badges": ["embeddings", "bidirectional"],
    }

    # Unknown and empty inputs degrade gracefully without error
    assert classify_model_family("") == "unknown"
    assert classify_model_family(None) == "unknown"
    assert classify_model_family("nonexistent_arch_xyz") == "unknown"
    assert family_capability_badges("nonexistent_arch_xyz") == []

    # `model_type` alias in build_support_report(model=...)
    report = build_support_report(model={"model_type": "whisper", "backend": "wasm"})
    assert report["model"]["family"] == "whisper"
    assert report["model"]["category"] == "audio"
    assert "asr" in report["model"]["capability_badges"]
