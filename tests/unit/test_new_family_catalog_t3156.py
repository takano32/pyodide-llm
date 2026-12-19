"""tests/unit/test_new_family_catalog_t3156.py (T3156.2.2):
Unit tests verifying the 33 newly added Tier 1–3 new-family candidate entries in
`catalog/models.json`, their schema/semantic compliance, FAMILIES/LAYOUTS support,
`mmproj` / `task` metadata, license coverage, and split-catalog parity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "tests" / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import format_check
from convert.families import FAMILIES, GGUF_DELEGATES, normalize_model_type
from engine.layout import LAYOUTS

from scripts.build_catalog_split import INDEX_PATH, RECIPES_PATH
from scripts.verify_catalog import (
    CATALOG_PATH,
    PINNED_REV_RE,
    SCHEMA_PATH,
    VALID_TASKS,
    validate_against_schema,
    verify_catalog,
)

# Exact 33 entries added in T3156.2.2: (id, expected_architecture, expected_tier, expected_task_or_None)
T3156_NEW_MODELS: list[tuple[str, str, str, str | None]] = [
    # Tier 1 (12)
    ("hf-exaone-4.0-1.2b-q4", "exaone4", "Tier 1", None),
    ("hf-exaone-3.5-2.4b-instruct-q4", "exaone", "Tier 1", None),
    ("hf-olmo-2-0425-1b-instruct-q4", "olmo2", "Tier 1", None),
    ("hf-amd-olmo-1b-sft-dpo-q4", "olmo", "Tier 1", None),
    ("hf-falcon-h1-0.5b-instruct-q4", "falcon_h1", "Tier 1", None),
    ("hf-falcon-h1-1.5b-instruct-q4", "falcon_h1", "Tier 1", None),
    ("hf-ai21-jamba-reasoning-3b-q4", "jamba", "Tier 1", None),
    ("hf-glm-edge-1.5b-chat-q4", "glm4", "Tier 1", None),
    ("hf-internlm2.5-1.8b-chat-q3", "internlm2", "Tier 1", None),
    ("hf-tiny-aya-global-q4", "cohere2", "Tier 1", None),
    ("hf-mamba-130m", "mamba", "Tier 1", None),
    ("hf-mamba2-130m-q8", "mamba2", "Tier 1", None),
    # Tier 2 (11)
    ("hf-command-r7b-12-2024-q4", "cohere2", "Tier 2", None),
    ("hf-aya-expanse-8b-q4", "cohere", "Tier 2", None),
    ("hf-glm-4-9b-0414-q4", "glm4", "Tier 2", None),
    ("hf-olmoe-1b-7b-0125-instruct-q4", "olmoe", "Tier 2", None),
    ("hf-internlm3-8b-instruct-q4", "internlm3", "Tier 2", None),
    ("hf-bamba-9b-v2-q4ks", "bamba", "Tier 2", None),
    ("hf-smolvlm2-256m-video-instruct-q4", "smolvlm", "Tier 2", "vision"),
    ("hf-smolvlm-500m-instruct-q8", "idefics3", "Tier 2", "vision"),
    ("hf-qwen2.5-vl-3b-instruct-q4", "qwen2_5_vl", "Tier 2", "vision"),
    ("hf-internvl3-1b-instruct-q8", "internvl", "Tier 2", "vision"),
    ("hf-paligemma-3b-mix-224-q4", "paligemma", "Tier 2", "vision"),
    # Tier 3 (10)
    ("hf-bge-small-en-v1.5", "bert", "Tier 3", "embedding"),
    ("hf-nomic-embed-text-v1.5-q8", "nomic_bert", "Tier 3", "embedding"),
    ("hf-gte-modernbert-base", "modernbert", "Tier 3", "embedding"),
    ("hf-gte-modernbert-base-q8", "modernbert", "Tier 3", "embedding"),
    ("hf-bge-m3-q8", "bge_m3", "Tier 3", "embedding"),
    ("hf-bge-reranker-v2-m3-q4", "xlm_roberta", "Tier 3", "reranking"),
    ("hf-mdeberta-v3-base-mnli-xnli", "deberta_v2", "Tier 3", "reranking"),
    ("hf-flan-t5-small", "t5", "Tier 3", "seq2seq"),
    ("hf-bart-base", "bart", "Tier 3", "seq2seq"),
    ("hf-whisper-tiny", "whisper", "Tier 3", "audio"),
]


@pytest.fixture(scope="module")
def catalog_data() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def schema_data() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def test_all_t3156_tier1_to_3_models_present_and_schema_valid(
    catalog_data: dict[str, Any],
    schema_data: dict[str, Any],
) -> None:
    by_id = {m["id"]: m for m in catalog_data["models"]}
    licenses = catalog_data["licenses"]

    assert len(T3156_NEW_MODELS) == 33
    assert len(catalog_data["models"]) >= 2154

    for mid, expected_arch, tier, expected_task in T3156_NEW_MODELS:
        assert mid in by_id, f"{tier} model {mid!r} missing from catalog/models.json"
        entry = by_id[mid]

        # Schema compliance
        errs, _ = validate_against_schema(schema_data, schema_data["$defs"]["Entry"], entry, f"$.models[{mid}]")
        assert errs == [], f"{mid} failed schema validation: {errs}"

        # Required metadata
        assert entry["group"] == "hf"
        assert entry["architecture"] == expected_arch
        assert entry.get("task") == expected_task
        if expected_task is not None:
            assert expected_task in VALID_TASKS

        # Converter & layout support
        norm = normalize_model_type(expected_arch)
        assert norm in FAMILIES, f"{mid}: architecture {expected_arch!r} not in FAMILIES"
        fam = FAMILIES[norm]
        assert fam.arch in LAYOUTS, f"{mid}: layout {fam.arch!r} missing from LAYOUTS"
        has_gguf = bool(fam.gguf) or (
            norm in GGUF_DELEGATES and GGUF_DELEGATES[norm] in FAMILIES and bool(FAMILIES[GGUF_DELEGATES[norm]].gguf)
        )
        assert has_gguf, f"{mid}: architecture {expected_arch!r} has no GGUF route"

        # HF & license pinning
        hf = entry["hf"]
        assert PINNED_REV_RE.match(hf["revision"]), f"{mid}: unpinned revision {hf['revision']!r}"
        assert hf["repo"] in licenses and licenses[hf["repo"]].strip()
        assert isinstance(entry["download"], int) and entry["download"] > 0

        if expected_task == "vision":
            mmproj = hf.get("mmproj")
            assert isinstance(mmproj, dict), f"{mid}: vision entry missing hf.mmproj"
            assert PINNED_REV_RE.match(mmproj["revision"])
            assert mmproj["file"].endswith(".gguf")
            assert isinstance(mmproj["bytes"], int) and mmproj["bytes"] > 0
            assert mmproj["repo"] in licenses


def test_t3156_split_catalog_and_format_check_clean(catalog_data: dict[str, Any]) -> None:
    res = verify_catalog()
    assert res["totalModels"] == len(catalog_data["models"])
    assert format_check.UNCONVERTIBLE == {}

    index_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    recipes_data = json.loads(RECIPES_PATH.read_text(encoding="utf-8"))
    index_by_id = {m["id"]: m for m in index_data["models"]}

    for mid, _arch, _tier, expected_task in T3156_NEW_MODELS:
        assert mid in index_by_id, f"{mid} missing from catalog/generated/index.json"
        assert mid in recipes_data["recipes"], f"{mid} missing from catalog/generated/recipes.json"
        if expected_task == "vision":
            assert index_by_id[mid]["vision"] is True
            assert "vision" in index_by_id[mid]["tags"]
