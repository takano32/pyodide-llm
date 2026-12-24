"""tests/unit/test_t3142_catalog_audit.py (T3142.1.1–T3142.2.2):
Comprehensive offline catalog audit and batch verification suite covering:
  - T3142.1.1 / T3142.1.2: `task` schema & semantic validation (`verify_catalog.py`,
    `catalog/schema.json`, `src/models/builders.ts`, `tests/eval/format_check.py`) and
    T3113 Tier 1/2/3 verified candidate registry audit.
  - T3142.1.3: Uncataloged `FAMILIES` candidate inventory, `hf-japanese-gpt-neox-3.6b-instruction-ppo`
    BOS/template/UNMEASURED verification, and `LENIENT` + curated `format_check.py` tables audit.
  - T3142.2.1 / T3142.2.2: Full offline audit of all 25 architecture groups and all 2,121+
    entries in `catalog/models.json` for template, BOS, OPFS/memory budget, license,
    header/layout consistency, split-index parity, and zero-error `verify_catalog.py` compliance.
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
from collections import defaultdict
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

from scripts.build_catalog_split import (
    DEVICE_CLASS_IPHONE_SE_MAX,
    INDEX_PATH,
    RECIPES_PATH,
    derive_device_class,
    reconstruct_catalog,
    split_catalog,
)
from scripts.verify_catalog import (
    CATALOG_PATH,
    PINNED_REV_RE,
    SCHEMA_PATH,
    VALID_TASKS,
    validate_against_schema,
    validate_catalog_licenses_and_attributions,
    validate_catalog_semantics,
    verify_catalog,
)

CANDIDATES_DOC = ROOT / "docs" / "notes" / "new-family-catalog-candidates.md"
BUILDERS_TS = ROOT / "src" / "models" / "builders.ts"

# Catalog-level architecture shorthands mapped to their canonical FAMILIES key.
CATALOG_ARCH_ALIASES: dict[str, str] = {
    "minicpm": "llama",
    "qwen4": "qwen4exp_text",
    "inkling2_loop": "llama",  # T3179: dedicated looped MoE engine in engine/inkling2_loop.py
}


def _resolve_catalog_arch(arch: str) -> str | None:
    return normalize_model_type(CATALOG_ARCH_ALIASES.get(arch, arch))

EXPECTED_TASKS = frozenset(
    {
        "text-generation",
        "vision",
        "audio",
        "embedding",
        "reranking",
        "seq2seq",
        "translation",
        "tts",
    }
)


@pytest.fixture(scope="module")
def catalog_data() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def schema_data() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# T3142.1.1 & T3142.1.2: `task` schema SSOT & T3113 candidate registry audit
# ---------------------------------------------------------------------------


def test_task_schema_definition_and_ssot_parity(schema_data: dict[str, Any]) -> None:
    task_def = schema_data["$defs"]["Task"]
    assert task_def["type"] == "string"
    assert frozenset(task_def["enum"]) == EXPECTED_TASKS
    assert schema_data["$defs"]["SharedEntry"]["properties"]["task"] == {"$ref": "#/$defs/Task"}

    assert EXPECTED_TASKS == VALID_TASKS
    assert EXPECTED_TASKS == format_check.VALID_TASKS

    builders_src = BUILDERS_TS.read_text(encoding="utf-8")
    assert "export type ModelTask =" in builders_src
    assert "task?: ModelTask;" in builders_src
    for task in EXPECTED_TASKS:
        assert f'"{task}"' in builders_src, f"ModelTask in builders.ts missing {task!r}"


@pytest.mark.parametrize("task", sorted(EXPECTED_TASKS))
def test_task_schema_and_semantic_validation_accepts_all_valid_tasks(
    catalog_data: dict[str, Any],
    schema_data: dict[str, Any],
    task: str,
) -> None:
    sample_entry = copy.deepcopy(catalog_data["models"][0])
    sample_entry["task"] = task

    schema_errs, _ = validate_against_schema(
        schema_data, schema_data["$defs"]["Entry"], sample_entry, f"$.models[{sample_entry['id']}]"
    )
    assert schema_errs == [], f"schema rejected valid task {task!r}: {schema_errs}"

    mini_catalog = {
        "version": catalog_data["version"],
        "defaultModel": sample_entry["id"],
        "groups": catalog_data["groups"],
        "formerIds": {},
        "licenses": {
            repo: catalog_data["licenses"][repo]
            for repo in (
                sample_entry.get("source"),
                sample_entry.get("original"),
                (sample_entry.get("hf") or {}).get("repo"),
                ((sample_entry.get("hf") or {}).get("vocabulary") or {}).get("repo"),
                ((sample_entry.get("hf") or {}).get("mmproj") or {}).get("repo"),
            )
            if isinstance(repo, str) and repo in catalog_data["licenses"]
        },
        "notices": {},
        "licenseTexts": {},
        "models": [sample_entry],
    }
    sem_errs = validate_catalog_semantics(mini_catalog)
    assert sem_errs == [], f"semantics rejected valid task {task!r}: {sem_errs}"


@pytest.mark.parametrize("bad_task", ["", "chat", "asr", "TEXT-GENERATION", "image-generation", None, 123])
def test_task_schema_and_semantic_validation_rejects_invalid_tasks(
    catalog_data: dict[str, Any],
    schema_data: dict[str, Any],
    bad_task: Any,
) -> None:
    sample_entry = copy.deepcopy(catalog_data["models"][0])
    sample_entry["task"] = bad_task

    schema_errs, _ = validate_against_schema(
        schema_data, schema_data["$defs"]["Entry"], sample_entry, f"$.models[{sample_entry['id']}]"
    )
    assert schema_errs, f"schema unexpectedly accepted invalid task {bad_task!r}"

    mini_catalog = {
        "version": catalog_data["version"],
        "defaultModel": sample_entry["id"],
        "groups": catalog_data["groups"],
        "formerIds": {},
        "licenses": {},
        "notices": {},
        "licenseTexts": {},
        "models": [sample_entry],
    }
    sem_errs = validate_catalog_semantics(mini_catalog)
    assert any(f"{sample_entry['id']}.task:" in e for e in sem_errs), (
        f"semantic check did not flag invalid task {bad_task!r}: {sem_errs}"
    )


def test_format_check_task_routing() -> None:
    for non_chat in ("embedding", "reranking", "seq2seq", "translation", "audio", "tts"):
        entry = {"id": f"hf-sample-{non_chat}", "task": non_chat, "options": {"bos": 1}}
        assert not format_check.is_chat_task(entry)
        assert not format_check.has_curated_format(entry)

        templated = {"id": f"hf-sample-{non_chat}-tpl", "task": non_chat, "template": "{prompt}"}
        assert format_check.is_chat_task(templated)
        assert format_check.has_curated_format(templated)

    for chat_task in ("text-generation", "vision"):
        entry = {"id": f"hf-sample-{chat_task}", "task": chat_task, "template": "{prompt}"}
        assert format_check.is_chat_task(entry)
        assert format_check.has_curated_format(entry)

    with pytest.raises(ValueError, match="unsupported task"):
        format_check.is_chat_task({"id": "hf-bad-task", "task": "invalid-task"})


def test_t3113_candidate_registry_verified_metadata_and_exclusions(catalog_data: dict[str, Any]) -> None:
    assert CANDIDATES_DOC.is_file(), f"missing T3113 candidate doc: {CANDIDATES_DOC}"
    doc_text = CANDIDATES_DOC.read_text(encoding="utf-8")

    # Tier 1 / 2 / 3 summary must be documented
    for tier_label in ("Tier 1", "Tier 2", "Tier 3"):
        assert tier_label in doc_text, f"T3113 doc missing {tier_label}"

    # Every candidate row in Section 2 has a 40-char lowercase hex SHA, positive bytes, and gated=false
    sha_row_re = re.compile(
        r"^\|\s*`([^`]+)`[^|]*\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{40})`\s*\|[^|]*\|[^|]*\|\s*([0-9,]+)"
        r"[^|]*\|\s*([^|]+)\|\s*`false`\s*\|",
    )
    candidate_rows = []
    for line in doc_text.splitlines():
        m = sha_row_re.match(line.strip())
        if m:
            fam_key, repo_id, sha, size_str, lic = m.groups()
            byte_size = int(size_str.replace(",", ""))
            assert PINNED_REV_RE.match(sha), f"invalid SHA for {repo_id}: {sha}"
            assert byte_size > 0, f"non-positive size for {repo_id}"
            assert lic.strip(), f"empty license for {repo_id}"
            candidate_rows.append((fam_key, repo_id, sha))

    assert len(candidate_rows) >= 30, f"expected >= 30 verified T3113 candidate rows, found {len(candidate_rows)}"

    # Excluded / gated / HTTP 401 repositories from Section 3 must not appear in live catalog/models.json
    excluded_repos = {
        "CohereLabs/c4ai-command-r7b-12-2024",
        "CohereLabs/aya-expanse-8b",
        "CohereLabs/tiny-aya-global",
        "google/recurrentgemma-2b-it",
        "google/paligemma-3b-pt-224",
        "google/paligemma2-3b-pt-224",
        "bartowski/allenai_OLMo-2-0425-1B-Instruct-GGUF",
        "bartowski/OLMoE-1B-7B-0125-Instruct-GGUF",
        "bartowski/ibm-ai-platform_Bamba-9B-v2-GGUF",
        "anton-l/mamba2-130m-hf",
        "irafm-llm/Recurrent-Gemma-2-2b",
        "Pro-Balak/paligemma2-3b-pt-224-gguf",
    }
    catalog_repos: set[str] = set()
    for entry in catalog_data["models"]:
        hf = entry.get("hf")
        if isinstance(hf, dict):
            if isinstance(hf.get("repo"), str):
                catalog_repos.add(hf["repo"])
            for sub in ("vocabulary", "mmproj"):
                sub_obj = hf.get(sub)
                if isinstance(sub_obj, dict) and isinstance(sub_obj.get("repo"), str):
                    catalog_repos.add(sub_obj["repo"])

    leaked = sorted(excluded_repos & catalog_repos)
    assert not leaked, f"excluded/gated/401 repos present in catalog/models.json: {leaked}"


# ---------------------------------------------------------------------------
# T3142.1.3: Uncataloged FAMILIES, hf-japanese-gpt-neox-3.6b BOS, LENIENT audit
# ---------------------------------------------------------------------------


def test_uncataloged_families_inventory_and_layout_routing(catalog_data: dict[str, Any]) -> None:
    cataloged_norm: set[str] = set()
    for entry in catalog_data["models"]:
        arch = entry["architecture"]
        norm = _resolve_catalog_arch(arch)
        assert norm is not None and norm in FAMILIES, f"{entry['id']}: architecture {arch!r} not in FAMILIES"
        cataloged_norm.add(norm)

    uncataloged = sorted(set(FAMILIES.keys()) - cataloged_norm)
    assert len(cataloged_norm) + len(uncataloged) == len(FAMILIES)
    assert len(uncataloged) >= 100, f"expected >= 100 uncataloged FAMILIES, got {len(uncataloged)}"

    # Every uncataloged family must still have a valid layout and GGUF (direct or delegated) route
    for fam_key in uncataloged:
        fam = FAMILIES[fam_key]
        assert fam.arch in LAYOUTS, f"uncataloged family {fam_key!r} arch {fam.arch!r} missing from LAYOUTS"
        has_gguf = bool(fam.gguf) or (
            fam_key in GGUF_DELEGATES
            and GGUF_DELEGATES[fam_key] in FAMILIES
            and bool(FAMILIES[GGUF_DELEGATES[fam_key]].gguf)
        )
        assert has_gguf, f"uncataloged family {fam_key!r} has neither direct GGUF nor valid GGUF_DELEGATES target"

    # Key T3113 target families must exist in FAMILIES and be tracked in the uncataloged inventory
    t3113_families = {
        "cohere",
        "cohere2",
        "glm4",
        "chatglm",
        "exaone",
        "exaone4",
        "olmo",
        "olmo2",
        "olmoe",
        "internlm2",
        "internlm3",
        "mamba",
        "mamba2",
        "falcon_h1",
        "jamba",
        "bamba",
        "recurrent_gemma",
        "bert",
        "nomic_bert",
        "modernbert",
        "bge_m3",
        "xlm_roberta",
        "deberta_v2",
        "t5",
        "bart",
        "nllb",
        "smolvlm",
        "idefics3",
        "paligemma",
        "qwen2_5_vl",
        "internvl",
        "whisper",
        "kokoro",
    }
    missing_from_registry = sorted(t3113_families - set(FAMILIES.keys()))
    assert not missing_from_registry, f"T3113 target families missing from FAMILIES: {missing_from_registry}"
    for fam_key in sorted(t3113_families):
        assert fam_key in uncataloged or fam_key in cataloged_norm


def test_hf_japanese_gpt_neox_3_6b_bos_and_format_config(catalog_data: dict[str, Any]) -> None:
    by_id = {m["id"]: m for m in catalog_data["models"]}
    mid = "hf-japanese-gpt-neox-3.6b-instruction-ppo"
    assert mid in by_id, f"{mid} missing from catalog/models.json"
    entry = by_id[mid]

    assert entry["architecture"] == "gpt_neox"
    assert entry["hf"]["repo"] == "rinna/japanese-gpt-neox-3.6b-instruction-ppo"
    assert entry["hf"]["revision"] == "018e1f11cfe7ceeaad26c5c6f7dc570281516a51"
    assert entry["hf"]["tokenizer"] == "spiece.model"
    assert entry["options"]["bos"] == 2
    assert entry["options"]["replaced"] == [["\n", "<NL>"]]
    assert entry["template"] == "ユーザー: {prompt}<NL>システム: "

    # T3090 invariant: remains in UNMEASURED (not LENIENT), synced with CARDS / CARDS_SPIECE / CARD_REPLACES
    assert mid in format_check.UNMEASURED
    assert mid not in format_check.LENIENT
    assert format_check.UNCONVERTIBLE == {}
    assert format_check.CARDS[mid] == entry["template"]
    assert mid in format_check.CARDS_SPIECE
    assert [list(pair) for pair in format_check.CARD_REPLACES[mid]] == entry["options"]["replaced"]

    # BOS matching policy: 1 prepended <s> (id=2) is allowed under UNMEASURED, doubled leading token is rejected
    real_ids = [6822, 100, 200]
    assert format_check.ids_match(mid, [2, *real_ids], real_ids)
    assert not format_check.ids_match(mid, [6822, *real_ids], real_ids)
    assert not format_check.ids_match(mid, [2, 2, *real_ids], [2, *real_ids])


def test_lenient_and_format_check_tables_audit(catalog_data: dict[str, Any]) -> None:
    by_id = {m["id"]: m for m in catalog_data["models"]}
    all_ids = set(by_id.keys())

    # LENIENT and UNMEASURED must be disjoint
    assert not (set(format_check.LENIENT) & set(format_check.UNMEASURED))

    # Every LENIENT key must resolve to >= 1 active catalog entry with documented measurement rationale
    task_or_pct_re = re.compile(r"(T\d+|%)")
    for key, reason in format_check.LENIENT.items():
        assert isinstance(reason, str) and reason.strip(), f"empty LENIENT reason for {key!r}"
        assert task_or_pct_re.search(reason), f"LENIENT reason for {key!r} missing task/measurement citation: {reason!r}"

        matched = [mid for mid in all_ids if mid.startswith(key)] if key.endswith("-") else ([key] if key in by_id else [])
        assert matched, f"stale LENIENT key {key!r} matches no catalog entry"

        curated_count = 0
        for mid in matched:
            entry = by_id[mid]
            assert "hf" in entry, f"LENIENT entry {mid} is not an HF model"
            assert format_check.lenient(mid) == reason
            if format_check.has_curated_format(entry):
                curated_count += 1
            elif not key.endswith("-"):
                raise AssertionError(f"exact LENIENT entry {mid} lacks curated format")
            # Doubled leading token must always fail ids_match even for LENIENT entries
            assert not format_check.ids_match(mid, [151644, 151644, 872], [151644, 872])
        assert curated_count >= 1, f"LENIENT key {key!r} has no curated entries"

    # Audit all curated format_check tables for stale/orphaned IDs
    curated_tables: dict[str, Any] = {
        "SYSTEM": format_check.SYSTEM,
        "SENTENCEPIECE": format_check.SENTENCEPIECE,
        "TOKENIZERS": format_check.TOKENIZERS,
        "KNOWN": format_check.KNOWN,
        "UNMEASURED": format_check.UNMEASURED,
        "TEMPLATE_SAYS": format_check.TEMPLATE_SAYS,
        "CARDS": format_check.CARDS,
        "CARDS_SPIECE": format_check.CARDS_SPIECE,
        "CARD_REPLACES": format_check.CARD_REPLACES,
        "BOS_PIECES": format_check.BOS_PIECES,
        "UNCONVERTIBLE": format_check.UNCONVERTIBLE,
    }
    for table_name, table in curated_tables.items():
        for mid in table:
            assert mid in by_id, f"stale ID {mid!r} in format_check.{table_name}"


# ---------------------------------------------------------------------------
# T3142.2.1 & T3142.2.2: All 25 architecture groups & all 2,121+ entries audit
# ---------------------------------------------------------------------------


def test_all_25_architecture_groups_header_and_layout_consistency(catalog_data: dict[str, Any]) -> None:
    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in catalog_data["models"]:
        by_arch[entry["architecture"]].append(entry)

    assert len(by_arch) >= 25, f"expected >= 25 architecture groups, found {len(by_arch)}"
    assert len(catalog_data["models"]) >= 2121

    for arch, entries in sorted(by_arch.items()):
        norm = _resolve_catalog_arch(arch)
        assert norm is not None and norm in FAMILIES, f"architecture group {arch!r} failed FAMILIES lookup"
        fam = FAMILIES[norm]
        assert fam.arch in LAYOUTS, f"architecture group {arch!r} (arch={fam.arch!r}) missing from engine.layout.LAYOUTS"

        layout_spec = LAYOUTS[fam.arch]
        assert layout_spec is not None, f"empty layout spec for {fam.arch!r}"

        has_gguf = bool(fam.gguf) or (
            norm in GGUF_DELEGATES
            and GGUF_DELEGATES[norm] in FAMILIES
            and bool(FAMILIES[GGUF_DELEGATES[norm]].gguf)
        )
        assert has_gguf, f"architecture group {arch!r} lacks direct or delegated GGUF routing"

        for entry in entries:
            mid = entry["id"]
            params_b = entry["params_b"]
            ctx_len = entry["context_length"]
            assert isinstance(params_b, (int, float)) and not isinstance(params_b, bool)
            assert math.isfinite(params_b) and params_b > 0, f"{mid}: invalid params_b={params_b!r}"
            assert isinstance(ctx_len, int) and not isinstance(ctx_len, bool) and ctx_len >= 128, (
                f"{mid}: invalid context_length={ctx_len!r}"
            )


def test_all_entries_template_and_bos_invariants(catalog_data: dict[str, Any]) -> None:
    for entry in catalog_data["models"]:
        mid = entry["id"]
        opts = entry.get("options", {})
        tpl = entry.get("template")

        if tpl is not None:
            assert isinstance(tpl, str)
            assert "{prompt" in tpl, f"{mid}: template missing {{prompt}} placeholder: {tpl!r}"
            rendered = format_check.filled(tpl, "Hello")
            assert "Hello" in rendered, f"{mid}: filled(template, 'Hello') lost prompt"
            assert "{prompt" not in rendered, f"{mid}: unexpanded prompt placeholder in {rendered!r}"

        if "bos" in opts:
            bos = opts["bos"]
            assert isinstance(bos, int) and not isinstance(bos, bool) and bos >= 0, (
                f"{mid}: invalid options.bos={bos!r}"
            )

        if "stop_tokens" in opts:
            stops = opts["stop_tokens"]
            assert isinstance(stops, list)
            assert all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in stops), (
                f"{mid}: invalid stop_tokens={stops!r}"
            )
            assert len(stops) == len(set(stops)), f"{mid}: duplicate stop_tokens={stops!r}"

        if "replaced" in opts:
            replaced = opts["replaced"]
            assert isinstance(replaced, list)
            for pair in replaced:
                assert isinstance(pair, list) and len(pair) == 2, f"{mid}: malformed replaced pair {pair!r}"
                assert isinstance(pair[0], str) and pair[0] and isinstance(pair[1], str), (
                    f"{mid}: invalid replaced pair {pair!r}"
                )

        if entry.get("pfml"):
            assert tpl is None, f"{mid}: PFML3 entry must not also define template"
            assert "bos" in opts, f"{mid}: PFML3 entry must declare options.bos"

        if "translation" in entry:
            assert tpl is None, f"{mid}: Marian translation entry must not define template"
            trans = entry["translation"]
            for req in ("folder", "model", "source", "target", "from", "to"):
                assert isinstance(trans.get(req), str) and trans[req].strip(), (
                    f"{mid}: translation.{req} must be non-empty string"
                )


def test_all_entries_opfs_budget_and_device_tier_invariants(catalog_data: dict[str, Any]) -> None:
    valid_tiers = {"iphone-se", "android-8gb", "desktop-gpu"}
    tier_counts: dict[str, int] = defaultdict(int)
    default_id = catalog_data["defaultModel"]

    for entry in catalog_data["models"]:
        mid = entry["id"]
        if "hf" in entry:
            size_bytes = entry["download"]
        else:
            size_bytes = entry["bytes"]

        assert isinstance(size_bytes, int) and not isinstance(size_bytes, bool) and size_bytes > 0, (
            f"{mid}: invalid primary byte size {size_bytes!r}"
        )

        for opt_size_key in ("converted", "loaded", "table"):
            if opt_size_key in entry:
                val = entry[opt_size_key]
                assert isinstance(val, (int, float)) and not isinstance(val, bool)
                assert math.isfinite(val) and val > 0, f"{mid}.{opt_size_key}: invalid {val!r}"

        if "needs" in entry:
            needs = entry["needs"]
            assert isinstance(needs, (int, float)) and not isinstance(needs, bool)
            assert math.isfinite(needs) and 0 < needs <= 256, f"{mid}.needs: out of range {needs!r}"

        hf = entry.get("hf")
        if isinstance(hf, dict) and isinstance(hf.get("mmproj"), dict):
            mm_bytes = hf["mmproj"].get("bytes")
            assert isinstance(mm_bytes, int) and mm_bytes > 0, f"{mid}.hf.mmproj.bytes: invalid {mm_bytes!r}"

        tier = derive_device_class(size_bytes)
        assert tier in valid_tiers
        tier_counts[tier] += 1

        if mid == default_id:
            assert tier == "iphone-se", f"defaultModel {mid} must be in iphone-se tier, got {tier}"
            assert size_bytes <= DEVICE_CLASS_IPHONE_SE_MAX

    assert all(tier_counts[t] > 0 for t in valid_tiers), f"empty device tier(s): {dict(tier_counts)}"

    # Verify catalog/generated/index.json & recipes.json lossless parity with catalog/models.json
    index_disk = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    recipes_disk = json.loads(RECIPES_PATH.read_text(encoding="utf-8"))
    index_built, recipes_built = split_catalog(catalog_data)
    assert index_disk == index_built, "catalog/generated/index.json drifted from catalog/models.json"
    assert recipes_disk == recipes_built, "catalog/generated/recipes.json drifted from catalog/models.json"

    rebuilt = reconstruct_catalog(index_disk, recipes_disk, schema_ref=catalog_data.get("$schema", "./schema.json"))
    assert rebuilt == catalog_data, "split_catalog -> reconstruct_catalog round-trip mismatch"


def test_full_catalog_zero_error_schema_semantic_and_license_compliance(
    catalog_data: dict[str, Any],
    schema_data: dict[str, Any],
) -> None:
    schema_errs, _ = validate_against_schema(schema_data, schema_data, catalog_data)
    assert schema_errs == [], f"schema errors: {schema_errs[:10]}"

    semantic_errs = validate_catalog_semantics(catalog_data)
    assert semantic_errs == [], f"semantic errors: {semantic_errs[:10]}"

    license_errs = validate_catalog_licenses_and_attributions(catalog_data)
    assert license_errs == [], f"license/attribution errors: {license_errs[:10]}"

    summary = verify_catalog()
    assert summary["totalModels"] == len(catalog_data["models"])
    assert summary["totalModels"] >= 2121
    assert summary["defaultModel"] == catalog_data["defaultModel"]
