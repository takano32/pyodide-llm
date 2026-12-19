"""T3154.2.4: In-process unit tests for contract-keys codegen determinism, zero drift, and Python/catalog sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import gen_schema

ROOT = Path(__file__).resolve().parents[2]


def test_contract_keys_generation_is_byte_deterministic_and_lf_only() -> None:
    packings_doc, _ = gen_schema.load_schemas()
    contract_keys_doc = gen_schema.load_contract_keys()
    py_meta = gen_schema.collect_contract_python_meta()

    run1 = gen_schema.generate_contract_keys_target(packings_doc, contract_keys_doc, py_meta)
    run2 = gen_schema.generate_contract_keys_target(packings_doc, contract_keys_doc, py_meta)

    assert run1 == run2
    assert list(run1.keys()) == [gen_schema.CONTRACT_KEYS_TS]
    content = run1[gen_schema.CONTRACT_KEYS_TS]
    assert "\r" not in content
    assert content.endswith("\n") and not content.endswith("\n\n")


def test_contract_keys_generated_file_has_zero_drift() -> None:
    packings_doc, _ = gen_schema.load_schemas()
    contract_keys_doc = gen_schema.load_contract_keys()
    py_meta = gen_schema.collect_contract_python_meta()

    targets = gen_schema.generate_contract_keys_target(packings_doc, contract_keys_doc, py_meta)
    assert gen_schema.CONTRACT_KEYS_TS.is_file()
    assert gen_schema.check_generated_drift(targets) == []


def test_live_contract_keys_match_python_and_catalog() -> None:
    contract_keys_doc = gen_schema.load_contract_keys()
    py_meta = gen_schema.collect_contract_python_meta()

    assert gen_schema.check_live_contract_keys(contract_keys_doc, py_meta) == []
    assert set(py_meta["layout_activations"]) <= set(py_meta["activations"])
    assert len(py_meta["layout_archs"]) == len(set(py_meta["layout_archs"]))
    assert len(py_meta["layout_archs"]) >= 75

    generated = gen_schema.CONTRACT_KEYS_TS.read_text(encoding="utf-8")
    for act in py_meta["activations"]:
        assert json.dumps(act) in generated
    for arch in py_meta["layout_archs"]:
        assert json.dumps(arch) in generated
    for maker in ("AI21", "BAAI", "Cohere", "LG AI", "Mamba-2", "Nomic", "State Spaces", "TII", "Zhipu", "mDeBERTa-v3-base"):
        assert json.dumps(maker) in generated


def test_check_live_contract_keys_detects_uncovered_maker_and_option_key(tmp_path: Path) -> None:
    contract_keys_doc = gen_schema.load_contract_keys()
    py_meta = gen_schema.collect_contract_python_meta()
    fake_catalog = tmp_path / "models.json"
    fake_catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "fake-unknown-maker",
                        "name": "ZZZNoSuchMaker Model 1B",
                        "options": {"nonexistent_option_key": 123},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    errors = gen_schema.check_live_contract_keys(contract_keys_doc, py_meta, catalog_path=fake_catalog)
    assert any("ZZZNoSuchMaker" in err for err in errors)
    assert any("nonexistent_option_key" in err for err in errors)


def test_load_contract_keys_rejects_missing_or_malformed_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        gen_schema.load_contract_keys(missing)

    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid contract keys schema"):
        gen_schema.load_contract_keys(bad)


def test_contract_tests_consume_generated_contract_keys() -> None:
    plan_text = (ROOT / "tests" / "contracts" / "plan-keys-more.ts").read_text(encoding="utf-8")
    models_text = (ROOT / "tests" / "contracts" / "models-shared.ts").read_text(encoding="utf-8")

    assert "./generated/contract-keys.ts" in plan_text
    assert 'const BLOCKS = ["Q2_K"' not in plan_text
    assert "from engine.layout_defs import ACTIVATIONS" not in plan_text

    assert "./generated/contract-keys.ts" in models_text
    assert 'const MAKERS = ["01.AI"' not in models_text
    assert 'const KEYS = ["bos"' not in models_text
