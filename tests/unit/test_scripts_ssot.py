"""tests/unit/test_scripts_ssot.py (T1414): Unit tests for unified Python scripts
(`verify_catalog.py`, `check_hf_links.py`, `build_catalog_split.py`, `build_wgsl.py`).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from scripts import build_catalog_split, build_wgsl, check_hf_links, verify_catalog


def test_verify_catalog_passes_real_catalog() -> None:
    res = verify_catalog.verify_catalog()
    assert res["totalModels"] >= 200
    assert isinstance(res["defaultModel"], str) and res["defaultModel"]


def test_verify_catalog_detects_semantic_errors() -> None:
    catalog = json.loads(verify_catalog.CATALOG_PATH.read_text(encoding="utf-8"))

    # Duplicate model id
    dup = copy.deepcopy(catalog)
    dup["models"].append(copy.deepcopy(dup["models"][0]))
    errs = verify_catalog.validate_catalog_semantics(dup)
    assert any("duplicate model id" in e for e in errs)

    # Unknown defaultModel
    bad_default = copy.deepcopy(catalog)
    bad_default["defaultModel"] = "nonexistent-model-id"
    errs = verify_catalog.validate_catalog_semantics(bad_default)
    assert any("defaultModel" in e for e in errs)

    # Missing license entry
    bad_lic = copy.deepcopy(catalog)
    bad_lic["licenses"] = {}
    errs = verify_catalog.validate_catalog_semantics(bad_lic)
    assert any("missing from catalog.licenses" in e for e in errs)

    # Unsupported dtype
    bad_dtype = copy.deepcopy(catalog)
    bad_dtype["models"][0]["conversion"] = {"dtype": "int2_invalid"}
    errs = verify_catalog.validate_catalog_semantics(bad_dtype)
    assert any("unsupported dtype" in e for e in errs)

    # Non-positive size
    bad_size = copy.deepcopy(catalog)
    bad_size["models"][0]["download"] = 0
    errs = verify_catalog.validate_catalog_semantics(bad_size)
    assert any("expected positive finite number" in e for e in errs)


def test_check_hf_links_collect_and_dedup() -> None:
    real_targets = check_hf_links.collect_hf_targets()
    assert len(real_targets) >= 200
    assert all(t.url.startswith("https://huggingface.co/") and t.modelIds for t in real_targets)

    sample = [
        {
            "id": "m1",
            "hf": {
                "repo": "org/repo-a",
                "revision": "rev1",
                "weights": ["a-00001.gguf", "a-00002.gguf"],
                "vocabulary": {"repo": "org/shared-vocab", "revision": "vrev", "tokenizer": "tokenizer.json"},
                "mmproj": {"repo": "org/repo-a", "revision": "rev1", "file": "mmproj.gguf"},
            },
        },
        {
            "id": "m2",
            "hf": {
                "repo": "org/repo-b",
                "revision": "rev2",
                "weights": "model.safetensors",
                "config": "config.json",
                "tokenizer": "tokenizer.json",
                "vocabulary": {"repo": "org/shared-vocab", "revision": "vrev"},
            },
        },
    ]
    targets = check_hf_links.collect_hf_targets(sample)
    assert len(targets) == 7
    shared = next(t for t in targets if t.repo == "org/shared-vocab")
    assert shared.modelIds == ["m1", "m2"]


def test_check_hf_links_probe_and_summary() -> None:
    sample = [
        {"id": "ok-model", "hf": {"repo": "org/ok", "revision": "main", "weights": "w.gguf"}},
        {"id": "gated-model", "hf": {"repo": "org/gated", "revision": "main", "weights": "w.gguf"}},
        {"id": "missing-model", "hf": {"repo": "org/missing", "revision": "main", "weights": "w.gguf"}},
    ]
    targets = check_hf_links.collect_hf_targets(sample)

    def fake_probe(url: str, _timeout: float) -> tuple[int, str | None]:
        if "org/ok" in url:
            return 302, None
        if "org/gated" in url:
            return 403, "GatedRepo"
        return 404, "EntryNotFound"

    outcomes = check_hf_links.check_hf_targets(targets, concurrency=2, retries=0, probe_fn=fake_probe)
    report = check_hf_links.build_report(outcomes)
    assert report["checked"] == 3
    assert report["ok"] == 1
    assert report["failed"] == 2
    cats = {p["target"]["repo"]: p["category"] for p in report["problems"]}
    assert cats == {"org/gated": "gated", "org/missing": "missing"}

    md = check_hf_links.format_markdown_summary(outcomes)
    assert "Checked: **3**" in md
    assert "org/gated" in md
    assert "org/missing" in md


def test_build_scripts_check_mode_and_no_ts_duplicates() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    for removed in (
        "scripts/build_wgsl.ts",
        "scripts/build_catalog_split.ts",
        "scripts/verify_catalog.ts",
        "scripts/check_hf_links.ts",
    ):
        assert not (root / removed).exists(), f"Duplicate TS script should be removed: {removed}"
    assert callable(build_wgsl.main)
    assert callable(build_catalog_split.main)


def test_catalog_links_workflow_uses_python_ssot() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    wf = (root / ".github/workflows/catalog-links.yml").read_text(encoding="utf-8")
    assert "python3 scripts/check_hf_links.py" in wf
    assert "check_hf_links.ts" not in wf
    assert "node -e" not in wf


def test_catalog_scripts_python_ssot_everywhere() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    pkg = (root / "package.json").read_text(encoding="utf-8")
    mk = (root / "Makefile").read_text(encoding="utf-8")
    assert "scripts/build_catalog_split.py" in pkg
    assert "scripts/build_catalog_split.py" in mk
    for rel in ("package.json", "Makefile", "docs/agents/adding.md", "docs/agents/design.md", "docs/agents/structure.md"):
        body = (root / rel).read_text(encoding="utf-8")
        for removed in ("build_catalog_split.ts", "verify_catalog.ts", "check_hf_links.ts"):
            assert removed not in body, f"Stale TS script reference {removed} found in {rel}"
