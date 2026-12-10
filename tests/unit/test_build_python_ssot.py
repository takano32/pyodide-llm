"""Unit tests for T968: Python SSOT codegen (build_wgsl.py, build_catalog_split.py, gen_schema.py), zero valibot in src/, and CI workflow audit."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for sub in (ROOT / "scripts", ROOT / "scripts" / "ci"):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

import build_catalog_split  # noqa: E402
import build_wgsl  # noqa: E402
import check_workflows  # noqa: E402


def test_python_build_wgsl_has_zero_drift() -> None:
    modules, nbytes = build_wgsl.build_wgsl_bundle(check_only=True)
    assert len(modules) >= 20
    assert nbytes > 1000


def test_python_build_catalog_split_has_zero_drift() -> None:
    stats = build_catalog_split.build_catalog_split(check_only=True)
    assert stats["totalModels"] > 100
    assert stats["indexBytes"] < stats["catalogMinifiedBytes"] * 0.5


def test_src_has_zero_valibot_imports() -> None:
    hits: list[str] = []
    for p in sorted((ROOT / "src").rglob("*")):
        if not p.is_file() or p.suffix not in (".ts", ".tsx"):
            continue
        if "built" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if 'from "valibot"' in text or "from 'valibot'" in text:
            hits.append(p.relative_to(ROOT).as_posix())
    assert hits == [], f"Unexpected valibot imports in src/: {hits}"


def test_ci_workflows_audit_counts_all_workflows() -> None:
    counts = check_workflows.audit_workflows()
    assert len(counts) == 15
    assert sum(counts.values()) > 0


def test_python_verify_catalog_and_hf_links_and_models_facts() -> None:
    import build_models_facts
    import check_hf_links
    import verify_catalog

    v = verify_catalog.verify_catalog()
    assert v["totalModels"] > 100
    targets = check_hf_links.collect_hf_targets()
    assert len(targets) > 100
    facts = build_models_facts.build_models_facts()
    assert facts["totalModels"] == v["totalModels"]
    assert facts["japaneseCount"] > 0
