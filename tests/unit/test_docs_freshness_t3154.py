"""Documentation freshness and milestones chronological index verification (T3154.1.2, T3154.3.3)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTES_README = ROOT / "docs" / "notes" / "README.md"
MILESTONES_DIR = ROOT / "docs" / "notes" / "milestones"
MILESTONES_README = MILESTONES_DIR / "README.md"
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)(?:#[^)\s]*)?\)")


def _extract_links(md_path: Path) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    return [m.group(1).strip() for m in LINK_RE.finditer(text)]


def test_notes_readme_links_to_milestones_index() -> None:
    assert MILESTONES_README.is_file(), "docs/notes/milestones/README.md must exist"
    links = _extract_links(NOTES_README)
    assert "milestones/README.md" in links, "docs/notes/README.md must link cleanly to milestones/README.md"


def test_all_milestone_files_indexed_in_milestones_readme() -> None:
    assert MILESTONES_README.is_file(), "docs/notes/milestones/README.md must exist"
    milestone_files = sorted(
        p.name for p in MILESTONES_DIR.glob("*.md") if p.name != "README.md"
    )
    assert milestone_files, "Expected milestone markdown files in docs/notes/milestones/"

    links = _extract_links(MILESTONES_README)
    linked_names = {Path(href).name for href in links if href.endswith(".md")}

    missing = [name for name in milestone_files if name not in linked_names]
    assert not missing, f"Milestone files not linked from docs/notes/milestones/README.md: {missing}"


def test_docs_model_and_family_counts_match_catalog_and_schema() -> None:
    catalog_data = json.loads((ROOT / "catalog" / "models.json").read_text(encoding="utf-8"))
    models = catalog_data["models"]
    hf_models = [m for m in models if isinstance(m, dict) and m.get("group") == "hf"]
    gguf_models = [
        m
        for m in hf_models
        if isinstance(m.get("hf"), dict)
        and str(m["hf"].get("weights", "")).lower().endswith(".gguf")
    ]
    q8_models = [
        m
        for m in gguf_models
        if "q8_0" in str(m["hf"].get("weights", "")).lower()
    ]

    readme_text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    arch_text = " ".join((ROOT / "docs" / "architecture.md").read_text(encoding="utf-8").split())

    assert f"({len(hf_models)} entries, from" in readme_text
    assert f"(for {len(gguf_models)} of them a GGUF: Q8_0," in readme_text
    assert (
        f"{len(gguf_models)} of the {len(hf_models)} Hugging Face entries in the list "
        f"are fetched as a GGUF ({len(q8_models)} as Q8_0,"
    ) in arch_text

    schema_data = json.loads((ROOT / "schema" / "families.json").read_text(encoding="utf-8"))
    schema_families = schema_data["families"]
    assert len(schema_families) > 0

    built_families_path = ROOT / "src" / "runtime" / "built" / "facts" / "families.ts"
    assert built_families_path.is_file(), "src/runtime/built/facts/families.ts must exist"
    built_text = built_families_path.read_text(encoding="utf-8")
    # Count quoted entries inside PYTHON_FAMILIES array
    match = re.search(r"PYTHON_FAMILIES\s*(?::[^=]+)?=\s*\[(.*?)\]", built_text, flags=re.DOTALL)
    assert match is not None, "Could not locate PYTHON_FAMILIES in families.ts"
    built_names = re.findall(r'"([^"]+)"', match.group(1))
    assert len(schema_families) == len(built_names), (
        f"schema/families.json ({len(schema_families)}) != PYTHON_FAMILIES ({len(built_names)})"
    )
