"""T3154.3.2: Banded ledger/changelog split invariants and catalog/generated tracking audit."""

from __future__ import annotations

import re
from pathlib import Path

from scripts import gen_changelog
from tests import ledger

ROOT = Path(__file__).resolve().parents[2]
DOCS_TASKS_DIR = ROOT / "docs" / "tasks"
DOCS_README = DOCS_TASKS_DIR / "README.md"
CHANGELOG_MD = ROOT / "CHANGELOG.md"
DOCS_CHANGELOG_DIR = ROOT / "docs" / "changelog"

README_MAX_BYTES = 16 * 1024
CHANGELOG_MAX_BYTES = 64 * 1024
MIN_ARCHIVED_TASKS = 3126

TASK_FILE_RE = re.compile(r"^T(\d+)\.md$")
TASK_BAND_RE = re.compile(r"^index-T\d+-T\d+\.md$")
CHANGELOG_BAND_RE = re.compile(r"^CHANGELOG-T\d+-T\d+\.md$")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
TOP_LEVEL_INDEX_ROW_RE = re.compile(r"^- \[x\] \[(T\d+)\]\((T\d+\.md)\)")
CHANGELOG_TASK_LINK_RE = re.compile(r"^- \[(T\d+)\]\(\.\./tasks/(T\d+\.md)\)")


def _assert_all_relative_links_resolve(md_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    broken: list[str] = []
    for match in MD_LINK_RE.finditer(text):
        raw = match.group(1).strip()
        if not raw or raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = raw.split("#", 1)[0].split("?", 1)[0]
        if not target:
            continue
        resolved = (md_path.parent / target).resolve()
        if not resolved.exists():
            broken.append(f"{md_path.relative_to(ROOT).as_posix()} -> {raw}")
    assert not broken, "Broken relative links:\n" + "\n".join(broken[:20])


def test_readme_and_changelog_stay_under_compact_size_ceilings() -> None:
    readme_bytes = DOCS_README.stat().st_size
    changelog_bytes = CHANGELOG_MD.stat().st_size

    assert readme_bytes <= README_MAX_BYTES, (
        f"docs/tasks/README.md grew to {readme_bytes} B (ceiling {README_MAX_BYTES} B)"
    )
    assert changelog_bytes <= CHANGELOG_MAX_BYTES, (
        f"CHANGELOG.md grew to {changelog_bytes} B (ceiling {CHANGELOG_MAX_BYTES} B)"
    )


def test_all_archived_tasks_indexed_across_banded_task_indexes_with_zero_loss() -> None:
    task_files = sorted(
        p for p in DOCS_TASKS_DIR.iterdir() if p.is_file() and TASK_FILE_RE.match(p.name)
    )
    assert len(task_files) >= MIN_ARCHIVED_TASKS

    band_files = sorted(
        p for p in DOCS_TASKS_DIR.iterdir() if p.is_file() and TASK_BAND_RE.match(p.name)
    )
    assert len(band_files) >= 8

    readme_text = DOCS_README.read_text(encoding="utf-8")
    _assert_all_relative_links_resolve(DOCS_README)

    indexed_by_band: dict[str, set[str]] = {}
    all_indexed: set[str] = set()
    duplicates: list[str] = []

    for band_path in band_files:
        assert f"({band_path.name})" in readme_text, (
            f"docs/tasks/README.md missing link to {band_path.name}"
        )
        _assert_all_relative_links_resolve(band_path)
        band_ids: set[str] = set()
        for line in band_path.read_text(encoding="utf-8").splitlines():
            m = TOP_LEVEL_INDEX_ROW_RE.match(line)
            if not m:
                continue
            tid, target = m.groups()
            assert target == f"{tid}.md"
            if tid in all_indexed:
                duplicates.append(tid)
            all_indexed.add(tid)
            band_ids.add(tid)
        indexed_by_band[band_path.name] = band_ids

    assert not duplicates, f"Duplicate top-level task entries across bands: {duplicates[:10]}"

    expected_ids = {p.stem for p in task_files}
    assert all_indexed == expected_ids, (
        f"Missing from banded index: {sorted(expected_ids - all_indexed)[:10]}; "
        f"Extra in banded index: {sorted(all_indexed - expected_ids)[:10]}"
    )

    for p in task_files:
        m = TASK_FILE_RE.match(p.name)
        assert m is not None
        lo, hi = ledger.band_bounds(int(m.group(1)))
        expected_band = ledger.band_filename(lo, hi)
        assert p.stem in indexed_by_band.get(expected_band, set()), (
            f"{p.stem} missing from expected band docs/tasks/{expected_band}"
        )


def test_all_archived_tasks_indexed_across_banded_changelog_archives_with_zero_loss() -> None:
    task_files = sorted(
        p for p in DOCS_TASKS_DIR.iterdir() if p.is_file() and TASK_FILE_RE.match(p.name)
    )
    assert len(task_files) >= MIN_ARCHIVED_TASKS
    assert DOCS_CHANGELOG_DIR.is_dir()

    archive_files = sorted(
        p for p in DOCS_CHANGELOG_DIR.iterdir() if p.is_file() and CHANGELOG_BAND_RE.match(p.name)
    )
    assert len(archive_files) >= 8

    changelog_text = CHANGELOG_MD.read_text(encoding="utf-8")
    _assert_all_relative_links_resolve(CHANGELOG_MD)
    assert "## Banded Archives" in changelog_text
    assert "## Recent Entries" in changelog_text

    archived_by_band: dict[str, set[str]] = {}
    all_archived: set[str] = set()
    duplicates: list[str] = []

    for archive_path in archive_files:
        rel_link = f"docs/changelog/{archive_path.name}"
        assert f"({rel_link})" in changelog_text, f"CHANGELOG.md missing link to {rel_link}"
        _assert_all_relative_links_resolve(archive_path)
        band_ids: set[str] = set()
        for line in archive_path.read_text(encoding="utf-8").splitlines():
            m = CHANGELOG_TASK_LINK_RE.match(line)
            if not m:
                continue
            tid, target = m.groups()
            assert target == f"{tid}.md"
            if tid in all_archived:
                duplicates.append(tid)
            all_archived.add(tid)
            band_ids.add(tid)
        archived_by_band[archive_path.name] = band_ids

    assert not duplicates, f"Duplicate task entries across changelog archives: {duplicates[:10]}"

    expected_ids = {p.stem for p in task_files}
    assert all_archived == expected_ids, (
        f"Missing from changelog archives: {sorted(expected_ids - all_archived)[:10]}; "
        f"Extra in changelog archives: {sorted(all_archived - expected_ids)[:10]}"
    )

    for p in task_files:
        m = TASK_FILE_RE.match(p.name)
        assert m is not None
        lo, hi = gen_changelog.band_bounds(int(m.group(1)))
        expected_archive = gen_changelog.band_filename(lo, hi)
        assert p.stem in archived_by_band.get(expected_archive, set()), (
            f"{p.stem} missing from expected archive docs/changelog/{expected_archive}"
        )


def test_banded_changelog_sync_and_stale_cleanup_roundtrip(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "docs" / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "T10.md").write_text("### T10 [CI] Early task — 状態: 完了（2026-10-01）\n", encoding="utf-8")
    (tasks_dir / "T600.md").write_text("### T600 [WebGPU] Later task — 状態: 完了（2026-12-01）\n", encoding="utf-8")

    output = tmp_path / "CHANGELOG.md"
    archive_dir = tmp_path / "docs" / "changelog"
    archive_dir.mkdir(parents=True)
    stale = archive_dir / "CHANGELOG-T9001-T9500.md"
    stale.write_text("# stale\n", encoding="utf-8")

    count, bands = gen_changelog.sync_changelog(
        tasks_dir=tasks_dir, output=output, archive_dir=archive_dir, repo_root=tmp_path
    )
    assert count == 2
    assert bands == 2
    assert not stale.exists()

    checked_count, problems, _ = gen_changelog.check_changelog(
        tasks_dir=tasks_dir, output=output, archive_dir=archive_dir, repo_root=tmp_path
    )
    assert checked_count == 2
    assert problems == []


def test_catalog_generated_tracking_audit_invariants() -> None:
    """T3154.3.2 audit: keep catalog/generated/{index,recipes}.json Git-tracked for now.

    Findings:
      - `src/models/catalog.ts` statically imports both `catalog/generated/index.json`
        and `catalog/generated/recipes.json` (`with { type: "json" }`).
      - 12+ pre-build test files, `npm run types`, and `npm run contracts` (`codegen:check`)
        read `catalog/generated/*.json` directly before `vite build` runs `build_catalog_split.py`.
      - Recommendation: keep both files tracked until `scripts/build_catalog_split.py` is
        added to pre-test/pre-typecheck CI bootstrap (`.github/actions/setup-env/`) and
        `package.json` lifecycle hooks; only then untrack via `.gitignore` to reclaim 2.52 MB.
    """
    index_json = ROOT / "catalog" / "generated" / "index.json"
    recipes_json = ROOT / "catalog" / "generated" / "recipes.json"
    assert index_json.is_file() and index_json.stat().st_size > 0
    assert recipes_json.is_file() and recipes_json.stat().st_size > 0

    catalog_ts = (ROOT / "src" / "models" / "catalog.ts").read_text(encoding="utf-8")
    assert "catalog/generated/index.json" in catalog_ts
    assert "catalog/generated/recipes.json" in catalog_ts

    vite_cfg = (ROOT / "vite.config.ts").read_text(encoding="utf-8")
    assert "scripts/build_catalog_split.py" in vite_cfg
