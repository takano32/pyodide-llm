"""tests/unit/test_check_hf_links_redirect_t1142.py (T1142): Unit tests for HF repo
redirect/rename and gated-repo detection in `scripts/check_hf_links.py` and `.github/workflows/catalog-links.yml`.
"""

from __future__ import annotations

from pathlib import Path

from scripts import check_hf_links


def test_detect_repo_redirect_distinguishes_rename_from_cdn() -> None:
    # Normal LFS/Xet CDN blob redirect -> not a repo rename
    assert (
        check_hf_links.detect_repo_redirect(
            "org/old-model",
            "https://cdn-lfs-us-1.hf.co/repos/ab/cd/blob?Expires=123",
        )
        is None
    )
    assert (
        check_hf_links.detect_repo_redirect(
            "org/old-model",
            "https://cas-bridge.xethub.hf.co/xet-bridge-us/1234",
        )
        is None
    )
    # Same-repo resolve-cache redirect -> not a repo rename
    assert (
        check_hf_links.detect_repo_redirect(
            "org/old-model",
            "/api/resolve-cache/models/org/old-model/abc123/model.gguf",
        )
        is None
    )
    # Renamed repo via relative HF resolve path
    assert (
        check_hf_links.detect_repo_redirect(
            "org/old-model",
            "/org/new-model/resolve/main/model.gguf",
        )
        == "org/new-model"
    )
    # Moved repo to new owner via absolute HF URL
    assert (
        check_hf_links.detect_repo_redirect(
            "old-org/model-a",
            "https://huggingface.co/new-org/model-a-v2/resolve/rev1/model.safetensors",
        )
        == "new-org/model-a-v2"
    )
    # Renamed repo via /api/resolve-cache/models/<new-owner>/<new-repo>/...
    assert (
        check_hf_links.detect_repo_redirect(
            "org/old-model",
            "https://huggingface.co/api/resolve-cache/models/org2/renamed-model/rev/config.json",
        )
        == "org2/renamed-model"
    )


def test_check_hf_targets_reports_redirects_and_gated_separately() -> None:
    sample = [
        {"id": "ok-cdn", "hf": {"repo": "org/ok", "revision": "main", "weights": "w.gguf"}},
        {"id": "renamed", "hf": {"repo": "org/old-name", "revision": "main", "weights": "w.gguf"}},
        {"id": "gated-401", "hf": {"repo": "org/gated-auth", "revision": "main", "weights": "w.gguf"}},
        {"id": "missing-404", "hf": {"repo": "org/gone", "revision": "main", "weights": "w.gguf"}},
    ]
    targets = check_hf_links.collect_hf_targets(sample)

    def fake_probe(url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        if "org/ok" in url:
            return 302, None, "https://cdn-lfs.hf.co/repos/1/2/blob"
        if "org/old-name" in url:
            return 307, None, "/org/new-name/resolve/main/w.gguf"
        if "org/gated-auth" in url:
            return 401, "GatedRepo", None
        return 404, "RepositoryNotFound", None

    outcomes = check_hf_links.check_hf_targets(targets, concurrency=2, retries=0, probe_fn=fake_probe)
    report = check_hf_links.build_report(outcomes)

    assert report["checked"] == 4
    assert report["ok"] == 2
    assert report["warned"] == 1
    assert report["failed"] == 2
    assert report["gated"] == 1
    assert report["warnings"][0]["target"]["repo"] == "org/old-name"
    assert report["warnings"][0]["redirected_repo"] == "org/new-name"

    md = check_hf_links.format_markdown_summary(outcomes)
    assert "Warnings (repo redirects/renames): **1**" in md
    assert "gated: **1**" in md
    assert "org/new-name" in md


def test_catalog_links_workflow_surfaces_redirect_and_gated_warnings() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    wf = (root / ".github/workflows/catalog-links.yml").read_text(encoding="utf-8")
    assert "::warning title=HF repo redirected/renamed::" in wf
    assert "::warning title=HF repo gated (auth required)::" in wf
    assert "redirected_repo" in wf
