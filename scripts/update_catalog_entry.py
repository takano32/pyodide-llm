#!/usr/bin/env python3
"""scripts/update_catalog_entry.py (T1157): Python SSOT CLI for Hugging Face revision pinning,
download byte-size recalculation, and automated catalog split regeneration.

Usage:
  python3 scripts/update_catalog_entry.py --id hf-tinyllama-1.1b-chat [--revision main] [--dry-run] [--rebuild-split]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
_SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


def fetch_hub_model_info(
    repo: str,
    revision: str = "main",
    *,
    opener: Callable[[urllib.request.Request], Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch commit SHA and sibling file sizes from the Hugging Face Hub API."""
    rev_q = urllib.parse.quote(revision, safe="")
    url = f"https://huggingface.co/api/models/{repo}/revision/{rev_q}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        resp = opener(req) if opener is not None else urllib.request.urlopen(req, timeout=timeout)
        with resp:
            status = getattr(resp, "status", 200)
            if status < 200 or status >= 300:
                raise RuntimeError(f"HF API returned HTTP {status} for {repo}@{revision}")
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HF API returned HTTP {exc.code} for {repo}@{revision}") from exc

    data = json.loads(raw)
    sha = data.get("sha")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise ValueError(f"HF API returned invalid commit sha for {repo}@{revision}: {sha!r}")

    raw_siblings = data.get("siblings")
    siblings = [
        s for s in (raw_siblings if isinstance(raw_siblings, list) else [])
        if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
    ]
    return {"sha": sha, "siblings": siblings}


def apply_catalog_entry_update(entry: dict[str, Any], info: dict[str, Any]) -> tuple[dict[str, Any], list[str], int | None]:
    """Apply commit SHA pinning and download byte-size recalculation to a catalog entry."""
    hf = entry.get("hf")
    if not isinstance(hf, dict) or not hf.get("repo"):
        raise ValueError(f"Catalog entry '{entry.get('id')}' has no hf.repo")

    size_map: dict[str, int] = {}
    for sibling in info.get("siblings", []):
        lfs = sibling.get("lfs")
        sz = lfs.get("size") if isinstance(lfs, dict) and isinstance(lfs.get("size"), int) else sibling.get("size")
        if isinstance(sz, int) and sz >= 0:
            size_map[sibling["rfilename"]] = sz

    files: list[str] = []
    weights = hf.get("weights")
    if isinstance(weights, list):
        files.extend(w for w in weights if isinstance(w, str))
    elif isinstance(weights, str):
        files.append(weights)
    for extra_key in ("config", "tokenizer", "mmproj"):
        val = hf.get(extra_key)
        if isinstance(val, str):
            files.append(val)

    total = 0
    matched_files: list[str] = []
    for fname in files:
        if fname in size_map:
            total += size_map[fname]
            matched_files.append(fname)

    next_download = total if matched_files else entry.get("download")
    updated_hf = {**hf, "revision": info["sha"]}
    updated = {**entry, "hf": updated_hf}
    if next_download is not None:
        updated["download"] = next_download
    return updated, matched_files, next_download


def update_catalog_entry(
    model_id: str,
    *,
    catalog_path: Path | str = CATALOG_PATH,
    revision: str = "main",
    dry_run: bool = False,
    rebuild_split: bool = False,
    fetcher: Callable[[str, str], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Update a single catalog entry by ID, optionally regenerating catalog/generated/{index,recipes}.json."""
    cpath = Path(catalog_path)
    catalog = json.loads(cpath.read_text(encoding="utf-8"))
    models = catalog.get("models")
    if not isinstance(models, list):
        raise ValueError(f"Invalid catalog format in {cpath}: missing 'models' list")

    idx = next((i for i, m in enumerate(models) if m.get("id") == model_id), -1)
    if idx < 0:
        raise KeyError(f"Model '{model_id}' not found in {cpath}")
    entry = models[idx]
    hf = entry.get("hf")
    if not isinstance(hf, dict) or not hf.get("repo"):
        raise ValueError(f"Model '{model_id}' has no hf.repo")
    repo = str(hf["repo"])

    info = fetcher(repo, revision) if fetcher is not None else fetch_hub_model_info(repo, revision)
    updated, matched_files, next_download = apply_catalog_entry_update(entry, info)
    next_models = list(models)
    next_models[idx] = updated
    next_catalog = {**catalog, "models": next_models}

    if not dry_run:
        cpath.write_text(json.dumps(next_catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if rebuild_split:
            sys.path.insert(0, str(ROOT / "scripts"))
            import build_catalog_split

            build_catalog_split.build_catalog_split(catalog_path=cpath)

    result = {
        "id": model_id,
        "repo": repo,
        "previousRevision": str(hf.get("revision") or ""),
        "nextRevision": info["sha"],
        "previousDownload": entry.get("download"),
        "nextDownload": next_download,
        "matchedFiles": matched_files,
        "dryRun": bool(dry_run),
        "rebuiltSplit": bool(rebuild_split and not dry_run),
    }
    return result, next_catalog


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pin Hugging Face commit SHA and recalculate download bytes in catalog/models.json."
    )
    parser.add_argument("--id", required=True, help="Catalog model ID to update")
    parser.add_argument("--revision", default="main", help="Hugging Face branch/tag/commit to resolve (default: main)")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH, help="Path to catalog/models.json")
    parser.add_argument("--dry-run", action="store_true", help="Compute update without modifying files")
    parser.add_argument(
        "--rebuild-split",
        action="store_true",
        help="Automatically run build_catalog_split.py after writing catalog/models.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result, _ = update_catalog_entry(
        args.id,
        catalog_path=args.catalog,
        revision=args.revision,
        dry_run=args.dry_run,
        rebuild_split=args.rebuild_split,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
