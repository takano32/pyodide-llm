#!/usr/bin/env python3
"""scripts/update_catalog_entry.py (T1157, T2623, T3136.1.1): Python SSOT CLI for Hugging Face
revision pinning, download byte-size recalculation, and automated catalog split regeneration.

Usage:
  python3 scripts/update_catalog_entry.py --id hf-tinyllama-1.1b-chat [--revision main] [--catalog <path>] [--dry-run] [--rebuild-split]
"""

from __future__ import annotations

import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
_SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)

USAGE = (
    "Usage: python3 scripts/update_catalog_entry.py --id <model-id> "
    "[--revision main] [--catalog <path>] [--dry-run] [--rebuild-split]"
)


class CliArgumentError(ValueError):
    """Raised when CLI arguments are missing, unknown, or malformed."""


@dataclass(frozen=True)
class ParsedCliArgs:
    help: bool
    id: str = ""
    revision: str = "main"
    dry_run: bool = False
    rebuild_split: bool = False
    catalog_path: Path = CATALOG_PATH


def parse_cli_args(
    argv: Sequence[str],
    default_catalog_path: Path | str = CATALOG_PATH,
) -> ParsedCliArgs:
    """Parse and validate CLI arguments without mutating process state."""
    model_id: str | None = None
    revision = "main"
    dry_run = False
    rebuild_split = False
    catalog_path = Path(default_catalog_path)

    def read_option_value(flag: str, inline_value: str | None, index: int) -> tuple[str, int]:
        if inline_value is not None:
            if not inline_value.strip():
                raise CliArgumentError(f"Option '{flag}' requires a non-empty value")
            return inline_value, index
        if index + 1 >= len(argv):
            raise CliArgumentError(f"Option '{flag}' requires a non-empty value")
        nxt = argv[index + 1]
        if nxt.startswith("-") or not nxt.strip():
            raise CliArgumentError(f"Option '{flag}' requires a non-empty value")
        return nxt, index + 1

    i = 0
    while i < len(argv):
        raw_arg = argv[i]
        if raw_arg in ("--help", "-h"):
            return ParsedCliArgs(help=True)
        if raw_arg == "--dry-run":
            dry_run = True
            i += 1
            continue
        if raw_arg == "--rebuild-split":
            rebuild_split = True
            i += 1
            continue

        if "=" in raw_arg:
            flag, inline_value = raw_arg.split("=", 1)
        else:
            flag, inline_value = raw_arg, None

        if flag == "--id":
            model_id, i = read_option_value("--id", inline_value, i)
            i += 1
            continue
        if flag == "--revision":
            revision, i = read_option_value("--revision", inline_value, i)
            i += 1
            continue
        if flag == "--catalog":
            raw_cat, i = read_option_value("--catalog", inline_value, i)
            catalog_path = Path(raw_cat)
            i += 1
            continue
        if raw_arg.startswith("-"):
            raise CliArgumentError(f"Unknown option '{raw_arg}'")
        raise CliArgumentError(f"Unexpected positional argument '{raw_arg}'")

    if not model_id:
        raise CliArgumentError("Missing required option '--id <model-id>'")
    return ParsedCliArgs(
        help=False,
        id=model_id,
        revision=revision,
        dry_run=dry_run,
        rebuild_split=rebuild_split,
        catalog_path=catalog_path,
    )


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_hub_sibling(value: Any) -> bool:
    if not isinstance(value, dict) or not isinstance(value.get("rfilename"), str):
        return False
    if "size" in value and value["size"] is not None and not _is_valid_number(value["size"]):
        return False
    if "lfs" in value and value["lfs"] is not None:
        lfs = value["lfs"]
        if not isinstance(lfs, dict):
            return False
        if "size" in lfs and lfs["size"] is not None and not _is_valid_number(lfs["size"]):
            return False
    return True


def fetch_hub_model_info(
    repo: str,
    revision: str = "main",
    *,
    opener: Callable[[urllib.request.Request], Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch commit SHA and sibling file sizes from the Hugging Face Hub API."""
    if not repo.strip():
        raise ValueError("HF repository name must be non-empty")
    if not revision.strip():
        raise ValueError(f"HF revision must be non-empty for {repo}")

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
    if not isinstance(data, dict):
        raise ValueError(f"HF API returned non-object JSON payload for {repo}@{revision}")

    sha = data.get("sha")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise ValueError(f"HF API returned invalid commit sha for {repo}@{revision}: {sha!r}")

    raw_siblings = data.get("siblings")
    siblings = [s for s in (raw_siblings if isinstance(raw_siblings, list) else []) if _is_hub_sibling(s)]
    return {"sha": sha, "siblings": siblings}


def apply_catalog_entry_update(
    entry: dict[str, Any],
    info: dict[str, Any],
) -> tuple[dict[str, Any], list[str], int | None]:
    """Apply commit SHA pinning and download byte-size recalculation to a catalog entry."""
    hf = entry.get("hf")
    if not isinstance(hf, dict) or not hf.get("repo"):
        raise ValueError(f"Catalog entry '{entry.get('id')}' has no hf.repo")
    sha = info.get("sha")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise ValueError(f"Invalid commit sha '{sha}' for '{entry.get('id')}'")

    size_map: dict[str, int] = {}
    for sibling in info.get("siblings", []):
        if not isinstance(sibling, dict) or not isinstance(sibling.get("rfilename"), str):
            continue
        lfs = sibling.get("lfs")
        sz: Any = None
        if isinstance(lfs, dict) and _is_valid_number(lfs.get("size")):
            sz = lfs["size"]
        elif _is_valid_number(sibling.get("size")):
            sz = sibling["size"]
        if sz is not None and sz >= 0:
            size_map[sibling["rfilename"]] = int(sz)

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
    updated_hf = {**hf, "revision": sha}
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
    if not model_id.strip():
        raise ValueError("Model ID must be non-empty")

    cpath = Path(catalog_path)
    if not cpath.exists():
        raise FileNotFoundError(f"Catalog file not found: {cpath}")

    try:
        catalog = json.loads(cpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse catalog JSON at {cpath}: {exc}") from exc

    if (
        not isinstance(catalog, dict)
        or not isinstance(catalog.get("models"), list)
        or not all(isinstance(m, dict) and isinstance(m.get("id"), str) for m in catalog["models"])
    ):
        raise ValueError(f"Invalid catalog document schema in {cpath}: expected top-level models array")

    models: list[dict[str, Any]] = catalog["models"]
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
            scripts_dir = str(ROOT / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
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


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    try:
        parsed = parse_cli_args(raw_argv)
    except CliArgumentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2

    if parsed.help:
        print(USAGE)
        return 0

    try:
        result, _ = update_catalog_entry(
            parsed.id,
            catalog_path=parsed.catalog_path,
            revision=parsed.revision,
            dry_run=parsed.dry_run,
            rebuild_split=parsed.rebuild_split,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
